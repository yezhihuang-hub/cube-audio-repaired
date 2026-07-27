"""Parent-process facade for Qwen3-ASR plus Sherpa diarization worker."""

from __future__ import annotations

from pathlib import Path
import os
import threading
import time
from typing import Any

from loguru import logger

from audio.conf.app_config import app_config
from audio.service.model_downloader import ModelDownloader
from audio.service.model_service import ModelService
from .sherpa_onnx_worker import (
    ModelWorker,
    WorkerError,
    WorkerStartupError,
    build_model_config,
)


class SherpaONNXModelService(ModelService):
    """Keep Qwen ASR and Sherpa speaker-model lifetime behind one worker."""

    def __init__(
        self,
        model_names: list[str] | None = None,
        *,
        model_path: str | Path | None = None,
        worker: ModelWorker | None = None,
        verifier: ModelDownloader | None = None,
    ):
        super().__init__(model_names or [])
        configured = model_path or os.environ.get(
            "MODEL_PATH_PREFIX", app_config.avs_model_config.MODEL_PATH
        )
        self.model_path = str(Path(configured).resolve())
        self._model_config = build_model_config(self.model_path)
        self._verification_lock = threading.RLock()
        self._start_lock = threading.RLock()
        self._verification_status = "not_checked"
        self._verification_error: str | None = None
        self._verification_checked_at: float | None = None
        self._verified_hashes: dict[str, str] = {}
        self._verification_prepared_for_spawn = False
        self._model_verifier = verifier or ModelDownloader(self.model_path)
        self._worker = worker or ModelWorker(
            model_prefix=self.model_path,
            pre_start_check=self._pre_start_check,
        )
        if worker is not None:
            self._worker.set_pre_start_check(self._pre_start_check)
        self._last_readiness_error: str | None = None

    @property
    def worker(self) -> ModelWorker:
        return self._worker

    def missing_required_files(self) -> list[str]:
        missing: list[str] = []
        configured = Path(str(self._model_config["qwen_asr_model"]))
        if configured.is_absolute() or configured.exists():
            for filename in (
                "config.json",
                "model.safetensors",
                "processor_config.json",
                "tokenizer.json",
            ):
                path = configured / filename
                if not path.is_file() or path.stat().st_size <= 0:
                    missing.append(str(path))
        return missing

    def optional_capabilities_on_disk(self) -> dict[str, bool]:
        def usable(name: str) -> bool:
            path = Path(self._model_config[name])
            return path.is_file() and path.stat().st_size > 0

        return {
            "punctuation": True,
            "vad": usable("vad_model"),
            "diarization": usable("segmentation_model")
            and usable("embedding_model"),
            "speaker_embedding": usable("embedding_model"),
        }

    def _relative_model_path(self, config_key: str) -> str:
        root = Path(self.model_path).resolve()
        candidate = Path(str(self._model_config[config_key])).resolve()
        try:
            return candidate.relative_to(root).as_posix()
        except ValueError as exc:
            raise WorkerStartupError(
                f"selected {config_key} escapes model root: {candidate}"
            ) from exc

    def _verified_model_metadata(self) -> dict[str, str | None]:
        qwen_weights_hash: str | None = None
        qwen_path = Path(str(self._model_config["qwen_asr_model"]))
        if qwen_path.is_absolute() or qwen_path.exists():
            try:
                relative_qwen_dir = qwen_path.resolve().relative_to(
                    Path(self.model_path).resolve()
                )
            except ValueError:
                relative_qwen_dir = None
            if relative_qwen_dir is not None:
                qwen_weights_hash = self._verified_hashes.get(
                    (relative_qwen_dir / "model.safetensors").as_posix()
                )
        return {
            "asr_model_sha256": qwen_weights_hash,
            "speaker_embedding_model_sha256": self._verified_hashes.get(
                self._relative_model_path("embedding_model")
            ),
        }

    def _cache_verification_failure(self, message: str) -> None:
        self._verification_status = "failed"
        self._verification_error = message
        self._verification_checked_at = time.time()
        self._verified_hashes = {}
        self._verification_prepared_for_spawn = False
        self._last_readiness_error = message

    def _reset_verification_cache(self) -> None:
        self._verification_status = "not_checked"
        self._verification_error = None
        self._verification_checked_at = None
        self._verified_hashes = {}
        self._verification_prepared_for_spawn = False
        self._last_readiness_error = None

    def _ensure_models_verified(self) -> None:
        """Run and cache the strict manifest gate before any worker process exists."""

        with self._verification_lock:
            if self._verification_status == "verified":
                if not self._worker.is_running():
                    metadata = self._verified_model_metadata()
                    self._worker.set_verified_model_hashes(**metadata)
                return
            if self._verification_status == "failed":
                raise WorkerStartupError(
                    self._verification_error or "model verification failed"
                )

            self._verification_status = "checking"
            self._verification_error = None
            try:
                ready = self._model_verifier.ensure_models_ready()
            except Exception as exc:
                message = f"model verification raised {type(exc).__name__}: {exc}"
                self._cache_verification_failure(message)
                raise WorkerStartupError(message) from exc
            if not ready:
                message = self._model_verifier.last_error or "model verification failed"
                self._cache_verification_failure(message)
                raise WorkerStartupError(message)

            missing_qwen_files = self.missing_required_files()
            if missing_qwen_files:
                message = (
                    "Qwen3-ASR local snapshot is incomplete; missing="
                    + ", ".join(missing_qwen_files)
                )
                self._cache_verification_failure(message)
                raise WorkerStartupError(message)

            try:
                verified_hashes = self._model_verifier.verified_sha256
                if self._model_verifier.strict_hashes:
                    selected_paths = {
                        "Qwen3-ASR weights": (
                            Path(
                                self._relative_model_path("qwen_asr_model")
                            )
                            / "model.safetensors"
                        ).as_posix(),
                        "Qwen3-ASR config": (
                            Path(
                                self._relative_model_path("qwen_asr_model")
                            )
                            / "config.json"
                        ).as_posix(),
                        "speaker embedding model": self._relative_model_path(
                            "embedding_model"
                        ),
                        "speaker segmentation model": self._relative_model_path(
                            "segmentation_model"
                        ),
                        "VAD model": self._relative_model_path("vad_model"),
                    }
                    unverified = [
                        f"{label} ({relative_path})"
                        for label, relative_path in selected_paths.items()
                        if relative_path not in verified_hashes
                    ]
                    if unverified:
                        raise WorkerStartupError(
                            "strict manifest does not verify the selected runtime files: "
                            + ", ".join(unverified)
                        )

                self._verified_hashes = verified_hashes
                self._worker.set_verified_model_hashes(
                    **self._verified_model_metadata()
                )
            except Exception as exc:
                message = str(exc)
                self._cache_verification_failure(message)
                if isinstance(exc, WorkerStartupError):
                    raise
                raise WorkerStartupError(message) from exc

            self._verification_status = "verified"
            self._verification_error = None
            self._verification_checked_at = time.time()
            self._last_readiness_error = None

    def _prepare_models_for_spawn(self) -> None:
        """Verify once for the immediately following worker spawn."""

        with self._verification_lock:
            if self._worker.is_ready():
                return
            # A prior successful verification belongs to a prior worker
            # generation.  Re-hash before a replacement process loads files
            # that might have changed while no worker was running.
            if (
                self._verification_status == "verified"
                and not self._verification_prepared_for_spawn
            ):
                self._reset_verification_cache()
            self._ensure_models_verified()
            self._verification_prepared_for_spawn = True

    def _pre_start_check(self) -> None:
        """Final process-creation gate used by every ModelWorker start path."""

        with self._verification_lock:
            if (
                self._verification_prepared_for_spawn
                and self._verification_status == "verified"
            ):
                self._verification_prepared_for_spawn = False
                self._worker.set_verified_model_hashes(
                    **self._verified_model_metadata()
                )
                return
            if self._verification_status == "verified":
                self._reset_verification_cache()
            self._ensure_models_verified()

    def invalidate_model_verification(self) -> None:
        """Explicitly clear the process-lifetime cache before reprovisioning."""

        with self._start_lock:
            with self._verification_lock:
                if self._worker.is_running():
                    raise RuntimeError(
                        "cannot invalidate model verification while worker is running"
                    )
                self._reset_verification_cache()

    def is_model_ready(self) -> bool:
        """Cheap cached check; health never re-hashes model artifacts."""

        return self._verification_status == "verified"

    def start(self, *, timeout: float = 180) -> dict[str, Any]:
        # Verify before invoking worker.start so failed gates provably cannot
        # reach process creation.  ModelWorker repeats the cached callback at
        # the final spawn boundary to cover direct submit/restart paths too.
        with self._start_lock:
            if not self._worker.is_ready():
                self._prepare_models_for_spawn()
            try:
                ready = self._worker.start(timeout=timeout)
            except Exception as exc:
                self._verification_prepared_for_spawn = False
                self._last_readiness_error = str(exc)
                raise
            self._last_readiness_error = None
            return ready

    def do_init_model(self, *args: Any, **kwargs: Any) -> bool:
        try:
            self.start(timeout=float(kwargs.get("timeout", 180)))
            # ModelService uses this marker, while the real objects stay isolated.
            self.model = True
            return True
        except Exception as exc:
            self._last_readiness_error = str(exc)
            logger.error("Qwen/Sherpa worker initialization failed: {}", exc)
            return False

    def download_local_model(self) -> bool:
        """Verify pre-provisioned files; runtime network downloads are disabled."""

        try:
            self._ensure_models_verified()
            return True
        except Exception as exc:
            logger.error("Model verification failed: {}", exc)
            return False

    def generate(self, **kwargs: Any) -> list[dict[str, Any]]:
        self._last_used_time = time.time()
        input_file = kwargs.get("input")
        if not input_file:
            raise ValueError("input is required")
        self.start()
        result = self._worker.recognize(
            str(input_file),
            kwargs.get("hotword") or kwargs.get("hotwords"),
            key=kwargs.get("key"),
            language=kwargs.get("language", "zh-CN"),
            diarize=bool(kwargs.get("diarize", True)),
            num_speakers=kwargs.get("num_speakers"),
            allow_partial=bool(kwargs.get("allow_partial", False)),
            timeout=kwargs.get("timeout"),
        )
        result.setdefault("model_metadata", {}).update(
            {
                key: value
                for key, value in self._verified_model_metadata().items()
                if value is not None
            }
        )
        # Keep the original data[0] client contract while ensuring every logical
        # file has exactly one aggregated top-level result.
        return [result]

    def _generate(self, **kwargs: Any) -> Any:
        return self.generate(**kwargs)

    def extract_embedding(
        self, wav_path: str, *, timeout: float | None = None
    ) -> dict[str, Any]:
        self._last_used_time = time.time()
        self.start()
        result = self._worker.extract_embedding(wav_path, timeout=timeout)
        result.setdefault("model_metadata", {}).update(
            {
                key: value
                for key, value in self._verified_model_metadata().items()
                if value is not None
            }
        )
        return result

    def health(self, *, deep: bool = False) -> dict[str, Any]:
        verified = self.is_model_ready()
        worker_running = self._worker.is_running()
        worker_ready = self._worker.is_ready()
        ready = verified and worker_ready
        verification_error = self._verification_error
        if verification_error is None and self._verification_status == "not_checked":
            verification_error = "model verification has not run"
        error = self._last_readiness_error or verification_error
        if error is None and verified and not worker_ready:
            error = "model worker is not ready"
        hashes = self._verified_model_metadata()
        status: dict[str, Any] = {
            "status": "ready" if ready else "not_ready",
            "worker_running": worker_running,
            "worker_ready": worker_ready,
            "model_path": self.model_path,
            "speaker_embedding_model_file": self._model_config[
                "speaker_embedding_model_file"
            ],
            "speaker_embedding_model_sha256": hashes[
                "speaker_embedding_model_sha256"
            ],
            "asr_model_file": Path(self._model_config["qwen_asr_model"]).name,
            "asr_model": self._model_config["qwen_asr_model"],
            "asr_backend": "qwen3-asr-transformers",
            "asr_model_sha256": hashes["asr_model_sha256"],
            "required_models": verified,
            "model_verification": {
                "status": self._verification_status,
                "strict_hashes": self._model_verifier.strict_hashes,
                "manifest_path": str(self._model_verifier.manifest_path),
                "checked_at_epoch": self._verification_checked_at,
                "error": self._verification_error,
            },
            "capabilities_on_disk": self.optional_capabilities_on_disk(),
            "error": error,
        }
        if deep and ready:
            try:
                status["worker"] = self._worker.health(timeout=10)
                status["status"] = "ready"
            except WorkerError as exc:
                status["status"] = "not_ready"
                status["error"] = str(exc)
        return status

    def unload_model(self) -> None:
        with self._start_lock:
            self._worker.stop(reason="model unload")
            with self._verification_lock:
                self._reset_verification_cache()
            self.model = None

    def shutdown(self) -> None:
        with self._start_lock:
            self._worker.stop(reason="application shutdown")
            with self._verification_lock:
                self._reset_verification_cache()
            self.model = None

    def check_and_unload_if_idle(self) -> None:
        if (
            self._worker.is_running()
            and time.time() - self._last_used_time > self._idle_timeout
        ):
            self.unload_model()


sherpa_onnx_model_service = SherpaONNXModelService()


__all__ = ["SherpaONNXModelService", "sherpa_onnx_model_service"]
