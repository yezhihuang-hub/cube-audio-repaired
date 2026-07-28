"""Request-correlated Sherpa-ONNX subprocess worker.

The parent process owns one dispatcher thread and a ``request_id -> Future``
mapping.  No caller reads the shared result queue directly, which prevents the
cross-request/cross-chunk result swap present in the original implementation.
"""

from __future__ import annotations

from concurrent.futures import Future, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
import logging
import multiprocessing
from multiprocessing.queues import Queue
from pathlib import Path
from queue import Empty
import os
import threading
import time
import traceback
from typing import Any, Callable, Mapping

from audio.service.asr.qwen3_asr_backend import (
    DEFAULT_QWEN3_ASR_MODEL,
    Qwen3ASRBackend,
)
from audio.service.asr.sherpa_qwen3_asr_backend import (
    DEFAULT_SHERPA_QWEN3_DECODER_FILE,
    DEFAULT_SHERPA_QWEN3_ENCODER_FILE,
    DEFAULT_SHERPA_QWEN3_MODEL_DIR,
    SherpaQwen3ASRBackend,
    sherpa_qwen3_model_files,
)
from uuid import uuid4

logger = logging.getLogger(__name__)

DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE = (
    "3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx"
)
TRANSFORMERS_QWEN3_ASR_BACKEND = "qwen3-asr-transformers"
SHERPA_QWEN3_ASR_BACKEND = "qwen3-asr-sherpa-onnx"
DEFAULT_QWEN3_ASR_BACKEND = SHERPA_QWEN3_ASR_BACKEND


class WorkerError(RuntimeError):
    """Base exception for local worker lifecycle and remote operation errors."""


class WorkerStartupError(WorkerError):
    """The subprocess failed before reporting READY."""


class WorkerTimeoutError(WorkerError):
    """An operation exceeded its deadline and the worker was recycled."""


class WorkerRemoteError(WorkerError):
    """A correlated operation failed in the child process."""

    def __init__(self, message: str, *, error_type: str = "WorkerRemoteError"):
        super().__init__(message)
        self.error_type = error_type


@dataclass(frozen=True)
class WorkerRequest:
    request_id: str
    operation: str
    payload: dict[str, Any]

    def to_message(self) -> dict[str, Any]:
        return {
            "kind": "request",
            "request_id": self.request_id,
            "operation": self.operation,
            "payload": self.payload,
        }


@dataclass(frozen=True)
class WorkerResponse:
    request_id: str
    ok: bool
    payload: Any = None
    error: str | None = None
    error_type: str | None = None

    @classmethod
    def from_message(cls, message: Mapping[str, Any]) -> "WorkerResponse":
        return cls(
            request_id=str(message["request_id"]),
            ok=bool(message.get("ok")),
            payload=message.get("payload"),
            error=message.get("error"),
            error_type=message.get("error_type"),
        )


def _speaker_embedding_model_file() -> str:
    """Return the configured filename while keeping it inside the model root."""

    value = os.environ.get(
        "SPEAKER_EMBEDDING_MODEL_FILE",
        DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE,
    ).strip()
    if (
        not value
        or Path(value).name != value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
    ):
        raise ValueError(
            "SPEAKER_EMBEDDING_MODEL_FILE must be a filename, not a path"
        )
    return value


def _asr_backend() -> str:
    value = os.environ.get(
        "QWEN3_ASR_BACKEND", DEFAULT_QWEN3_ASR_BACKEND
    ).strip().lower()
    aliases = {
        "transformers": TRANSFORMERS_QWEN3_ASR_BACKEND,
        TRANSFORMERS_QWEN3_ASR_BACKEND: TRANSFORMERS_QWEN3_ASR_BACKEND,
        "sherpa": SHERPA_QWEN3_ASR_BACKEND,
        "sherpa-onnx": SHERPA_QWEN3_ASR_BACKEND,
        SHERPA_QWEN3_ASR_BACKEND: SHERPA_QWEN3_ASR_BACKEND,
    }
    try:
        return aliases[value]
    except KeyError as exc:
        raise ValueError(
            "QWEN3_ASR_BACKEND must be one of: transformers, sherpa-onnx"
        ) from exc


def _sherpa_qwen_model_filename(environment_name: str, default: str) -> str:
    value = os.environ.get(environment_name, default).strip()
    if (
        not value
        or Path(value).name != value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or not value.lower().endswith(".onnx")
    ):
        raise ValueError(
            f"{environment_name} must be an ONNX filename, not a path"
        )
    return value


def build_model_config(model_prefix: str | Path | None = None) -> dict[str, Any]:
    prefix = Path(
        model_prefix
        or os.environ.get("MODEL_PATH_PREFIX")
        or os.environ.get("AVS_MODEL_CONFIG__MODEL_PATH")
        or "./models"
    ).resolve()
    configured_qwen_path = os.environ.get("QWEN3_ASR_MODEL_PATH", "").strip()
    configured_qwen_model = os.environ.get("QWEN3_ASR_MODEL", "").strip()
    bundled_qwen_model = prefix / "Qwen3-ASR-0.6B-hf"
    if configured_qwen_path:
        qwen_asr_model = str(Path(configured_qwen_path).expanduser().resolve())
    elif configured_qwen_model:
        qwen_asr_model = configured_qwen_model
    elif (bundled_qwen_model / "config.json").is_file():
        qwen_asr_model = str(bundled_qwen_model.resolve())
    else:
        qwen_asr_model = DEFAULT_QWEN3_ASR_MODEL
    configured_sherpa_qwen_path = os.environ.get(
        "SHERPA_QWEN3_ASR_MODEL_PATH", ""
    ).strip()
    if configured_sherpa_qwen_path:
        sherpa_qwen_asr_model = str(
            Path(configured_sherpa_qwen_path).expanduser().resolve()
        )
    else:
        sherpa_qwen_asr_model = str(
            (prefix / DEFAULT_SHERPA_QWEN3_MODEL_DIR).resolve()
        )
    speaker_embedding_model_file = _speaker_embedding_model_file()
    return {
        "model_prefix": str(prefix),
        "asr_backend": _asr_backend(),
        "qwen_asr_model": qwen_asr_model,
        "qwen_asr_device": os.environ.get("QWEN3_ASR_DEVICE", "auto"),
        "qwen_asr_dtype": os.environ.get("QWEN3_ASR_DTYPE", "auto"),
        "qwen_asr_max_new_tokens": int(
            os.environ.get("QWEN3_ASR_MAX_NEW_TOKENS", "256")
        ),
        "qwen_asr_batch_size": int(os.environ.get("QWEN3_ASR_BATCH_SIZE", "4")),
        "sherpa_qwen_asr_model": sherpa_qwen_asr_model,
        "sherpa_qwen_encoder_file": _sherpa_qwen_model_filename(
            "SHERPA_QWEN3_ENCODER_FILE",
            DEFAULT_SHERPA_QWEN3_ENCODER_FILE,
        ),
        "sherpa_qwen_decoder_file": _sherpa_qwen_model_filename(
            "SHERPA_QWEN3_DECODER_FILE",
            DEFAULT_SHERPA_QWEN3_DECODER_FILE,
        ),
        "sherpa_qwen_max_total_len": int(
            os.environ.get("SHERPA_QWEN3_MAX_TOTAL_LEN", "512")
        ),
        "segmentation_model": str(
            prefix / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
        ),
        "embedding_model": str(prefix / speaker_embedding_model_file),
        "speaker_embedding_model_file": speaker_embedding_model_file,
        "vad_model": str(prefix / "silero_vad.onnx"),
        "provider": os.environ.get("SHERPA_PROVIDER", "cpu").lower(),
        "num_threads": int(os.environ.get("SHERPA_NUM_THREADS", "4")),
        "diarization_threshold": float(
            os.environ.get("DIARIZATION_CLUSTER_THRESHOLD", "0.65")
        ),
        "diarization_min_duration_on": float(
            os.environ.get("DIARIZATION_MIN_DURATION_ON", "0.30")
        ),
        "diarization_min_duration_off": float(
            os.environ.get("DIARIZATION_MIN_DURATION_OFF", "0.50")
        ),
        "diarization_boundary_merge_gap_ms": int(
            os.environ.get("DIARIZATION_BOUNDARY_MERGE_GAP_MS", "800")
        ),
        "diarization_short_turn_smoothing_ms": int(
            os.environ.get("DIARIZATION_SHORT_TURN_SMOOTHING_MS", "0")
        ),
        "diarization_spectral_max_speakers": int(
            os.environ.get("DIARIZATION_SPECTRAL_MAX_SPEAKERS", "20")
        ),
        "diarization_spectral_max_size": int(
            os.environ.get("DIARIZATION_SPECTRAL_MAX_SIZE", "400")
        ),
        "diarization_spectral_min_neighbors": int(
            os.environ.get("DIARIZATION_SPECTRAL_MIN_NEIGHBORS", "6")
        ),
        "diarization_spectral_min_cluster_windows": int(
            os.environ.get(
                "DIARIZATION_SPECTRAL_MIN_CLUSTER_WINDOWS", "4"
            )
        ),
        "diarization_spectral_merge_cosine": float(
            os.environ.get("DIARIZATION_SPECTRAL_MERGE_COSINE", "0.8")
        ),
        "diarization_spectral_blas_threads": int(
            os.environ.get("DIARIZATION_SPECTRAL_BLAS_THREADS", "1")
        ),
        "diarization_window_seconds": float(
            os.environ.get("DIARIZATION_WINDOW_SECONDS", "1.5")
        ),
        "diarization_window_step_seconds": float(
            os.environ.get("DIARIZATION_WINDOW_STEP_SECONDS", "0.75")
        ),
        "diarization_paragraph_merge_gap_ms": int(
            os.environ.get("DIARIZATION_PARAGRAPH_MERGE_GAP_MS", "3000")
        ),
        "diarization_paragraph_max_duration_ms": int(
            os.environ.get("DIARIZATION_PARAGRAPH_MAX_DURATION_MS", "45000")
        ),
        "max_segment_seconds": float(
            os.environ.get("ASR_MAX_SEGMENT_SECONDS", "28")
        ),
    }


def selected_asr_model_path(config: Mapping[str, Any]) -> str:
    if config["asr_backend"] == SHERPA_QWEN3_ASR_BACKEND:
        return str(config["sherpa_qwen_asr_model"])
    return str(config["qwen_asr_model"])


def selected_asr_required_paths(
    config: Mapping[str, Any],
) -> tuple[Path, ...]:
    if config["asr_backend"] == SHERPA_QWEN3_ASR_BACKEND:
        root = Path(str(config["sherpa_qwen_asr_model"]))
        return tuple(
            root / relative
            for relative in sherpa_qwen3_model_files(
                str(config["sherpa_qwen_encoder_file"]),
                str(config["sherpa_qwen_decoder_file"]),
            )
        )
    root = Path(str(config["qwen_asr_model"]))
    if not (root.is_absolute() or root.exists()):
        return ()
    return tuple(
        root / filename
        for filename in (
            "config.json",
            "model.safetensors",
            "processor_config.json",
            "tokenizer.json",
        )
    )


def selected_asr_primary_path(config: Mapping[str, Any]) -> Path | None:
    required = selected_asr_required_paths(config)
    if not required:
        return None
    if config["asr_backend"] == SHERPA_QWEN3_ASR_BACKEND:
        decoder = (
            Path(str(config["sherpa_qwen_asr_model"]))
            / str(config["sherpa_qwen_decoder_file"])
        )
        if ".int8." not in decoder.name.lower():
            return Path(f"{decoder}.data")
        return decoder
    return Path(str(config["qwen_asr_model"])) / "model.safetensors"


def selected_model_metadata(config: Mapping[str, Any]) -> dict[str, str]:
    """Stable, non-secret model selection metadata for health/results/tests."""

    selected_model = selected_asr_model_path(config)
    metadata = {
        "asr_backend": str(config["asr_backend"]),
        "asr_model_file": Path(selected_model).name,
        "asr_model": selected_model,
        "speaker_embedding_model_file": str(
            config["speaker_embedding_model_file"]
        ),
    }
    for key in ("asr_model_sha256", "speaker_embedding_model_sha256"):
        value = config.get(key)
        if value:
            metadata[key] = str(value)
    return metadata


class _SherpaRuntime:
    """All model objects live here and are constructed once per subprocess."""

    def __init__(self, config: Mapping[str, Any]):
        import sherpa_onnx

        self.sherpa_onnx = sherpa_onnx
        self.config = dict(config)
        self.provider = str(self.config.get("provider", "cpu"))
        if self.provider not in {"cpu", "cuda"}:
            raise ValueError("SHERPA_PROVIDER must be 'cpu' or 'cuda'")
        self.num_threads = int(self.config.get("num_threads", 4))
        self.initialization_warnings: list[str] = []

        if self.config["asr_backend"] == SHERPA_QWEN3_ASR_BACKEND:
            self.asr = SherpaQwen3ASRBackend(
                model_dir=str(self.config["sherpa_qwen_asr_model"]),
                provider=self.provider,
                num_threads=self.num_threads,
                max_total_len=int(self.config["sherpa_qwen_max_total_len"]),
                max_new_tokens=int(self.config["qwen_asr_max_new_tokens"]),
                batch_size=int(self.config["qwen_asr_batch_size"]),
                encoder_filename=str(
                    self.config["sherpa_qwen_encoder_file"]
                ),
                decoder_filename=str(
                    self.config["sherpa_qwen_decoder_file"]
                ),
                sherpa_module=self.sherpa_onnx,
            )
        else:
            self.asr = Qwen3ASRBackend(
                model_name_or_path=str(self.config["qwen_asr_model"]),
                device=str(self.config["qwen_asr_device"]),
                dtype=str(self.config["qwen_asr_dtype"]),
                max_new_tokens=int(self.config["qwen_asr_max_new_tokens"]),
                batch_size=int(self.config["qwen_asr_batch_size"]),
            )
        # Readiness means the selected Qwen model is actually loaded.  There is
        # deliberately no Paraformer fallback on this endpoint.
        self.asr.load()
        self._diarizers: dict[int, Any] = {}
        self.diarizer = self._init_diarizer(num_clusters=0)
        if self.diarizer is not None:
            self._diarizers[0] = self.diarizer
        self.embedding_extractor = self._init_embedding_extractor()
        self.vad_config = self._init_vad_config()
        self._require_production_capabilities()

    def _require_production_capabilities(self) -> None:
        """Fail startup when the formal Sherpa chain cannot serve AIOS.

        The legacy AIOS endpoint enables diarization by default.  Treating the
        diarizer and the standalone speaker extractor as optional would let the
        worker report READY and defer the failure until the first real request.
        The Transformers implementation remains a historical A/B path; this
        production gate is intentionally scoped to the selected Sherpa backend.
        """

        if self.config.get("asr_backend") != SHERPA_QWEN3_ASR_BACKEND:
            return

        missing: list[str] = []
        if self.diarizer is None:
            missing.append("diarization")
        if self.embedding_extractor is None:
            missing.append("speaker_embedding")
        if not missing:
            return

        detail = "; ".join(self.initialization_warnings)
        suffix = f"; initialization warnings: {detail}" if detail else ""
        raise RuntimeError(
            "required Sherpa production capabilities failed to initialize: "
            + ", ".join(missing)
            + suffix
        )

    @staticmethod
    def _usable_file(path: str) -> bool:
        candidate = Path(path)
        return candidate.is_file() and candidate.stat().st_size > 0

    def _optional_failure(self, capability: str, exc: Exception) -> None:
        warning = f"{capability} unavailable: {type(exc).__name__}: {exc}"
        self.initialization_warnings.append(warning)
        logger.warning(warning)

    def _embedding_config(self) -> Any:
        return self.sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=self.config["embedding_model"],
            num_threads=self.num_threads,
            provider=self.provider,
        )

    def _init_embedding_extractor(self) -> Any:
        if not self._usable_file(self.config["embedding_model"]):
            self.initialization_warnings.append("speaker embedding model is not installed")
            return None
        try:
            config = self._embedding_config()
            if hasattr(config, "validate") and not config.validate():
                raise RuntimeError("speaker embedding configuration is invalid")
            return self.sherpa_onnx.SpeakerEmbeddingExtractor(config)
        except Exception as exc:  # optional capability
            self._optional_failure("speaker embedding", exc)
            return None

    def _init_diarizer(self, *, num_clusters: int = 0) -> Any:
        if not self._usable_file(self.config["segmentation_model"]):
            self.initialization_warnings.append("speaker segmentation model is not installed")
            return None
        if not self._usable_file(self.config["embedding_model"]):
            return None
        try:
            segmentation = self.sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=self.sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=self.config["segmentation_model"]
                ),
                num_threads=self.num_threads,
                provider=self.provider,
            )
            clustering = self.sherpa_onnx.FastClusteringConfig(
                num_clusters=num_clusters,
                threshold=float(self.config["diarization_threshold"]),
            )
            config = self.sherpa_onnx.OfflineSpeakerDiarizationConfig(
                segmentation=segmentation,
                embedding=self._embedding_config(),
                clustering=clustering,
                min_duration_on=float(
                    self.config["diarization_min_duration_on"]
                ),
                min_duration_off=float(
                    self.config["diarization_min_duration_off"]
                ),
            )
            if hasattr(config, "validate") and not config.validate():
                raise RuntimeError("speaker diarization configuration is invalid")
            return self.sherpa_onnx.OfflineSpeakerDiarization(config)
        except Exception as exc:  # optional capability
            self._optional_failure("speaker diarization", exc)
            return None

    def _get_diarizer(self, num_speakers: int) -> Any:
        if num_speakers in self._diarizers:
            return self._diarizers[num_speakers]
        diarizer = self._init_diarizer(num_clusters=num_speakers)
        if diarizer is None:
            raise RuntimeError(
                f"could not initialize diarizer for num_speakers={num_speakers}"
            )
        self._diarizers[num_speakers] = diarizer
        return diarizer

    def _init_vad_config(self) -> Any:
        if not self._usable_file(self.config["vad_model"]):
            self.initialization_warnings.append(
                "Silero VAD model is not installed; energy VAD fallback is active"
            )
            return None
        try:
            config = self.sherpa_onnx.VadModelConfig()
            config.silero_vad.model = self.config["vad_model"]
            config.silero_vad.threshold = 0.5
            config.silero_vad.min_silence_duration = 0.35
            config.silero_vad.min_speech_duration = 0.18
            config.silero_vad.max_speech_duration = float(
                self.config.get("max_segment_seconds", 28)
            )
            config.sample_rate = 16_000
            config.num_threads = self.num_threads
            config.provider = self.provider
            if hasattr(config, "validate") and not config.validate():
                raise RuntimeError("Silero VAD configuration is invalid")
            return config
        except Exception as exc:  # optional capability
            self._optional_failure("Silero VAD", exc)
            return None

    def capabilities(self) -> dict[str, Any]:
        return {
            "asr": True,
            "punctuation": "qwen3-native",
            "vad": "silero" if self.vad_config is not None else "energy-fallback",
            "diarization": self.diarizer is not None,
            "speaker_embedding": self.embedding_extractor is not None,
            "provider": self.provider,
            "qwen_device": self.asr.device,
            "qwen_dtype": self.asr.dtype,
            "num_threads": self.num_threads,
            "sherpa_onnx_version": str(
                getattr(self.sherpa_onnx, "__version__", "unknown")
            ),
            **selected_model_metadata(self.config),
            "diarization_threshold": float(self.config["diarization_threshold"]),
            "diarization_min_duration_on": float(
                self.config["diarization_min_duration_on"]
            ),
            "diarization_min_duration_off": float(
                self.config["diarization_min_duration_off"]
            ),
            "diarization_boundary_merge_gap_ms": int(
                self.config["diarization_boundary_merge_gap_ms"]
            ),
            "diarization_short_turn_smoothing_ms": int(
                self.config["diarization_short_turn_smoothing_ms"]
            ),
            "diarization_backend": (
                "spectralcluster-0.2.22+3d-speaker-adapter"
            ),
            "diarization_spectral_max_speakers": int(
                self.config["diarization_spectral_max_speakers"]
            ),
            "diarization_spectral_max_size": int(
                self.config["diarization_spectral_max_size"]
            ),
            "diarization_spectral_min_neighbors": int(
                self.config["diarization_spectral_min_neighbors"]
            ),
            "diarization_spectral_min_cluster_windows": int(
                self.config["diarization_spectral_min_cluster_windows"]
            ),
            "diarization_spectral_merge_cosine": float(
                self.config["diarization_spectral_merge_cosine"]
            ),
            "diarization_window_seconds": float(
                self.config["diarization_window_seconds"]
            ),
            "diarization_window_step_seconds": float(
                self.config["diarization_window_step_seconds"]
            ),
            "diarization_paragraph_merge_gap_ms": int(
                self.config["diarization_paragraph_merge_gap_ms"]
            ),
            "diarization_paragraph_max_duration_ms": int(
                self.config["diarization_paragraph_max_duration_ms"]
            ),
            "warnings": list(self.initialization_warnings),
        }

    @staticmethod
    def _load_wav(wav_path: str) -> tuple[Any, int]:
        import numpy as np
        import soundfile as sf

        audio, sample_rate = sf.read(wav_path, dtype="float32", always_2d=True)
        if int(sample_rate) != 16_000:
            raise ValueError(
                f"worker accepts normalized 16 kHz WAV only; got {sample_rate} Hz"
            )
        if audio.shape[1] != 1:
            raise ValueError(
                f"worker accepts normalized mono WAV only; got {audio.shape[1]} channels"
            )
        waveform = audio[:, 0].astype(np.float32, copy=False)
        if len(waveform) == 0:
            raise ValueError("audio contains no samples")
        if not np.isfinite(waveform).all():
            raise ValueError("audio contains NaN or infinite samples")
        return waveform, 16_000

    def _silero_vad_segments(self, audio: Any) -> list[tuple[float, float]]:
        if self.vad_config is None:
            return []
        vad = self.sherpa_onnx.VoiceActivityDetector(
            self.vad_config,
            buffer_size_in_seconds=max(60, int(len(audio) / 16_000) + 10),
        )
        window_size = int(self.vad_config.silero_vad.window_size)
        offset = 0
        while offset < len(audio):
            vad.accept_waveform(audio[offset : offset + window_size])
            offset += window_size
        vad.flush()
        output: list[tuple[float, float]] = []
        while not vad.empty():
            segment = vad.front
            begin = float(segment.start) / 16_000
            end = begin + len(segment.samples) / 16_000
            output.append((begin, end))
            vad.pop()
        return output

    def _speech_segments(self, audio: Any) -> tuple[list[tuple[float, float]], list[str]]:
        from audio.service.audio_normalizer import detect_energy_speech_segments

        warnings: list[str] = []
        if self.vad_config is not None:
            try:
                return self._silero_vad_segments(audio), warnings
            except Exception as exc:
                warnings.append(
                    f"Silero VAD failed; energy fallback used: {type(exc).__name__}: {exc}"
                )
        return detect_energy_speech_segments(audio, 16_000), warnings

    def _diarization_segments(
        self, audio: Any, *, num_speakers: int = 0
    ) -> list[dict[str, Any]]:
        diarizer = self._get_diarizer(num_speakers)
        if diarizer is None:
            return []
        result = diarizer.process(audio)
        events = result.sort_by_start_time()
        return [
            {
                "start": int(round(float(event.start) * 1000)),
                "end": int(round(float(event.end) * 1000)),
                "spk": str(event.speaker),
            }
            for event in events
            if float(event.end) > float(event.start)
        ]

    def _compute_speaker_embedding(self, samples: Any) -> Any:
        import numpy as np

        if self.embedding_extractor is None:
            raise RuntimeError("speaker embedding capability is unavailable")
        speech = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
        if len(speech) < 8_000:
            raise ValueError("speaker embedding requires at least 0.5 seconds")
        if not np.isfinite(speech).all():
            raise ValueError("speaker embedding samples are not finite")

        stream = self.embedding_extractor.create_stream()
        stream.accept_waveform(16_000, speech)
        if hasattr(self.embedding_extractor, "is_ready"):
            if not self.embedding_extractor.is_ready(stream):
                raise RuntimeError("speaker embedding stream is not ready")
        elif hasattr(self.embedding_extractor, "ready"):
            if not self.embedding_extractor.ready(stream):
                raise RuntimeError("speaker embedding stream is not ready")
        embedding = np.asarray(
            self.embedding_extractor.compute(stream), dtype=np.float32
        ).reshape(-1)
        norm = float(np.linalg.norm(embedding))
        if not np.isfinite(embedding).all() or norm <= 0:
            raise RuntimeError("speaker model returned an invalid embedding")
        return embedding / norm

    def _spectral_diarization_segments(
        self,
        audio: Any,
        speech_ranges: list[tuple[float, float]],
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """Run the 3D-Speaker window path with SpectralCluster."""

        import numpy as np

        from audio.service.speaker_clustering import (
            compress_labeled_windows,
            speaker_windows,
            spectral_cluster_labels,
        )

        duration_seconds = float(self.config["diarization_window_seconds"])
        step_seconds = float(self.config["diarization_window_step_seconds"])
        if duration_seconds < 0.5 or step_seconds <= 0:
            raise ValueError("invalid diarization speaker-window configuration")

        windows = speaker_windows(
            speech_ranges,
            duration_seconds=duration_seconds,
            step_seconds=step_seconds,
        )
        valid_windows: list[tuple[float, float]] = []
        embeddings: list[Any] = []
        for start, end in windows:
            begin_sample = max(0, int(round(start * 16_000)))
            end_sample = min(len(audio), int(round(end * 16_000)))
            samples = np.ascontiguousarray(
                audio[begin_sample:end_sample],
                dtype=np.float32,
            )
            if len(samples) < 8_000:
                continue
            embeddings.append(self._compute_speaker_embedding(samples))
            valid_windows.append((start, end))

        if not embeddings:
            return [], {"window_count": 0, "speaker_count": 0}
        labels = spectral_cluster_labels(
            np.stack(embeddings),
            max_speakers=int(
                self.config["diarization_spectral_max_speakers"]
            ),
            max_spectral_size=int(
                self.config["diarization_spectral_max_size"]
            ),
            minimum_neighbors=int(
                self.config["diarization_spectral_min_neighbors"]
            ),
            minimum_cluster_size=int(
                self.config["diarization_spectral_min_cluster_windows"]
            ),
            merge_cosine=float(
                self.config["diarization_spectral_merge_cosine"]
            ),
            blas_threads=int(
                self.config["diarization_spectral_blas_threads"]
            ),
        )
        return compress_labeled_windows(valid_windows, labels), {
            "window_count": len(valid_windows),
            "speaker_count": len(set(labels)),
        }

    def _decode_samples(
        self,
        audio: Any,
        *,
        language: str | None,
        hotwords: str | None,
    ) -> str:
        return self.asr.transcribe(audio, language=language, hotwords=hotwords)

    def recognize(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        import numpy as np

        from audio.service.audio_normalizer import is_silence
        from audio.service.result_aggregation import (
            aggregate_recognition_result,
            merge_adjacent_segments,
            relabel_speakers_by_first_appearance,
            smooth_short_speaker_turns,
            split_long_segments,
        )

        wav_path = str(payload["wav_path"])
        hotwords = str(payload.get("hotwords") or "").strip()
        language = str(payload.get("language") or "zh-CN").strip()
        audio, sample_rate = self._load_wav(wav_path)
        duration_ms = int(round(len(audio) / sample_rate * 1000))
        warnings = list(self.initialization_warnings)
        key = str(payload.get("key") or Path(wav_path).stem)

        if is_silence(audio):
            warnings.append("NO_SPEECH")
            return aggregate_recognition_result(
                key=key,
                duration_ms=duration_ms,
                segments=[],
                warnings=warnings,
                model_metadata=self.capabilities(),
            )

        vad_ranges, vad_warnings = self._speech_segments(audio)
        warnings.extend(vad_warnings)
        if not vad_ranges:
            warnings.append("NO_SPEECH")
            return aggregate_recognition_result(
                key=key,
                duration_ms=duration_ms,
                segments=[],
                warnings=warnings,
                model_metadata=self.capabilities(),
            )

        diarize = bool(payload.get("diarize", True))
        num_speakers = int(payload.get("num_speakers") or 0)
        if num_speakers < 0 or num_speakers > 20:
            raise ValueError("num_speakers must be between 1 and 20, or omitted")
        boundaries: list[dict[str, Any]] = []
        if diarize and self.embedding_extractor is None:
            raise RuntimeError(
                "diarization was requested but the speaker embedding model is unavailable"
            )
        if diarize and num_speakers > 0 and self.diarizer is None:
            raise RuntimeError(
                "fixed-count diarization was requested but the segmentation model is unavailable"
            )
        if diarize and num_speakers > 0:
            try:
                boundaries = self._diarization_segments(
                    audio, num_speakers=num_speakers
                )
            except Exception as exc:
                raise RuntimeError(
                    "fixed-count Sherpa diarization failed: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
        elif diarize:
            try:
                boundaries, clustering_info = (
                    self._spectral_diarization_segments(audio, vad_ranges)
                )
                warnings.append(
                    "automatic SpectralCluster diarization estimated "
                    f"{clustering_info['speaker_count']} speakers from "
                    f"{clustering_info['window_count']} speech windows"
                )
            except Exception as exc:
                raise RuntimeError(
                    "automatic SpectralCluster diarization failed: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

        if boundaries:
            # Both the automatic spectral path and fixed-count Sherpa path
            # operate over the complete logical audio. Speaker IDs therefore
            # have file-global scope, unlike the original per-30s chunks.
            boundaries = smooth_short_speaker_turns(
                boundaries,
                max_duration_ms=int(
                    self.config["diarization_short_turn_smoothing_ms"]
                ),
                max_gap_ms=int(
                    self.config["diarization_boundary_merge_gap_ms"]
                ),
            )
            boundaries = merge_adjacent_segments(
                boundaries,
                max_gap_ms=int(
                    self.config["diarization_boundary_merge_gap_ms"]
                ),
                require_same_speaker=True,
            )
            boundaries = relabel_speakers_by_first_appearance(boundaries)
        else:
            if diarize:
                warnings.append(
                    "global diarization found no events; VAD single-speaker boundaries used"
                )
            boundaries = [
                {
                    "start": int(round(begin * 1000)),
                    "end": int(round(end * 1000)),
                    "spk": "0",
                }
                for begin, end in vad_ranges
            ]

        boundaries = split_long_segments(
            boundaries,
            max_duration_ms=max(
                1_000, int(float(self.config.get("max_segment_seconds", 28)) * 1000)
            ),
        )
        allow_partial = bool(payload.get("allow_partial", False))
        output: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        decode_jobs: list[tuple[int, int, str, Any]] = []
        for boundary in boundaries:
            start = max(0, int(boundary["start"]))
            end = min(duration_ms, int(boundary["end"]))
            if end - start < 100:
                continue
            begin_sample = int(round(start * sample_rate / 1000))
            end_sample = int(round(end * sample_rate / 1000))
            decode_jobs.append(
                (
                    start,
                    end,
                    str(boundary.get("spk", "0")),
                    np.ascontiguousarray(
                        audio[begin_sample:end_sample], dtype=np.float32
                    ),
                )
            )

        try:
            decoded_texts = self.asr.transcribe_batch(
                [job[3] for job in decode_jobs],
                language=language,
                hotwords=hotwords or None,
            )
            for (start, end, speaker, _), text in zip(
                decode_jobs, decoded_texts, strict=True
            ):
                output.append(
                    {
                        "start": start,
                        "end": end,
                        "spk": speaker,
                        "text": text,
                        "status": "ok",
                    }
                )
        except Exception as batch_exc:
            if not allow_partial:
                raise RuntimeError(
                    f"Qwen3-ASR failed for logical audio: {batch_exc}"
                ) from batch_exc
            # Partial mode is intentionally slower: retry each real interval so
            # one bad segment does not discard successful transcriptions.
            for start, end, speaker, samples in decode_jobs:
                try:
                    text = self._decode_samples(
                        samples, language=language, hotwords=hotwords or None
                    )
                    output.append(
                        {
                            "start": start,
                            "end": end,
                            "spk": speaker,
                            "text": text,
                            "status": "ok",
                        }
                    )
                except Exception as exc:
                    failure = {
                        "start": start,
                        "end": end,
                        "spk": speaker,
                        "text": "",
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    failures.append(failure)
                    output.append(failure)

        if not output and decode_jobs:
            raise RuntimeError("Qwen3-ASR returned no segment results")

        if failures:
            warnings.append(f"{len(failures)} segment(s) failed")
        output = merge_adjacent_segments(
            output,
            max_gap_ms=int(
                self.config["diarization_paragraph_merge_gap_ms"]
            ),
            require_same_speaker=True,
            max_duration_ms=int(
                self.config["diarization_paragraph_max_duration_ms"]
            ),
        )
        output = relabel_speakers_by_first_appearance(output)
        return aggregate_recognition_result(
            key=key,
            duration_ms=duration_ms,
            segments=output,
            warnings=warnings,
            partial=bool(failures),
            model_metadata=self.capabilities(),
        )

    def extract_embedding(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        import numpy as np

        from audio.service.audio_normalizer import is_silence

        if self.embedding_extractor is None:
            raise RuntimeError("speaker embedding capability is unavailable")
        audio, _ = self._load_wav(str(payload["wav_path"]))
        # Speaker verification must accept legitimate far-field recordings at
        # very low gain.  Use a near-zero guard here instead of the ASR silence
        # thresholds: the 3D-Speaker public test set contains valid speech with
        # peak ~= 0.0026 and RMS ~= 0.00056.  Exact/near-digital silence is
        # still rejected, while loudness no longer decides speaker eligibility.
        if is_silence(audio, peak_threshold=1e-5, rms_threshold=1e-6):
            raise ValueError("NO_SPEECH: digital or near-zero audio")

        # Speaker-verification corpora contain valid far-field and low-SNR
        # utterances that an ASR-tuned Silero threshold can reject.  The
        # published CAM++ recipe embeds the utterance itself; it does not make
        # successful extraction conditional on ASR VAD.  Keep the strict
        # silence guard above, then pass the complete normalized utterance to
        # the speaker model.  This also makes enrollment and public-trial
        # scoring follow the same deterministic preprocessing contract.
        speech = np.ascontiguousarray(audio, dtype=np.float32)
        if len(speech) < 8_000:
            raise ValueError("speaker embedding requires at least 0.5 seconds of audio")
        embedding = self._compute_speaker_embedding(speech)
        return {
            "embedding": embedding.astype(float).tolist(),
            "dimension": int(len(embedding)),
            "speech_seconds": round(len(speech) / 16_000, 6),
            "preprocessing": "full_utterance_after_near_zero_guard",
            "warnings": [],
            "model_metadata": self.capabilities(),
        }

    def handle(self, operation: str, payload: Mapping[str, Any]) -> Any:
        if operation == "recognize":
            return self.recognize(payload)
        if operation == "speaker_embedding":
            return self.extract_embedding(payload)
        if operation == "health":
            return {"status": "ready", "capabilities": self.capabilities()}
        raise ValueError(f"unknown worker operation: {operation}")


def _worker_main(task_queue: Queue, result_queue: Queue, config: dict[str, Any]) -> None:
    """Subprocess entry point; must remain module-level for Windows spawn."""

    try:
        runtime = _SherpaRuntime(config)
        result_queue.put(
            {
                "kind": "ready",
                "ok": True,
                "payload": runtime.capabilities(),
            }
        )
    except BaseException as exc:
        result_queue.put(
            {
                "kind": "ready",
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "error_type": type(exc).__name__,
                "traceback": traceback.format_exc(),
            }
        )
        return

    while True:
        try:
            message = task_queue.get()
        except (EOFError, OSError, KeyboardInterrupt):
            break
        if not isinstance(message, Mapping):
            continue
        if message.get("kind") == "stop":
            break
        if message.get("kind") != "request":
            continue

        request_id = str(message.get("request_id"))
        try:
            payload = runtime.handle(
                str(message.get("operation")), dict(message.get("payload") or {})
            )
            result_queue.put(
                {
                    "kind": "response",
                    "request_id": request_id,
                    "ok": True,
                    "payload": payload,
                }
            )
        except BaseException as exc:
            result_queue.put(
                {
                    "kind": "response",
                    "request_id": request_id,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "error_type": type(exc).__name__,
                    "traceback": traceback.format_exc(),
                }
            )


def protocol_test_worker_main(
    task_queue: Queue, result_queue: Queue, config: dict[str, Any]
) -> None:
    """Dependency-free worker target for IPC/concurrency contract tests.

    It is never selected by production code.  Tests inject it through
    ``ModelWorker(worker_target=protocol_test_worker_main)`` and can use a
    ``delay`` payload to force responses out of submission order.
    """

    result_queue.put(
        {
            "kind": "ready",
            "ok": True,
            "payload": {"test_worker": True, "config_received": bool(config)},
        }
    )
    responders: list[threading.Thread] = []

    def respond(message: Mapping[str, Any]) -> None:
        payload = dict(message.get("payload") or {})
        time.sleep(max(0.0, float(payload.get("delay", 0))))
        if payload.get("fail"):
            result_queue.put(
                {
                    "kind": "response",
                    "request_id": str(message["request_id"]),
                    "ok": False,
                    "error": str(payload.get("error") or "requested test failure"),
                    "error_type": "ProtocolTestError",
                }
            )
        else:
            result_queue.put(
                {
                    "kind": "response",
                    "request_id": str(message["request_id"]),
                    "ok": True,
                    "payload": payload.get("value", payload),
                }
            )

    while True:
        message = task_queue.get()
        if not isinstance(message, Mapping):
            continue
        if message.get("kind") == "stop":
            break
        if message.get("kind") == "request":
            thread = threading.Thread(target=respond, args=(dict(message),), daemon=True)
            thread.start()
            responders.append(thread)
    for thread in responders:
        thread.join(timeout=2)


class ModelWorker:
    """Thread-safe RPC facade over one model subprocess."""

    def __init__(
        self,
        *,
        model_prefix: str | Path | None = None,
        worker_target: Callable[[Queue, Queue, dict[str, Any]], None] = _worker_main,
        pre_start_check: Callable[[], None] | None = None,
        default_timeout: float = 300,
        start_method: str = "spawn",
    ):
        self._config = build_model_config(model_prefix)
        self._worker_target = worker_target
        self._pre_start_check = pre_start_check
        self._default_timeout = float(default_timeout)
        self._context = multiprocessing.get_context(start_method)

        self._process: multiprocessing.Process | None = None
        self._task_queue: Queue | None = None
        self._result_queue: Queue | None = None
        self._dispatcher_thread: threading.Thread | None = None
        self._dispatcher_stop = threading.Event()
        self._ready_event = threading.Event()
        self._ready_payload: dict[str, Any] | None = None
        self._startup_error: str | None = None
        self._pending: dict[str, Future[Any]] = {}
        self._pending_lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()

    def is_running(self) -> bool:
        process = self._process
        return process is not None and process.is_alive()

    def is_ready(self) -> bool:
        return (
            self.is_running()
            and self._ready_event.is_set()
            and self._startup_error is None
        )

    @property
    def ready_payload(self) -> dict[str, Any] | None:
        return dict(self._ready_payload) if self._ready_payload is not None else None

    def set_pre_start_check(self, check: Callable[[], None] | None) -> None:
        """Install the parent-side gate that must pass before process creation."""

        with self._lifecycle_lock:
            if self.is_running():
                raise WorkerError("cannot change pre-start check while worker is running")
            self._pre_start_check = check

    def set_verified_model_hashes(
        self,
        *,
        asr_model_sha256: str | None,
        speaker_embedding_model_sha256: str | None,
    ) -> None:
        """Inject parent-verified hashes before spawning the model subprocess.

        Hashing is intentionally performed by the parent startup gate exactly
        once.  The child only receives the resulting immutable metadata and
        therefore never re-reads multi-hundred-megabyte model files per request.
        """

        values = {
            "asr_model_sha256": asr_model_sha256,
            "speaker_embedding_model_sha256": speaker_embedding_model_sha256,
        }
        with self._lifecycle_lock:
            if self.is_running():
                raise WorkerError("cannot change verified model hashes while worker is running")
            for key, value in values.items():
                if value is None:
                    self._config.pop(key, None)
                    continue
                normalized = str(value).lower()
                if len(normalized) != 64 or any(
                    char not in "0123456789abcdef" for char in normalized
                ):
                    raise ValueError(f"invalid SHA-256 metadata for {key}: {value!r}")
                self._config[key] = normalized

    def _fail_all_pending(self, exc: BaseException) -> None:
        with self._pending_lock:
            pending = list(self._pending.values())
            self._pending.clear()
        for future in pending:
            if not future.done():
                future.set_exception(exc)

    def _dispatcher_loop(self) -> None:
        assert self._result_queue is not None
        queue = self._result_queue
        while not self._dispatcher_stop.is_set():
            try:
                message = queue.get(timeout=0.25)
            except Empty:
                if self._process is not None and not self._process.is_alive():
                    if not self._ready_event.is_set():
                        self._startup_error = (
                            f"worker exited during startup (exit code {self._process.exitcode})"
                        )
                        self._ready_event.set()
                    self._fail_all_pending(
                        WorkerError(
                            f"model worker exited unexpectedly (exit code {self._process.exitcode})"
                        )
                    )
                    return
                continue
            except (EOFError, OSError) as exc:
                self._fail_all_pending(WorkerError(f"worker result channel closed: {exc}"))
                return

            if not isinstance(message, Mapping):
                continue
            if message.get("kind") == "ready":
                if message.get("ok"):
                    self._ready_payload = dict(message.get("payload") or {})
                else:
                    self._startup_error = str(message.get("error") or "unknown startup error")
                    detail = message.get("traceback")
                    if detail:
                        logger.error("Worker startup traceback:\n%s", detail)
                self._ready_event.set()
                continue
            if message.get("kind") != "response":
                continue

            response = WorkerResponse.from_message(message)
            with self._pending_lock:
                future = self._pending.pop(response.request_id, None)
            if future is None or future.done():
                # A timeout removed this request.  Correlation prevents this late
                # result from ever being delivered to a different caller.
                continue
            if response.ok:
                future.set_result(response.payload)
            else:
                future.set_exception(
                    WorkerRemoteError(
                        response.error or "unknown remote worker error",
                        error_type=response.error_type or "WorkerRemoteError",
                    )
                )

    def start(self, *, timeout: float = 180) -> dict[str, Any]:
        with self._lifecycle_lock:
            if self.is_ready():
                return dict(self._ready_payload or {})
            if self._process is not None:
                self.stop(reason="recycling an incomplete worker", force=True)

            if self._pre_start_check is not None:
                try:
                    self._pre_start_check()
                except WorkerStartupError:
                    raise
                except Exception as exc:
                    raise WorkerStartupError(
                        f"model pre-start verification failed: {type(exc).__name__}: {exc}"
                    ) from exc

            self._task_queue = self._context.Queue()
            self._result_queue = self._context.Queue()
            self._dispatcher_stop = threading.Event()
            self._ready_event = threading.Event()
            self._ready_payload = None
            self._startup_error = None
            self._process = self._context.Process(
                target=self._worker_target,
                args=(self._task_queue, self._result_queue, self._config),
                daemon=True,
                name="cube-audio-model-worker",
            )
            self._process.start()
            self._dispatcher_thread = threading.Thread(
                target=self._dispatcher_loop,
                daemon=True,
                name="cube-audio-result-dispatcher",
            )
            self._dispatcher_thread.start()

            if not self._ready_event.wait(timeout=max(0.1, float(timeout))):
                self.stop(reason="worker READY handshake timed out", force=True)
                raise WorkerStartupError(
                    f"worker did not report READY within {timeout:g} seconds"
                )
            if self._startup_error:
                error = self._startup_error
                self.stop(reason="worker initialization failed", force=True)
                raise WorkerStartupError(error)
            if not self.is_running():
                error = f"worker exited after READY (exit code {self._process.exitcode if self._process else None})"
                self.stop(reason=error, force=True)
                raise WorkerStartupError(error)
            logger.info("Model worker READY: %s", self._ready_payload)
            return dict(self._ready_payload or {})

    def submit(
        self,
        operation: str,
        payload: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> Any:
        if not operation:
            raise ValueError("operation is required")
        with self._lifecycle_lock:
            self.start()
            request = WorkerRequest(
                request_id=uuid4().hex,
                operation=operation,
                payload=dict(payload or {}),
            )
            future: Future[Any] = Future()
            with self._pending_lock:
                self._pending[request.request_id] = future
            try:
                if self._task_queue is None:
                    raise WorkerError("worker task channel is unavailable")
                self._task_queue.put(request.to_message())
            except BaseException:
                with self._pending_lock:
                    self._pending.pop(request.request_id, None)
                raise

        deadline = self._default_timeout if timeout is None else float(timeout)
        try:
            return future.result(timeout=deadline)
        except FutureTimeoutError as exc:
            with self._pending_lock:
                self._pending.pop(request.request_id, None)
            message = (
                f"worker operation {operation!r} ({request.request_id}) exceeded "
                f"{deadline:g} seconds"
            )
            self.stop(reason=message, force=True)
            raise WorkerTimeoutError(message) from exc

    def recognize(
        self,
        wav_path: str,
        hotwords: str | None = None,
        *,
        key: str | None = None,
        language: str | None = "zh-CN",
        diarize: bool = True,
        num_speakers: int | None = None,
        allow_partial: bool = False,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        return self.submit(
            "recognize",
            {
                "wav_path": str(wav_path),
                "hotwords": hotwords or "",
                "key": key,
                "language": language or "zh-CN",
                "diarize": diarize,
                "num_speakers": num_speakers,
                "allow_partial": allow_partial,
            },
            timeout=timeout,
        )

    def extract_embedding(
        self, wav_path: str, *, timeout: float | None = None
    ) -> dict[str, Any]:
        return self.submit(
            "speaker_embedding", {"wav_path": str(wav_path)}, timeout=timeout
        )

    def health(self, *, timeout: float = 10) -> dict[str, Any]:
        return self.submit("health", {}, timeout=timeout)

    def stop(self, *, reason: str = "shutdown", force: bool = False) -> None:
        with self._lifecycle_lock:
            process = self._process
            task_queue = self._task_queue
            dispatcher = self._dispatcher_thread
            if process is not None and process.is_alive() and task_queue is not None:
                try:
                    task_queue.put({"kind": "stop", "reason": reason})
                    if not force:
                        process.join(timeout=15)
                except (OSError, ValueError):
                    pass
            if process is not None and process.is_alive():
                process.terminate()
                process.join(timeout=5)

            self._dispatcher_stop.set()
            self._fail_all_pending(WorkerError(f"model worker stopped: {reason}"))
            if (
                dispatcher is not None
                and dispatcher.is_alive()
                and dispatcher is not threading.current_thread()
            ):
                dispatcher.join(timeout=2)

            for queue in (self._task_queue, self._result_queue):
                if queue is not None:
                    try:
                        queue.close()
                        queue.cancel_join_thread()
                    except (OSError, ValueError):
                        pass
            self._process = None
            self._task_queue = None
            self._result_queue = None
            self._dispatcher_thread = None
            self._ready_payload = None
            self._startup_error = None
            self._ready_event = threading.Event()


__all__ = [
    "DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE",
    "ModelWorker",
    "WorkerError",
    "WorkerRemoteError",
    "WorkerRequest",
    "WorkerResponse",
    "WorkerStartupError",
    "WorkerTimeoutError",
    "build_model_config",
    "protocol_test_worker_main",
    "selected_model_metadata",
]
