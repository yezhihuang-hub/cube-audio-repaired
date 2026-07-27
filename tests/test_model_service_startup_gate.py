from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

from audio.service.asr.sherpa_onnx_model_service import SherpaONNXModelService
from audio.service.asr.sherpa_onnx_worker import (
    SHERPA_QWEN3_ASR_BACKEND,
    WorkerStartupError,
)
from audio.service.asr.sherpa_qwen3_asr_backend import (
    DEFAULT_SHERPA_QWEN3_MODEL_DIR,
    sherpa_qwen3_model_files,
)
from audio.service.model_downloader import (
    DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE,
    ModelDownloader,
)


class CountingVerifier(ModelDownloader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ensure_calls = 0

    def ensure_models_ready(self) -> bool:
        self.ensure_calls += 1
        return super().ensure_models_ready()


class RecordingWorker:
    def __init__(self):
        self.pre_start_check = None
        self.start_calls = 0
        self.start_delay = 0.0
        self.ready = False
        self.hashes: dict[str, str | None] = {}

    def set_pre_start_check(self, check) -> None:
        self.pre_start_check = check

    def set_verified_model_hashes(self, **hashes) -> None:
        if self.ready:
            raise RuntimeError("cannot change verified model hashes while worker is running")
        self.hashes = dict(hashes)

    def start(self, *, timeout: float = 180) -> dict:
        if self.ready:
            return {"fake": True, **self.hashes}
        self.start_calls += 1
        if self.pre_start_check is not None:
            self.pre_start_check()
        if self.start_delay:
            time.sleep(self.start_delay)
        self.ready = True
        return {"fake": True, **self.hashes}

    def is_running(self) -> bool:
        return self.ready

    def is_ready(self) -> bool:
        return self.ready

    def health(self, *, timeout: float = 10) -> dict:
        return {"status": "ready", "capabilities": dict(self.hashes)}

    def recognize(self, *args, **kwargs) -> dict:
        return {"sentence_info": [], "model_metadata": {}}

    def extract_embedding(self, *args, **kwargs) -> dict:
        return {"embedding": [1.0], "dimension": 1, "model_metadata": {}}

    def stop(self, **kwargs) -> None:
        self.ready = False


class ModelServiceStartupGateTests(unittest.TestCase):
    def make_root(self, temporary: str) -> tuple[Path, dict[str, str]]:
        root = Path(temporary) / "models"
        segmentation = (
            root / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
        )
        vad = root / "silero_vad.onnx"
        speaker = root / DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE
        segmentation.parent.mkdir(parents=True)
        segmentation.write_bytes(b"selected segmentation bytes")
        vad.write_bytes(b"selected vad bytes")
        speaker.write_bytes(b"selected speaker bytes")
        qwen = root / DEFAULT_SHERPA_QWEN3_MODEL_DIR
        qwen_files: list[Path] = []
        for filename in sherpa_qwen3_model_files():
            path = qwen / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"selected {filename}".encode())
            qwen_files.append(path)

        files = [segmentation, vad, speaker, *qwen_files]
        hashes = {
            path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
        }
        (root / "MODEL_MANIFEST.json").write_text(
            json.dumps(
                {
                    "files": [
                        {
                            "path": relative_path,
                            "sha256": digest,
                            "required": True,
                        }
                        for relative_path, digest in hashes.items()
                    ]
                }
            ),
            encoding="utf-8",
        )
        return root, hashes

    def make_service(
        self, root: Path
    ) -> tuple[SherpaONNXModelService, RecordingWorker, CountingVerifier]:
        worker = RecordingWorker()
        verifier = CountingVerifier(root, strict_hashes=True)
        with patch.dict(
            os.environ,
            {
                "SPEAKER_EMBEDDING_MODEL_FILE": DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE,
                "QWEN3_ASR_MODEL": "",
                "QWEN3_ASR_MODEL_PATH": "",
            },
            clear=False,
        ):
            os.environ.pop("QWEN3_ASR_BACKEND", None)
            os.environ.pop("SHERPA_QWEN3_ASR_MODEL_PATH", None)
            os.environ.pop("SHERPA_QWEN3_ENCODER_FILE", None)
            os.environ.pop("SHERPA_QWEN3_DECODER_FILE", None)
            service = SherpaONNXModelService(
                model_path=root,
                worker=worker,  # type: ignore[arg-type]
                verifier=verifier,
            )
        return service, worker, verifier

    def assert_gate_failure(self, service, worker, expected: str) -> None:
        with self.assertRaises(WorkerStartupError) as raised:
            service.start(timeout=1)
        self.assertIn(expected, str(raised.exception))
        self.assertEqual(worker.start_calls, 0)
        health = service.health(deep=True)
        self.assertEqual(health["status"], "not_ready")
        self.assertFalse(health["required_models"])
        self.assertEqual(health["model_verification"]["status"], "failed")
        self.assertIsNone(health["speaker_embedding_model_sha256"])
        self.assertIsNone(health["asr_model_sha256"])
        self.assertIn(expected, health["error"])

    def test_missing_manifest_blocks_worker_start_and_health_ready(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root, _ = self.make_root(temporary)
            (root / "MODEL_MANIFEST.json").unlink()
            service, worker, _ = self.make_service(root)
            self.assert_gate_failure(service, worker, "manifest is missing")

    def test_corrupt_selected_speaker_blocks_worker_start(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root, _ = self.make_root(temporary)
            (root / DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE).write_bytes(b"tampered")
            service, worker, _ = self.make_service(root)
            self.assert_gate_failure(service, worker, "corrupt=")

    def test_missing_selected_speaker_blocks_worker_start(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root, _ = self.make_root(temporary)
            (root / DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE).unlink()
            service, worker, _ = self.make_service(root)
            self.assert_gate_failure(service, worker, "missing=")

    def test_incomplete_default_sherpa_qwen_snapshot_blocks_worker_start(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root, _ = self.make_root(temporary)
            relative_missing = (
                f"{DEFAULT_SHERPA_QWEN3_MODEL_DIR}/"
                "tokenizer/tokenizer_config.json"
            )
            (root / relative_missing).unlink()
            manifest = root / "MODEL_MANIFEST.json"
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            for item in payload["files"]:
                if item["path"] == relative_missing:
                    item["required"] = False
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            service, worker, _ = self.make_service(root)
            self.assert_gate_failure(
                service, worker, "Qwen3-ASR local snapshot is incomplete"
            )

    def test_matching_manifest_starts_once_and_caches_verified_hash_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root, hashes = self.make_root(temporary)
            service, worker, verifier = self.make_service(root)

            ready = service.start(timeout=1)
            asr_hash = hashes[
                f"{DEFAULT_SHERPA_QWEN3_MODEL_DIR}/decoder.onnx.data"
            ]
            speaker_hash = hashes[DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE]
            self.assertEqual(ready["asr_model_sha256"], asr_hash)
            self.assertEqual(ready["speaker_embedding_model_sha256"], speaker_hash)
            self.assertEqual(worker.start_calls, 1)
            self.assertEqual(verifier.ensure_calls, 1)

            for _ in range(3):
                health = service.health(deep=True)
                self.assertEqual(health["status"], "ready")
                self.assertTrue(health["required_models"])
                self.assertEqual(health["model_verification"]["status"], "verified")
                self.assertEqual(
                    health["asr_backend"], SHERPA_QWEN3_ASR_BACKEND
                )
                self.assertEqual(health["asr_model_file"], "model_0.6B")
                self.assertEqual(health["asr_model_sha256"], asr_hash)
                self.assertEqual(
                    health["speaker_embedding_model_sha256"], speaker_hash
                )
                self.assertEqual(
                    health["worker"]["capabilities"][
                        "speaker_embedding_model_sha256"
                    ],
                    speaker_hash,
                )
            self.assertEqual(verifier.ensure_calls, 1)

            recognition = service.generate(input="not-read-by-fake.wav")[0]
            embedding = service.extract_embedding("not-read-by-fake.wav")
            second_embedding = service.extract_embedding("not-read-by-fake.wav")
            for result in (recognition, embedding, second_embedding):
                self.assertEqual(
                    result["model_metadata"]["asr_model_sha256"], asr_hash
                )
                self.assertEqual(
                    result["model_metadata"]["speaker_embedding_model_sha256"],
                    speaker_hash,
                )
            self.assertEqual(verifier.ensure_calls, 1)

    def test_sherpa_qwen_candidate_verifies_its_onnx_files_not_hf_weights(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "models"
            shared_files = [
                root
                / "sherpa-onnx-pyannote-segmentation-3-0"
                / "model.onnx",
                root / "silero_vad.onnx",
                root / DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE,
            ]
            candidate = root / "sherpa-qwen-candidate"
            selected_files = [
                candidate / relative
                for relative in sherpa_qwen3_model_files()
            ]
            for path in [*shared_files, *selected_files]:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f"selected {path.name}".encode())
            hashes = {
                path.relative_to(root).as_posix(): hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                for path in [*shared_files, *selected_files]
            }
            (root / "MODEL_MANIFEST.json").write_text(
                json.dumps(
                    {
                        "files": [
                            {
                                "path": relative_path,
                                "sha256": digest,
                                "required": True,
                            }
                            for relative_path, digest in hashes.items()
                        ]
                    }
                ),
                encoding="utf-8",
            )

            worker = RecordingWorker()
            verifier = CountingVerifier(root, strict_hashes=True)
            with patch.dict(
                os.environ,
                {
                    "QWEN3_ASR_BACKEND": "sherpa-onnx",
                    "SHERPA_QWEN3_ASR_MODEL_PATH": str(candidate),
                    "SPEAKER_EMBEDDING_MODEL_FILE": (
                        DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE
                    ),
                },
                clear=False,
            ):
                service = SherpaONNXModelService(
                    model_path=root,
                    worker=worker,  # type: ignore[arg-type]
                    verifier=verifier,
                )
                ready = service.start(timeout=1)
                health = service.health()

        decoder_hash = hashes[
            "sherpa-qwen-candidate/decoder.onnx.data"
        ]
        self.assertEqual(ready["asr_model_sha256"], decoder_hash)
        self.assertEqual(health["asr_backend"], SHERPA_QWEN3_ASR_BACKEND)
        self.assertEqual(health["asr_model_file"], candidate.name)
        self.assertEqual(health["asr_model_sha256"], decoder_hash)

    def test_historical_transformers_files_are_rejected_by_sherpa_strict_manifest(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root, _ = self.make_root(temporary)
            historical = root / "Qwen3-ASR-0.6B-hf"
            for filename in (
                "config.json",
                "model.safetensors",
                "processor_config.json",
                "tokenizer.json",
            ):
                path = historical / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f"historical {filename}".encode())

            worker = RecordingWorker()
            verifier = CountingVerifier(root, strict_hashes=True)
            with patch.dict(
                os.environ,
                {
                    "QWEN3_ASR_BACKEND": "transformers",
                    "QWEN3_ASR_MODEL_PATH": str(historical),
                    "SPEAKER_EMBEDDING_MODEL_FILE": (
                        DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE
                    ),
                },
                clear=False,
            ):
                service = SherpaONNXModelService(
                    model_path=root,
                    worker=worker,  # type: ignore[arg-type]
                    verifier=verifier,
                )
                self.assert_gate_failure(
                    service,
                    worker,
                    "strict manifest does not verify",
                )

    def test_strict_manifest_rejects_remote_transformers_identifier(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root, _ = self.make_root(temporary)
            worker = RecordingWorker()
            verifier = CountingVerifier(root, strict_hashes=True)
            with patch.dict(
                os.environ,
                {
                    "QWEN3_ASR_BACKEND": "transformers",
                    "QWEN3_ASR_MODEL": "Qwen/Qwen3-ASR-0.6B-hf",
                    "QWEN3_ASR_MODEL_PATH": "",
                    "SPEAKER_EMBEDDING_MODEL_FILE": (
                        DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE
                    ),
                },
                clear=False,
            ):
                service = SherpaONNXModelService(
                    model_path=root,
                    worker=worker,  # type: ignore[arg-type]
                    verifier=verifier,
                )
                self.assert_gate_failure(
                    service,
                    worker,
                    "strict manifest cannot verify a remote ASR model",
                )

    def test_replacement_worker_reverifies_files_and_rejects_post_start_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root, _ = self.make_root(temporary)
            service, worker, verifier = self.make_service(root)
            service.start(timeout=1)
            self.assertEqual(verifier.ensure_calls, 1)
            worker.stop()
            (root / DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE).write_bytes(
                b"tampered between worker generations"
            )

            with self.assertRaises(WorkerStartupError):
                service.start(timeout=1)
            self.assertEqual(verifier.ensure_calls, 2)
            self.assertEqual(worker.start_calls, 1)
            self.assertEqual(service.health()["model_verification"]["status"], "failed")

    def test_concurrent_first_starts_share_one_verification_and_one_spawn(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root, _ = self.make_root(temporary)
            service, worker, verifier = self.make_service(root)
            worker.start_delay = 0.05

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                results = list(executor.map(lambda _: service.start(timeout=1), range(8)))

            self.assertTrue(all(result["fake"] for result in results))
            self.assertEqual(verifier.ensure_calls, 1)
            self.assertEqual(worker.start_calls, 1)
            self.assertEqual(service.health()["status"], "ready")


if __name__ == "__main__":
    unittest.main()
