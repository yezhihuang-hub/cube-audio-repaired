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
from audio.service.asr.sherpa_onnx_worker import WorkerStartupError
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
        qwen = root / "Qwen3-ASR-0.6B-hf"
        qwen.mkdir()
        qwen_files: list[Path] = []
        for filename in (
            "config.json",
            "model.safetensors",
            "processor_config.json",
            "tokenizer.json",
        ):
            path = qwen / filename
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

    def test_incomplete_local_qwen_snapshot_blocks_worker_start(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root, _ = self.make_root(temporary)
            (root / "Qwen3-ASR-0.6B-hf" / "tokenizer.json").unlink()
            manifest = root / "MODEL_MANIFEST.json"
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            for item in payload["files"]:
                if item["path"] == "Qwen3-ASR-0.6B-hf/tokenizer.json":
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
            asr_hash = hashes["Qwen3-ASR-0.6B-hf/model.safetensors"]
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
                self.assertEqual(health["asr_backend"], "qwen3-asr-transformers")
                self.assertEqual(health["asr_model_file"], "Qwen3-ASR-0.6B-hf")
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
