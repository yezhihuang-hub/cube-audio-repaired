from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

from audio.service.model_downloader import (
    DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE,
    ModelDownloader,
)


class ModelManifestContractTests(unittest.TestCase):
    def make_root(self, temporary: str) -> tuple[Path, Path]:
        root = Path(temporary) / "models"
        segmentation = (
            root / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
        )
        segmentation.parent.mkdir(parents=True)
        segmentation.write_bytes(b"verified segmentation bytes")
        vad = root / "silero_vad.onnx"
        vad.write_bytes(b"verified vad bytes")
        speaker_model = root / DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE
        speaker_model.write_bytes(b"verified speaker model bytes")
        manifest = root / "MODEL_MANIFEST.json"
        manifest.write_text(
            json.dumps(
                {
                    "files": [
                        {
                            "path": segmentation.relative_to(root).as_posix(),
                            "sha256": hashlib.sha256(
                                segmentation.read_bytes()
                            ).hexdigest(),
                            "required": True,
                        },
                        {
                            "path": vad.relative_to(root).as_posix(),
                            "sha256": hashlib.sha256(vad.read_bytes()).hexdigest(),
                            "required": True,
                        },
                        {
                            "path": speaker_model.name,
                            "sha256": hashlib.sha256(
                                speaker_model.read_bytes()
                            ).hexdigest(),
                            "required": True,
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        return root, segmentation

    def test_strict_manifest_accepts_matching_model(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root, _ = self.make_root(temporary)
            verifier = ModelDownloader(root, strict_hashes=True)
            self.assertTrue(verifier.ensure_models_ready())
            self.assertEqual(
                verifier.verified_sha256[DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE],
                hashlib.sha256(b"verified speaker model bytes").hexdigest(),
            )
            self.assertIsNone(verifier.last_error)

    def test_strict_manifest_rejects_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root, segmentation = self.make_root(temporary)
            segmentation.write_bytes(b"tampered")
            self.assertFalse(ModelDownloader(root, strict_hashes=True).ensure_models_ready())

    def test_direct_qwen_replacement_does_not_require_paraformer_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root, _ = self.make_root(temporary)
            self.assertFalse(
                (root / "sherpa-onnx-paraformer-zh-2024-03-09").exists()
            )
            verifier = ModelDownloader(root, strict_hashes=True)
            self.assertTrue(verifier.ensure_models_ready())

    def test_strict_mode_rejects_missing_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "models"
            root.mkdir()
            self.assertFalse(ModelDownloader(root, strict_hashes=True).ensure_models_ready())

    def test_manifest_cannot_escape_model_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "models"
            root.mkdir()
            (root / "MODEL_MANIFEST.json").write_text(
                json.dumps(
                    {
                        "files": [
                            {"path": "../escape.onnx", "sha256": "0" * 64}
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertFalse(ModelDownloader(root, strict_hashes=True).ensure_models_ready())

    def test_selected_speaker_override_must_exist_in_strict_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root, _ = self.make_root(temporary)
            with patch.dict(
                os.environ,
                {"SPEAKER_EMBEDDING_MODEL_FILE": "unlisted-speaker.onnx"},
                clear=False,
            ):
                self.assertFalse(
                    ModelDownloader(root, strict_hashes=True).ensure_models_ready()
                )

    def test_selected_speaker_is_required_even_if_manifest_marks_it_optional(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root, _ = self.make_root(temporary)
            manifest = root / "MODEL_MANIFEST.json"
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            for item in payload["files"]:
                if item["path"] == DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE:
                    item["required"] = False
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            (root / DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE).unlink()

            verifier = ModelDownloader(root, strict_hashes=True)
            self.assertFalse(verifier.ensure_models_ready())
            self.assertIn(DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE, verifier.last_error or "")


if __name__ == "__main__":
    unittest.main()
