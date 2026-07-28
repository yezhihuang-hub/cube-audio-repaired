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

    def test_repository_manifest_selects_exact_fp32_qwen_production_chain(
        self,
    ) -> None:
        manifest = (
            Path(__file__).resolve().parents[1]
            / "assets"
            / "models"
            / "extracted"
            / "MODEL_MANIFEST.json"
        )
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        entries = {item["path"]: item for item in payload["files"]}
        self.assertEqual(
            payload["qwen3_asr"],
            {
                "backend": "sherpa-onnx",
                "repo_id": "zengshuishui/Qwen3-ASR-onnx",
                "revision": "9c182309f7bb075f241424441add9e16c5086dfb",
                "model_subdir": "model_0.6B",
                "precision": "fp32",
                "format": "onnx-external-data",
            },
        )
        self.assertEqual(len(entries), 11)
        self.assertTrue(all(item["required"] is True for item in entries.values()))
        self.assertFalse(
            any(path.startswith("Qwen3-ASR-0.6B-hf/") for path in entries)
        )
        prefix = "sherpa-onnx-qwen3-asr-0.6B-fp32/model_0.6B"
        expected = {
            f"{prefix}/conv_frontend.onnx": (
                44148281,
                "d22dc4423e0940e49884e903d2ea2f7e5567c14fc1aed97e4e26d6b8f208ef9e",
            ),
            f"{prefix}/encoder.onnx": (
                5594598,
                "710609f285ce160f55acd346648010a2daa14fa7d6703fd1d30a12a994d0d637",
            ),
            f"{prefix}/encoder.onnx.data": (
                701367808,
                "3082f026bf9c18b3ce1ba5408a18014b659c6dd2ff020e5ac34d8abdb50489b2",
            ),
            f"{prefix}/decoder.onnx": (
                843211,
                "cec03c39c09177b4ab33fde06e5e12d9f225214b7a0cf82ac9823f2e954f5a68",
            ),
            f"{prefix}/decoder.onnx.data": (
                3006500864,
                "2d86c0640759029532d224922a4248e07dace21887dda8dff63ffd7b61d8eae0",
            ),
            f"{prefix}/tokenizer/merges.txt": (
                1671853,
                "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
            ),
            f"{prefix}/tokenizer/tokenizer_config.json": (
                12487,
                "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c",
            ),
            f"{prefix}/tokenizer/vocab.json": (
                2776833,
                "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
            ),
        }

        for path, (size, digest) in expected.items():
            with self.subTest(path=path):
                self.assertIn(path, entries)
                self.assertEqual(entries[path]["bytes"], size)
                self.assertEqual(entries[path]["sha256"], digest)
                self.assertIs(entries[path]["required"], True)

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
