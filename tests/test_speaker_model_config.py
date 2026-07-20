from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

from audio.service.asr.sherpa_onnx_worker import (
    DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE,
    build_model_config,
    selected_model_metadata,
)
from audio.service.model_downloader import configured_model_files


class SpeakerEmbeddingModelConfigTests(unittest.TestCase):
    def test_default_is_3dspeaker_eres2net_large(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.dict(
            os.environ, {}, clear=False
        ):
            os.environ.pop("SPEAKER_EMBEDDING_MODEL_FILE", None)
            config = build_model_config(temporary)

        self.assertEqual(
            config["speaker_embedding_model_file"],
            "3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx",
        )
        self.assertEqual(
            Path(config["embedding_model"]),
            Path(temporary).resolve() / DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE,
        )

    def test_explicit_filename_override_is_used_end_to_end(self) -> None:
        selected = "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
        with tempfile.TemporaryDirectory() as temporary, patch.dict(
            os.environ, {"SPEAKER_EMBEDDING_MODEL_FILE": selected}, clear=False
        ):
            config = build_model_config(temporary)
            provisioned = configured_model_files()

        self.assertEqual(config["speaker_embedding_model_file"], selected)
        self.assertEqual(Path(config["embedding_model"]).name, selected)
        self.assertIn(selected, {item.relative_path for item in provisioned})

    def test_selected_filename_is_reported_in_model_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.dict(
            os.environ, {}, clear=False
        ):
            os.environ.pop("SPEAKER_EMBEDDING_MODEL_FILE", None)
            metadata = selected_model_metadata(build_model_config(temporary))

        self.assertEqual(
            metadata["speaker_embedding_model_file"],
            DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE,
        )
        self.assertIn("asr_model_file", metadata)

    def test_verified_hashes_are_reported_without_reading_model_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config = build_model_config(temporary)
            config["asr_model_sha256"] = "a" * 64
            config["speaker_embedding_model_sha256"] = "b" * 64

            metadata = selected_model_metadata(config)

        self.assertEqual(metadata["asr_model_sha256"], "a" * 64)
        self.assertEqual(metadata["speaker_embedding_model_sha256"], "b" * 64)

    def test_paths_and_empty_values_are_rejected(self) -> None:
        for value in (
            "",
            ".",
            "..",
            "../outside.onnx",
            "..\\outside.onnx",
            "nested/model.onnx",
            "nested\\model.onnx",
        ):
            with self.subTest(value=value), patch.dict(
                os.environ, {"SPEAKER_EMBEDDING_MODEL_FILE": value}, clear=False
            ):
                with self.assertRaises(ValueError):
                    build_model_config("unused")

    def test_asr_model_file_rejects_empty_and_path_values(self) -> None:
        for value in (
            "",
            ".",
            "..",
            "../outside.onnx",
            "..\\outside.onnx",
            "nested/model.onnx",
            "nested\\model.onnx",
            str(Path(tempfile.gettempdir()).resolve() / "outside.onnx"),
        ):
            with self.subTest(value=value), patch.dict(
                os.environ, {"ASR_MODEL_FILE": value}, clear=False
            ):
                with self.assertRaises(ValueError):
                    build_model_config("unused")


if __name__ == "__main__":
    unittest.main()
