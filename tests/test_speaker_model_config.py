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
    SHERPA_QWEN3_ASR_BACKEND,
    TRANSFORMERS_QWEN3_ASR_BACKEND,
    build_model_config,
    selected_model_metadata,
)
from audio.service.asr.qwen3_asr_backend import DEFAULT_QWEN3_ASR_MODEL
from audio.service.asr.sherpa_qwen3_asr_backend import (
    DEFAULT_SHERPA_QWEN3_MODEL_DIR,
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
            os.environ.pop("QWEN3_ASR_BACKEND", None)
            os.environ.pop("QWEN3_ASR_MODEL", None)
            os.environ.pop("QWEN3_ASR_MODEL_PATH", None)
            os.environ.pop("SHERPA_QWEN3_ASR_MODEL_PATH", None)
            metadata = selected_model_metadata(build_model_config(temporary))

        self.assertEqual(
            metadata["speaker_embedding_model_file"],
            DEFAULT_SPEAKER_EMBEDDING_MODEL_FILE,
        )
        expected_model = str(
            Path(temporary).resolve() / DEFAULT_SHERPA_QWEN3_MODEL_DIR
        )
        self.assertEqual(metadata["asr_backend"], SHERPA_QWEN3_ASR_BACKEND)
        self.assertEqual(metadata["asr_model"], expected_model)
        self.assertEqual(metadata["asr_model_file"], "model_0.6B")

    def test_transformers_backend_remains_an_explicit_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.dict(
            os.environ,
            {
                "QWEN3_ASR_BACKEND": "transformers",
                "QWEN3_ASR_MODEL": DEFAULT_QWEN3_ASR_MODEL,
                "QWEN3_ASR_MODEL_PATH": "",
            },
            clear=False,
        ):
            metadata = selected_model_metadata(build_model_config(temporary))

        self.assertEqual(
            metadata["asr_backend"], TRANSFORMERS_QWEN3_ASR_BACKEND
        )
        self.assertEqual(metadata["asr_model"], DEFAULT_QWEN3_ASR_MODEL)
        self.assertEqual(metadata["asr_model_file"], "Qwen3-ASR-0.6B-hf")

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

    def test_qwen_repo_and_local_snapshot_overrides_replace_legacy_asr_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            local_model = Path(temporary) / "local-qwen"
            local_model.mkdir()
            with patch.dict(
                os.environ,
                {
                    "QWEN3_ASR_BACKEND": "transformers",
                    "ASR_MODEL_FILE": "../legacy-paraformer.onnx",
                    "QWEN3_ASR_MODEL": "Qwen/custom-asr",
                    "QWEN3_ASR_MODEL_PATH": "",
                },
                clear=False,
            ):
                repo_config = build_model_config(temporary)
            self.assertEqual(repo_config["qwen_asr_model"], "Qwen/custom-asr")
            self.assertNotIn("asr_model", repo_config)
            self.assertNotIn("tokens", repo_config)

            with patch.dict(
                os.environ,
                {
                    "QWEN3_ASR_BACKEND": "transformers",
                    "QWEN3_ASR_MODEL": "Qwen/custom-asr",
                    "QWEN3_ASR_MODEL_PATH": str(local_model),
                },
                clear=False,
            ):
                local_config = build_model_config(temporary)
            self.assertEqual(
                Path(local_config["qwen_asr_model"]),
                local_model.resolve(),
            )

    def test_bundled_qwen_snapshot_is_selected_before_remote_default(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            bundled = Path(temporary) / "Qwen3-ASR-0.6B-hf"
            bundled.mkdir()
            (bundled / "config.json").write_text("{}", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=False):
                os.environ["QWEN3_ASR_BACKEND"] = "transformers"
                os.environ.pop("QWEN3_ASR_MODEL", None)
                os.environ.pop("QWEN3_ASR_MODEL_PATH", None)
                config = build_model_config(temporary)
            self.assertEqual(Path(config["qwen_asr_model"]), bundled.resolve())

    def test_diarization_product_tuning_is_read_from_environment(self) -> None:
        values = {
            "DIARIZATION_CLUSTER_THRESHOLD": "0.65",
            "DIARIZATION_MIN_DURATION_ON": "0.30",
            "DIARIZATION_MIN_DURATION_OFF": "0.50",
            "DIARIZATION_BOUNDARY_MERGE_GAP_MS": "800",
            "DIARIZATION_SHORT_TURN_SMOOTHING_MS": "0",
            "DIARIZATION_SPECTRAL_MAX_SPEAKERS": "20",
            "DIARIZATION_SPECTRAL_MAX_SIZE": "400",
            "DIARIZATION_SPECTRAL_MIN_NEIGHBORS": "6",
            "DIARIZATION_SPECTRAL_MIN_CLUSTER_WINDOWS": "4",
            "DIARIZATION_SPECTRAL_MERGE_COSINE": "0.8",
            "DIARIZATION_SPECTRAL_BLAS_THREADS": "1",
            "DIARIZATION_WINDOW_SECONDS": "1.5",
            "DIARIZATION_WINDOW_STEP_SECONDS": "0.75",
            "DIARIZATION_PARAGRAPH_MERGE_GAP_MS": "1500",
            "DIARIZATION_PARAGRAPH_MAX_DURATION_MS": "45000",
        }
        with patch.dict(os.environ, values, clear=False):
            config = build_model_config("unused")

        self.assertEqual(config["diarization_threshold"], 0.65)
        self.assertEqual(config["diarization_min_duration_on"], 0.30)
        self.assertEqual(config["diarization_min_duration_off"], 0.50)
        self.assertEqual(config["diarization_boundary_merge_gap_ms"], 800)
        self.assertEqual(config["diarization_short_turn_smoothing_ms"], 0)
        self.assertEqual(
            config["diarization_spectral_max_speakers"],
            20,
        )
        self.assertEqual(
            config["diarization_spectral_max_size"],
            400,
        )
        self.assertEqual(config["diarization_spectral_min_neighbors"], 6)
        self.assertEqual(
            config["diarization_spectral_min_cluster_windows"],
            4,
        )
        self.assertEqual(config["diarization_spectral_merge_cosine"], 0.8)
        self.assertEqual(config["diarization_spectral_blas_threads"], 1)
        self.assertEqual(config["diarization_window_seconds"], 1.5)
        self.assertEqual(config["diarization_window_step_seconds"], 0.75)
        self.assertEqual(config["diarization_paragraph_merge_gap_ms"], 1500)
        self.assertEqual(config["diarization_paragraph_max_duration_ms"], 45000)

    def test_diarization_product_defaults_are_safe_without_dotenv(self) -> None:
        names = (
            "DIARIZATION_CLUSTER_THRESHOLD",
            "DIARIZATION_SHORT_TURN_SMOOTHING_MS",
            "DIARIZATION_SPECTRAL_MAX_SPEAKERS",
            "DIARIZATION_SPECTRAL_MAX_SIZE",
            "DIARIZATION_SPECTRAL_MIN_NEIGHBORS",
            "DIARIZATION_SPECTRAL_MIN_CLUSTER_WINDOWS",
            "DIARIZATION_SPECTRAL_MERGE_COSINE",
            "DIARIZATION_SPECTRAL_BLAS_THREADS",
            "DIARIZATION_WINDOW_SECONDS",
            "DIARIZATION_WINDOW_STEP_SECONDS",
            "DIARIZATION_PARAGRAPH_MERGE_GAP_MS",
        )
        with patch.dict(os.environ, {}, clear=False):
            for name in names:
                os.environ.pop(name, None)
            config = build_model_config("unused")

        self.assertEqual(config["diarization_threshold"], 0.65)
        self.assertEqual(config["diarization_short_turn_smoothing_ms"], 0)
        self.assertEqual(config["diarization_spectral_max_speakers"], 20)
        self.assertEqual(config["diarization_spectral_max_size"], 400)
        self.assertEqual(config["diarization_spectral_min_neighbors"], 6)
        self.assertEqual(
            config["diarization_spectral_min_cluster_windows"],
            4,
        )
        self.assertEqual(config["diarization_spectral_merge_cosine"], 0.8)
        self.assertEqual(config["diarization_spectral_blas_threads"], 1)
        self.assertEqual(config["diarization_window_seconds"], 1.5)
        self.assertEqual(config["diarization_window_step_seconds"], 0.75)
        self.assertEqual(config["diarization_paragraph_merge_gap_ms"], 3000)


if __name__ == "__main__":
    unittest.main()
