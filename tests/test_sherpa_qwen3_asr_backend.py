from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

from audio.service.asr.sherpa_onnx_worker import (
    SHERPA_QWEN3_ASR_BACKEND,
    TRANSFORMERS_QWEN3_ASR_BACKEND,
    _SherpaRuntime,
    build_model_config,
    selected_asr_required_paths,
    selected_model_metadata,
)
from audio.service.asr.sherpa_qwen3_asr_backend import (
    DEFAULT_SHERPA_QWEN3_DECODER_FILE,
    DEFAULT_SHERPA_QWEN3_ENCODER_FILE,
    DEFAULT_SHERPA_QWEN3_MODEL_DIR,
    SherpaQwen3ASRBackend,
    SherpaQwen3ASRInferenceError,
    SherpaQwen3ASRStartupError,
    normalize_sherpa_language,
    normalize_sherpa_hotwords,
    sherpa_qwen3_model_files,
)


class FakeStream:
    def __init__(self):
        self.options: dict[str, str] = {}
        self.waveform = None
        self.result = SimpleNamespace(text="")

    def set_option(self, name, value):
        self.options[name] = value

    def accept_waveform(self, sample_rate, waveform):
        if sample_rate != 16_000:
            raise AssertionError(sample_rate)
        self.waveform = waveform


class FakeRecognizer:
    def __init__(self):
        self.streams: list[FakeStream] = []
        self.decode_calls: list[list[FakeStream]] = []

    def create_stream(self):
        stream = FakeStream()
        self.streams.append(stream)
        return stream

    def decode_streams(self, streams):
        self.decode_calls.append(list(streams))
        for index, stream in enumerate(streams, start=1):
            stream.result.text = f" transcript-{len(self.decode_calls)}-{index} "


class SherpaQwen3ASRBackendTests(unittest.TestCase):
    def test_hotwords_use_sherpa_comma_format(self) -> None:
        self.assertEqual(
            normalize_sherpa_hotwords(
                " AIOS，摩尔线程；上海科技大学\naios | 语音  识别 "
            ),
            "AIOS,摩尔线程,上海科技大学,语音 识别",
        )
        self.assertIsNone(normalize_sherpa_hotwords(" ， ; \n "))
        with self.assertRaises(TypeError):
            normalize_sherpa_hotwords(["AIOS"])  # type: ignore[arg-type]

    def test_language_codes_become_sherpa_canonical_names(self) -> None:
        self.assertEqual(normalize_sherpa_language("zh-CN"), "Chinese")
        self.assertEqual(normalize_sherpa_language("en_US"), "English")
        self.assertEqual(normalize_sherpa_language("yue-HK"), "Cantonese")
        self.assertIsNone(normalize_sherpa_language("auto"))

    def test_batch_decode_preserves_language_hotwords_and_chunking(self) -> None:
        recognizer = FakeRecognizer()
        backend = SherpaQwen3ASRBackend(
            "unused-model",
            recognizer=recognizer,
            batch_size=2,
        )
        samples = [
            np.full(32, index, dtype=np.int16) for index in range(3)
        ]

        texts = backend.transcribe_batch(
            samples,
            language=["zh-CN", "en-US", "auto"],
            hotwords=["AIOS；摩尔线程", None, "Cube"],
        )

        self.assertEqual(
            texts,
            ["transcript-1-1", "transcript-1-2", "transcript-2-1"],
        )
        self.assertEqual(len(recognizer.decode_calls), 2)
        self.assertEqual(
            [stream.options for stream in recognizer.streams],
            [
                {"hotwords": "AIOS,摩尔线程", "language": "Chinese"},
                {"language": "English"},
                {"hotwords": "Cube"},
            ],
        )
        for stream in recognizer.streams:
            self.assertEqual(stream.waveform.dtype, np.float32)
            self.assertTrue(stream.waveform.flags.c_contiguous)

    def test_consecutive_requests_do_not_reuse_previous_hotwords(self) -> None:
        recognizer = FakeRecognizer()
        backend = SherpaQwen3ASRBackend(
            "unused-model",
            recognizer=recognizer,
        )
        waveform = np.zeros(32, dtype=np.float32)

        backend.transcribe(
            waveform,
            language="zh-CN",
            hotwords="AIOS,摩尔线程",
        )
        backend.transcribe(
            waveform,
            language="zh-CN",
            hotwords="",
        )

        self.assertEqual(
            recognizer.streams[0].options,
            {"hotwords": "AIOS,摩尔线程", "language": "Chinese"},
        )
        self.assertEqual(
            recognizer.streams[1].options,
            {"language": "Chinese"},
        )

    def test_load_uses_fp32_external_data_layout_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for relative in sherpa_qwen3_model_files():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"test")

            recognizer = FakeRecognizer()
            calls: list[dict] = []

            class OfflineRecognizer:
                @staticmethod
                def from_qwen3_asr(**kwargs):
                    calls.append(kwargs)
                    return recognizer

            backend = SherpaQwen3ASRBackend(
                root,
                provider="cpu",
                num_threads=6,
                max_total_len=640,
                max_new_tokens=300,
                sherpa_module=SimpleNamespace(
                    OfflineRecognizer=OfflineRecognizer
                ),
            )
            backend.load()
            backend.load()

        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["conv_frontend"].endswith("conv_frontend.onnx"))
        self.assertTrue(calls[0]["encoder"].endswith("encoder.onnx"))
        self.assertTrue(calls[0]["decoder"].endswith("decoder.onnx"))
        self.assertTrue(calls[0]["tokenizer"].endswith("tokenizer"))
        self.assertEqual(calls[0]["feature_dim"], 128)
        self.assertEqual(calls[0]["num_threads"], 6)
        self.assertEqual(calls[0]["max_total_len"], 640)
        self.assertEqual(calls[0]["max_new_tokens"], 300)
        self.assertEqual(backend.dtype, "fp32-onnx")
        self.assertIn(root / "encoder.onnx.data", backend.required_paths)
        self.assertIn(root / "decoder.onnx.data", backend.required_paths)

    def test_int8_filenames_remain_an_explicit_compatible_override(self) -> None:
        backend = SherpaQwen3ASRBackend(
            "unused-model",
            encoder_filename="encoder.int8.onnx",
            decoder_filename="decoder.int8.onnx",
            recognizer=FakeRecognizer(),
        )

        self.assertEqual(backend.dtype, "int8-onnx")
        names = {path.name for path in backend.required_paths}
        self.assertIn("encoder.int8.onnx", names)
        self.assertIn("decoder.int8.onnx", names)
        self.assertNotIn("encoder.int8.onnx.data", names)
        self.assertNotIn("decoder.int8.onnx.data", names)

    def test_missing_model_and_decode_failure_have_focused_errors(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            backend = SherpaQwen3ASRBackend(temporary)
            with self.assertRaisesRegex(
                SherpaQwen3ASRStartupError, "model is incomplete"
            ):
                backend.load()

        recognizer = FakeRecognizer()

        def fail(_streams):
            raise RuntimeError("synthetic decode failure")

        recognizer.decode_streams = fail
        backend = SherpaQwen3ASRBackend(
            "unused-model", recognizer=recognizer
        )
        with self.assertRaises(SherpaQwen3ASRInferenceError) as raised:
            backend.transcribe(np.zeros(16, dtype=np.float32))
        self.assertIn("batch 1", str(raised.exception))
        self.assertIn("synthetic decode failure", str(raised.exception))

    def test_sherpa_is_default_and_transformers_is_historical_ab_path(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("QWEN3_ASR_BACKEND", None)
                os.environ.pop("SHERPA_QWEN3_ASR_MODEL_PATH", None)
                default_config = build_model_config(temporary)
            self.assertEqual(
                default_config["asr_backend"],
                SHERPA_QWEN3_ASR_BACKEND,
            )
            default_model = (
                Path(temporary).resolve() / DEFAULT_SHERPA_QWEN3_MODEL_DIR
            )
            self.assertEqual(
                Path(default_config["sherpa_qwen_asr_model"]),
                default_model,
            )
            self.assertEqual(
                set(selected_asr_required_paths(default_config)),
                {
                    default_model / relative
                    for relative in sherpa_qwen3_model_files()
                },
            )

            historical = Path(temporary) / "transformers-historical-ab"
            with patch.dict(
                os.environ,
                {
                    "QWEN3_ASR_BACKEND": "transformers",
                    "QWEN3_ASR_MODEL_PATH": str(historical),
                },
                clear=False,
            ):
                historical_config = build_model_config(temporary)

        self.assertEqual(
            historical_config["asr_backend"], TRANSFORMERS_QWEN3_ASR_BACKEND
        )
        self.assertEqual(
            selected_model_metadata(historical_config)["asr_model"],
            str(historical.resolve()),
        )
        self.assertEqual(
            set(selected_asr_required_paths(historical_config)),
            {
                historical.resolve() / filename
                for filename in (
                    "config.json",
                    "model.safetensors",
                    "processor_config.json",
                    "tokenizer.json",
                )
            },
        )
        self.assertEqual(
            default_config["sherpa_qwen_encoder_file"],
            DEFAULT_SHERPA_QWEN3_ENCODER_FILE,
        )
        self.assertEqual(
            default_config["sherpa_qwen_decoder_file"],
            DEFAULT_SHERPA_QWEN3_DECODER_FILE,
        )

    def test_formal_sherpa_runtime_rejects_missing_speaker_capabilities_at_startup(
        self,
    ) -> None:
        class FakeASR:
            device = "cpu"
            dtype = "fp32-onnx"

            def __init__(self, **_kwargs):
                pass

            def load(self):
                pass

        config = {
            "asr_backend": SHERPA_QWEN3_ASR_BACKEND,
            "provider": "cpu",
            "num_threads": 1,
            "sherpa_qwen_asr_model": "unused",
            "sherpa_qwen_max_total_len": 512,
            "qwen_asr_max_new_tokens": 128,
            "qwen_asr_batch_size": 1,
            "sherpa_qwen_encoder_file": "encoder.onnx",
            "sherpa_qwen_decoder_file": "decoder.onnx",
        }
        fake_sherpa = SimpleNamespace(__version__="test")

        with (
            patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}),
            patch(
                "audio.service.asr.sherpa_onnx_worker.SherpaQwen3ASRBackend",
                FakeASR,
            ),
            patch.object(_SherpaRuntime, "_init_diarizer", return_value=None),
            patch.object(
                _SherpaRuntime, "_init_embedding_extractor", return_value=None
            ),
            patch.object(_SherpaRuntime, "_init_vad_config", return_value=None),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "required Sherpa production capabilities.*"
                "diarization, speaker_embedding",
            ):
                _SherpaRuntime(config)

    def test_historical_transformers_path_does_not_use_sherpa_capability_gate(
        self,
    ) -> None:
        runtime = object.__new__(_SherpaRuntime)
        runtime.config = {"asr_backend": TRANSFORMERS_QWEN3_ASR_BACKEND}
        runtime.diarizer = None
        runtime.embedding_extractor = None
        runtime.initialization_warnings = []

        runtime._require_production_capabilities()

    def test_build_config_allows_explicit_int8_filenames(self) -> None:
        with patch.dict(
            os.environ,
            {
                "QWEN3_ASR_BACKEND": "sherpa-onnx",
                "SHERPA_QWEN3_ENCODER_FILE": "encoder.int8.onnx",
                "SHERPA_QWEN3_DECODER_FILE": "decoder.int8.onnx",
            },
            clear=False,
        ):
            config = build_model_config("unused")

        self.assertEqual(
            config["sherpa_qwen_encoder_file"], "encoder.int8.onnx"
        )
        self.assertEqual(
            config["sherpa_qwen_decoder_file"], "decoder.int8.onnx"
        )

    def test_model_filename_overrides_cannot_escape_the_model_directory(
        self,
    ) -> None:
        for name in (
            "../encoder.onnx",
            "nested/encoder.onnx",
            "encoder.bin",
            "",
        ):
            with self.subTest(name=name), patch.dict(
                os.environ,
                {"SHERPA_QWEN3_ENCODER_FILE": name},
                clear=False,
            ):
                with self.assertRaisesRegex(
                    ValueError, "ONNX filename"
                ):
                    build_model_config("unused")

    def test_invalid_backend_is_rejected_before_worker_start(self) -> None:
        with patch.dict(
            os.environ, {"QWEN3_ASR_BACKEND": "not-a-backend"}, clear=False
        ):
            with self.assertRaisesRegex(
                ValueError, "transformers, sherpa-onnx"
            ):
                build_model_config("unused")


if __name__ == "__main__":
    unittest.main()
