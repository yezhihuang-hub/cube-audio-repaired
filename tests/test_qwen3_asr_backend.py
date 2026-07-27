from __future__ import annotations

from contextlib import nullcontext
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

from audio.service.asr.qwen3_asr_backend import (
    DEFAULT_QWEN3_ASR_MODEL,
    Qwen3ASRBackend,
    Qwen3ASRInferenceError,
    Qwen3ASRStartupError,
    normalize_hotwords,
)


class FakeInputs(dict):
    def __init__(self, input_ids: np.ndarray):
        super().__init__(input_ids=input_ids)
        self.to_calls: list[tuple[object, ...]] = []

    def to(self, *args):
        self.to_calls.append(args)
        return self


class FakeProcessor:
    def __init__(self):
        self.requests: list[dict] = []
        self.inputs: list[FakeInputs] = []

    def apply_chat_template(self, conversations, **kwargs):
        self.requests.append(
            {"conversations": conversations, **kwargs}
        )
        count = len(conversations)
        inputs = FakeInputs(np.zeros((count, 3), dtype=np.int64))
        self.inputs.append(inputs)
        return inputs

    def decode(self, generated_ids, *, return_format):
        if return_format != "transcription_only":
            raise AssertionError("backend must request plain transcription text")
        return [f"  transcript-{int(row[0])}  " for row in generated_ids]


class FakeModel:
    def __init__(self):
        self.device = "fake-device"
        self.dtype = "fake-dtype"
        self.generate_calls: list[dict] = []
        self.eval_calls = 0
        self.to_calls: list[str] = []
        self.next_token = 1

    def eval(self):
        self.eval_calls += 1
        return self

    def to(self, device):
        self.to_calls.append(device)
        self.device = device
        return self

    def generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        input_ids = kwargs["input_ids"]
        count = input_ids.shape[0]
        tokens = np.arange(
            self.next_token, self.next_token + count, dtype=np.int64
        ).reshape(count, 1)
        self.next_token += count
        return np.concatenate([input_ids, tokens], axis=1)


class FakeTorch:
    float32 = "torch.float32"
    float16 = "torch.float16"
    bfloat16 = "torch.bfloat16"

    class cuda:
        available = True

        @classmethod
        def is_available(cls):
            return cls.available

    @staticmethod
    def inference_mode():
        return nullcontext()


class Qwen3ASRBackendTests(unittest.TestCase):
    def make_backend(self, **kwargs):
        processor = FakeProcessor()
        model = FakeModel()
        backend = Qwen3ASRBackend(
            processor=processor,
            model=model,
            torch_module=FakeTorch,
            **kwargs,
        )
        return backend, processor, model

    def test_hotwords_become_official_vocabulary_prompt(self):
        self.assertEqual(
            normalize_hotwords(
                " AIOS，摩尔线程; 上海科技大学\naios | 语音  识别 "
            ),
            "Vocabulary: AIOS, 摩尔线程, 上海科技大学, 语音 识别.",
        )
        self.assertIsNone(normalize_hotwords("  ， ; \n"))
        with self.assertRaises(TypeError):
            normalize_hotwords(["AIOS"])  # type: ignore[arg-type]

    def test_default_model_and_environment_configuration(self):
        clean = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("QWEN3_ASR_")
        }
        with patch.dict(os.environ, clean, clear=True):
            backend, _, _ = self.make_backend()
            self.assertEqual(backend.model_name_or_path, DEFAULT_QWEN3_ASR_MODEL)
            self.assertEqual(backend.device, "auto")
            self.assertEqual(backend.dtype, "auto")
            self.assertEqual(backend.batch_size, 4)

        with patch.dict(
            os.environ,
            {
                "QWEN3_ASR_MODEL": "D:/models/qwen3-asr",
                "QWEN3_ASR_DEVICE": "cpu",
                "QWEN3_ASR_DTYPE": "fp32",
                "QWEN3_ASR_BATCH_SIZE": "7",
                "QWEN3_ASR_MAX_NEW_TOKENS": "333",
            },
            clear=False,
        ):
            backend, _, _ = self.make_backend()
            self.assertEqual(
                backend.model_name_or_path, "D:/models/qwen3-asr"
            )
            self.assertEqual(backend.device, "cpu")
            self.assertEqual(backend.dtype, "float32")
            self.assertEqual(backend.batch_size, 7)
            self.assertEqual(backend.max_new_tokens, 333)

    def test_transcribe_batches_once_per_configured_chunk(self):
        backend, processor, model = self.make_backend(
            batch_size=2, max_new_tokens=99
        )
        waveforms = [
            np.full(160, index / 10, dtype=np.float64) for index in range(5)
        ]

        texts = backend.transcribe_batch(
            waveforms,
            language="zh-CN",
            hotwords="AIOS,摩尔线程",
        )

        self.assertEqual(
            texts,
            [
                "transcript-1",
                "transcript-2",
                "transcript-3",
                "transcript-4",
                "transcript-5",
            ],
        )
        self.assertEqual(len(model.generate_calls), 3)
        self.assertEqual(
            [
                len(request["conversations"])
                for request in processor.requests
            ],
            [2, 2, 1],
        )
        for request in processor.requests:
            self.assertTrue(request["continue_final_message"])
            for conversation in request["conversations"]:
                self.assertEqual(
                    conversation[0]["content"][0]["text"],
                    "Vocabulary: AIOS, 摩尔线程.",
                )
                self.assertEqual(
                    conversation[-1]["content"][0]["text"],
                    "language Chinese<asr_text>",
                )
                waveform = conversation[-2]["content"][0]["audio"]
                self.assertEqual(waveform.dtype, np.float32)
                self.assertTrue(waveform.flags.c_contiguous)
        for call in model.generate_calls:
            self.assertEqual(call["max_new_tokens"], 99)
            self.assertIs(call["do_sample"], False)
        for inputs in processor.inputs:
            self.assertEqual(
                inputs.to_calls, [("fake-device", "fake-dtype")]
            )

    def test_single_transcribe_delegates_to_batch_and_scales_pcm16(self):
        backend, processor, model = self.make_backend(batch_size=8)
        samples = np.array([-32768, 0, 32767], dtype=np.int16)

        text = backend.transcribe(samples, "auto", None)

        self.assertEqual(text, "transcript-1")
        self.assertEqual(len(model.generate_calls), 1)
        request = processor.requests[0]
        self.assertTrue(request["add_generation_prompt"])
        conversation = request["conversations"][0]
        self.assertEqual(len(conversation), 1)
        np.testing.assert_allclose(
            conversation[0]["content"][0]["audio"],
            np.array([-1.0, 0.0, 32767 / 32768], dtype=np.float32),
        )

    def test_per_item_language_and_hotwords_are_supported(self):
        backend, processor, _ = self.make_backend(batch_size=4)
        waveform = np.zeros(8, dtype=np.float32)

        backend.transcribe_batch(
            [waveform, waveform],
            language=["en-US", "zh_CN"],
            hotwords=["Quilter; gospel", None],
        )

        conversations = processor.requests[0]["conversations"]
        self.assertEqual(
            conversations[0][0]["content"][0]["text"],
            "Vocabulary: Quilter, gospel.",
        )
        self.assertEqual(
            conversations[0][-1]["content"][0]["text"],
            "language English<asr_text>",
        )
        self.assertEqual(
            conversations[1][-1]["content"][0]["text"],
            "language Chinese<asr_text>",
        )

    def test_empty_batch_does_not_load(self):
        backend = Qwen3ASRBackend()
        with patch.object(
            backend,
            "load",
            side_effect=AssertionError("empty batch must not load the model"),
        ):
            self.assertEqual(backend.transcribe_batch([]), [])
        self.assertFalse(backend.is_loaded)

    def test_invalid_samples_and_mismatched_metadata_fail_before_inference(self):
        backend, _, model = self.make_backend()
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            backend.transcribe(np.zeros((2, 2), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "NaN"):
            backend.transcribe(np.array([np.nan], dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "batch size mismatch"):
            backend.transcribe_batch(
                [np.zeros(1, dtype=np.float32)] * 2,
                language=["zh"],
            )
        self.assertEqual(model.generate_calls, [])

    def test_inference_errors_are_wrapped_with_batch_context(self):
        backend, processor, _ = self.make_backend()

        def fail(*args, **kwargs):
            raise RuntimeError("synthetic processor failure")

        processor.apply_chat_template = fail
        with self.assertRaises(Qwen3ASRInferenceError) as raised:
            backend.transcribe(np.zeros(10, dtype=np.float32))
        self.assertIn("batch 1", str(raised.exception))
        self.assertIn("synthetic processor failure", str(raised.exception))

    def test_lazy_load_uses_native_transformers_api_without_download_in_test(self):
        processor = FakeProcessor()
        model = FakeModel()

        class AutoProcessor:
            calls = []

            @classmethod
            def from_pretrained(cls, path):
                cls.calls.append(path)
                return processor

        class AutoModel:
            calls = []

            @classmethod
            def from_pretrained(cls, path, **kwargs):
                cls.calls.append((path, kwargs))
                return model

        fake_transformers = SimpleNamespace(
            AutoProcessor=AutoProcessor,
            AutoModelForMultimodalLM=AutoModel,
        )

        def fake_import(name):
            if name == "torch":
                return FakeTorch
            if name == "transformers":
                return fake_transformers
            raise AssertionError(name)

        backend = Qwen3ASRBackend(model_name_or_path="local-model")
        with patch(
            "audio.service.asr.qwen3_asr_backend.importlib.import_module",
            side_effect=fake_import,
        ):
            backend.load()
            backend.load()

        self.assertTrue(backend.is_loaded)
        self.assertEqual(AutoProcessor.calls, ["local-model"])
        self.assertEqual(
            AutoModel.calls,
            [("local-model", {"dtype": "torch.float16"})],
        )
        self.assertEqual(model.to_calls, ["cuda"])
        self.assertEqual(model.eval_calls, 1)

    def test_auto_device_uses_cpu_and_float32_when_cuda_is_unavailable(self):
        processor = FakeProcessor()
        model = FakeModel()
        fake_transformers = SimpleNamespace(
            AutoProcessor=SimpleNamespace(
                from_pretrained=lambda path: processor
            ),
            AutoModelForMultimodalLM=SimpleNamespace(
                from_pretrained=lambda path, **kwargs: (
                    setattr(model, "load_kwargs", kwargs) or model
                )
            ),
        )

        def fake_import(name):
            return FakeTorch if name == "torch" else fake_transformers

        previous = FakeTorch.cuda.available
        FakeTorch.cuda.available = False
        try:
            backend = Qwen3ASRBackend(device="auto", dtype="auto")
            with patch(
                "audio.service.asr.qwen3_asr_backend.importlib.import_module",
                side_effect=fake_import,
            ):
                backend.load()
        finally:
            FakeTorch.cuda.available = previous

        self.assertEqual(model.load_kwargs, {"dtype": "torch.float32"})
        self.assertEqual(model.to_calls, ["cpu"])

    def test_explicit_cpu_load_moves_model_and_maps_dtype(self):
        processor = FakeProcessor()
        model = FakeModel()

        fake_transformers = SimpleNamespace(
            AutoProcessor=SimpleNamespace(
                from_pretrained=lambda path: processor
            ),
            AutoModelForMultimodalLM=SimpleNamespace(
                from_pretrained=lambda path, **kwargs: (
                    setattr(model, "load_kwargs", kwargs) or model
                )
            ),
        )

        def fake_import(name):
            return FakeTorch if name == "torch" else fake_transformers

        backend = Qwen3ASRBackend(device="cpu", dtype="float32")
        with patch(
            "audio.service.asr.qwen3_asr_backend.importlib.import_module",
            side_effect=fake_import,
        ):
            backend.load()

        self.assertEqual(model.load_kwargs, {"dtype": "torch.float32"})
        self.assertEqual(model.to_calls, ["cpu"])

    def test_missing_runtime_and_unavailable_cuda_have_clear_startup_errors(self):
        backend = Qwen3ASRBackend()
        with patch(
            "audio.service.asr.qwen3_asr_backend.importlib.import_module",
            side_effect=ModuleNotFoundError("torch"),
        ):
            with self.assertRaisesRegex(
                Qwen3ASRStartupError, "Transformers >= 5.13.0"
            ):
                backend.load()

        previous = FakeTorch.cuda.available
        FakeTorch.cuda.available = False
        try:
            fake_transformers = SimpleNamespace(
                AutoProcessor=object(),
                AutoModelForMultimodalLM=object(),
            )

            def fake_import(name):
                return FakeTorch if name == "torch" else fake_transformers

            backend = Qwen3ASRBackend(device="cuda")
            with patch(
                "audio.service.asr.qwen3_asr_backend.importlib.import_module",
                side_effect=fake_import,
            ):
                with self.assertRaisesRegex(
                    Qwen3ASRStartupError, "CUDA is unavailable"
                ):
                    backend.load()
        finally:
            FakeTorch.cuda.available = previous


if __name__ == "__main__":
    unittest.main()
