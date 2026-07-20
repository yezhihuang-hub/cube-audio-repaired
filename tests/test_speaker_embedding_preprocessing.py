from __future__ import annotations

import unittest

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

import numpy as np

from audio.service.asr.sherpa_onnx_worker import _SherpaRuntime


class _FakeStream:
    def __init__(self) -> None:
        self.sample_rate: int | None = None
        self.samples: np.ndarray | None = None

    def accept_waveform(self, sample_rate: int, samples: np.ndarray) -> None:
        self.sample_rate = sample_rate
        self.samples = np.asarray(samples).copy()


class _FakeExtractor:
    def __init__(self) -> None:
        self.last_stream: _FakeStream | None = None

    def create_stream(self) -> _FakeStream:
        self.last_stream = _FakeStream()
        return self.last_stream

    @staticmethod
    def is_ready(stream: _FakeStream) -> bool:
        return stream.samples is not None and len(stream.samples) >= 8_000

    @staticmethod
    def compute(stream: _FakeStream) -> list[float]:
        return [3.0, 4.0]


def make_runtime(audio: np.ndarray) -> tuple[_SherpaRuntime, _FakeExtractor]:
    runtime = object.__new__(_SherpaRuntime)
    extractor = _FakeExtractor()
    runtime.embedding_extractor = extractor
    runtime._load_wav = lambda _: (np.asarray(audio, dtype=np.float32), 16_000)  # type: ignore[method-assign]
    runtime.capabilities = lambda: {"speaker_embedding": True}  # type: ignore[method-assign]
    runtime._speech_segments = lambda _: (_ for _ in ()).throw(  # type: ignore[method-assign]
        AssertionError("ASR VAD must not gate speaker embedding")
    )
    return runtime, extractor


class SpeakerEmbeddingPreprocessingTests(unittest.TestCase):
    def test_valid_low_energy_utterance_bypasses_asr_vad(self) -> None:
        time = np.arange(16_000, dtype=np.float32) / 16_000
        # Mirrors the RMS scale of the quietest accepted 3D-Speaker test
        # utterance that exposed the original ASR-silence gate.
        audio = np.asarray(0.0008 * np.sin(2 * np.pi * 220 * time), dtype=np.float32)
        runtime, extractor = make_runtime(audio)

        result = runtime.extract_embedding({"wav_path": "unused.wav"})

        self.assertEqual(result["dimension"], 2)
        self.assertAlmostEqual(result["embedding"][0], 0.6, places=6)
        self.assertAlmostEqual(result["embedding"][1], 0.8, places=6)
        self.assertEqual(
            result["preprocessing"], "full_utterance_after_near_zero_guard"
        )
        self.assertIsNotNone(extractor.last_stream)
        self.assertEqual(extractor.last_stream.sample_rate, 16_000)
        np.testing.assert_array_equal(extractor.last_stream.samples, audio)

    def test_digital_silence_is_still_rejected(self) -> None:
        runtime, _ = make_runtime(np.zeros(16_000, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "NO_SPEECH"):
            runtime.extract_embedding({"wav_path": "unused.wav"})

    def test_non_silent_audio_shorter_than_half_second_is_rejected(self) -> None:
        runtime, _ = make_runtime(np.full(7_999, 0.02, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "at least 0.5 seconds"):
            runtime.extract_embedding({"wav_path": "unused.wav"})


if __name__ == "__main__":
    unittest.main()
