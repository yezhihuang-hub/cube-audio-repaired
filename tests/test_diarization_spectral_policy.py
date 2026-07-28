from __future__ import annotations

import unittest

import numpy as np

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

from audio.service.asr.sherpa_onnx_worker import _SherpaRuntime


class _FakeASR:
    def transcribe_batch(self, audio, *, language, hotwords):
        del language, hotwords
        return [f"segment-{index}" for index, _ in enumerate(audio)]


def _boundaries(count: int) -> list[dict[str, object]]:
    return [
        {
            "start": index * 1_000,
            "end": index * 1_000 + 800,
            "spk": str(index),
        }
        for index in range(count)
    ]


def _runtime(
    *,
    fixed_calls: list[int],
    spectral_calls: list[list[tuple[float, float]]],
) -> _SherpaRuntime:
    runtime = object.__new__(_SherpaRuntime)
    runtime.config = {
        "diarization_short_turn_smoothing_ms": 0,
        "diarization_boundary_merge_gap_ms": 100,
        "diarization_paragraph_merge_gap_ms": 100,
        "diarization_paragraph_max_duration_ms": 45_000,
        "max_segment_seconds": 28,
    }
    runtime.initialization_warnings = []
    runtime.diarizer = object()
    runtime.embedding_extractor = object()
    runtime.asr = _FakeASR()
    waveform = np.full(10 * 16_000, 0.1, dtype=np.float32)
    runtime._load_wav = lambda _: (waveform, 16_000)
    runtime._speech_segments = lambda _: ([(0.0, 10.0)], [])
    runtime.capabilities = lambda: {}

    def fixed(_, *, num_speakers=0):
        fixed_calls.append(num_speakers)
        return _boundaries(num_speakers)

    def spectral(_, ranges):
        spectral_calls.append(ranges)
        return _boundaries(8), {"window_count": 12, "speaker_count": 8}

    runtime._diarization_segments = fixed
    runtime._spectral_diarization_segments = spectral
    return runtime


class DiarizationSpectralPolicyTests(unittest.TestCase):
    def test_unknown_count_uses_spectral_path_without_six_speaker_cap(
        self,
    ) -> None:
        fixed_calls: list[int] = []
        spectral_calls: list[list[tuple[float, float]]] = []
        result = _runtime(
            fixed_calls=fixed_calls,
            spectral_calls=spectral_calls,
        ).recognize(
            {
                "wav_path": "unused.wav",
                "key": "auto",
                "diarize": True,
            }
        )

        self.assertEqual(fixed_calls, [])
        self.assertEqual(spectral_calls, [[(0.0, 10.0)]])
        self.assertEqual(
            {item["spk"] for item in result["sentence_info"]},
            {str(index) for index in range(8)},
        )

    def test_explicit_speaker_count_keeps_sherpa_compatibility_path(
        self,
    ) -> None:
        fixed_calls: list[int] = []
        spectral_calls: list[list[tuple[float, float]]] = []
        result = _runtime(
            fixed_calls=fixed_calls,
            spectral_calls=spectral_calls,
        ).recognize(
            {
                "wav_path": "unused.wav",
                "key": "known",
                "diarize": True,
                "num_speakers": 4,
            }
        )

        self.assertEqual(fixed_calls, [4])
        self.assertEqual(spectral_calls, [])
        self.assertEqual(
            {item["spk"] for item in result["sentence_info"]},
            {"0", "1", "2", "3"},
        )


if __name__ == "__main__":
    unittest.main()
