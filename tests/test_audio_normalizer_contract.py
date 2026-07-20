from __future__ import annotations

import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

try:
    import numpy as np
    from audio.service.audio_normalizer import (
        AudioNormalizationError,
        detect_energy_speech_segments,
        is_silence,
        normalize_audio,
    )

    NORMALIZER_AVAILABLE = True
    NORMALIZER_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - dependency installation stage
    NORMALIZER_AVAILABLE = False
    NORMALIZER_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


def write_stereo_44100(path: Path, seconds: float = 1.0) -> None:
    sample_rate = 44_100
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        output = bytearray()
        for index in range(int(sample_rate * seconds)):
            left = int(0.25 * 32767 * math.sin(2 * math.pi * 440 * index / sample_rate))
            right = int(0.15 * 32767 * math.sin(2 * math.pi * 660 * index / sample_rate))
            output.extend(struct.pack("<hh", left, right))
        handle.writeframes(output)


@unittest.skipUnless(NORMALIZER_AVAILABLE, f"normalizer dependencies unavailable: {NORMALIZER_IMPORT_ERROR}")
class AudioNormalizerContractTests(unittest.TestCase):
    def test_every_wav_is_downmixed_resampled_and_float32(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "input-44100-stereo.wav"
            target = Path(temporary) / "normalized.wav"
            write_stereo_44100(source)
            normalized = normalize_audio(source, target)
            self.assertEqual(normalized.sample_rate, 16_000)
            self.assertEqual(normalized.samples.dtype, np.float32)
            self.assertEqual(normalized.samples.ndim, 1)
            self.assertTrue(np.isfinite(normalized.samples).all())
            self.assertEqual(normalized.metadata.channels, 1)
            self.assertEqual(normalized.metadata.sample_rate, 16_000)
            self.assertAlmostEqual(normalized.metadata.duration_seconds, 1.0, delta=0.01)
            with wave.open(str(target), "rb") as handle:
                self.assertEqual(handle.getframerate(), 16_000)
                self.assertEqual(handle.getnchannels(), 1)
                self.assertEqual(handle.getsampwidth(), 2)

    def test_input_and_output_must_be_distinct(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "same.wav"
            write_stereo_44100(source, seconds=0.1)
            with self.assertRaises(AudioNormalizationError):
                normalize_audio(source, source)

    def test_digital_and_low_energy_silence_are_rejected(self) -> None:
        self.assertTrue(is_silence(np.zeros(16_000, dtype=np.float32)))
        self.assertTrue(is_silence(np.full(16_000, 0.0001, dtype=np.float32)))
        tone = (0.1 * np.sin(2 * np.pi * 220 * np.arange(16_000) / 16_000)).astype(np.float32)
        self.assertFalse(is_silence(tone))

    def test_nonfinite_waveforms_are_rejected(self) -> None:
        waveform = np.zeros(100, dtype=np.float32)
        waveform[10] = np.nan
        with self.assertRaises(AudioNormalizationError):
            is_silence(waveform)

    def test_energy_segments_come_from_audio_boundaries(self) -> None:
        sample_rate = 16_000
        waveform = np.zeros(sample_rate * 2, dtype=np.float32)
        begin, end = int(0.5 * sample_rate), int(1.5 * sample_rate)
        waveform[begin:end] = 0.1 * np.sin(
            2 * np.pi * 220 * np.arange(end - begin) / sample_rate
        )
        segments = detect_energy_speech_segments(waveform, sample_rate)
        self.assertEqual(len(segments), 1)
        detected_start, detected_end = segments[0]
        self.assertLessEqual(detected_start, 0.5)
        self.assertGreaterEqual(detected_start, 0.35)
        self.assertGreaterEqual(detected_end, 1.5)
        self.assertLessEqual(detected_end, 1.65)


if __name__ == "__main__":
    unittest.main()

