from __future__ import annotations

import concurrent.futures
import math
import os
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from typing import Any, Mapping

try:
    from . import _bootstrap
except ImportError:
    import _bootstrap  # type: ignore

from benchmark_common import (
    audio_duration_seconds,
    extract_recognition,
    post_multipart_file,
    require_business_success,
)


def recognition_url() -> str:
    configured = os.environ.get("ASR_TEST_BASE_URL", "").rstrip("/")
    if configured.endswith("/avs/audio/v1/recognition"):
        return configured
    return configured + "/avs/audio/v1/recognition"


def response_items(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    data = payload.get("data")
    if isinstance(data, Mapping):
        return [data]
    if isinstance(data, list):
        return [item for item in data if isinstance(item, Mapping)]
    return []


def write_pcm16_wav(path: Path, *, sample_rate: int, channels: int, seconds: float, amplitude: float) -> None:
    frames = int(sample_rate * seconds)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        output = bytearray()
        for frame in range(frames):
            value = int(32767 * amplitude * math.sin(2 * math.pi * 440 * frame / sample_rate))
            for channel in range(channels):
                output.extend(struct.pack("<h", value if channel == 0 else -value))
        handle.writeframes(output)


@unittest.skipUnless(os.environ.get("ASR_TEST_BASE_URL"), "set ASR_TEST_BASE_URL for live HTTP contract tests")
class LiveHTTPContractTests(unittest.TestCase):
    timeout = float(os.environ.get("ASR_TEST_TIMEOUT", "600"))

    def post(self, path: Path, **fields: Any) -> Mapping[str, Any]:
        access_code = os.environ.get("ASR_TEST_ACCESS_CODE", "")
        result = post_multipart_file(
            recognition_url(),
            path,
            fields={"language": "zh-CN", **fields},
            headers={"X-Cube-Access-Code": access_code} if access_code else None,
            timeout=self.timeout,
        )
        return require_business_success(result)

    def test_silence_never_returns_hallucinated_text(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            silence = Path(temporary) / "silence.wav"
            write_pcm16_wav(silence, sample_rate=16000, channels=1, seconds=1.0, amplitude=0.0)
            payload = self.post(silence)
        text, segments, _ = extract_recognition(payload)
        self.assertEqual(text, "")
        self.assertEqual(segments, [], payload)

    def test_stereo_44k_wav_is_normalized_not_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            stereo = Path(temporary) / "stereo-44100.wav"
            write_pcm16_wav(stereo, sample_rate=44100, channels=2, seconds=1.0, amplitude=0.2)
            payload = self.post(stereo)
        items = response_items(payload)
        self.assertEqual(len(items), 1, payload)
        self.assertEqual(
            set(items[0]),
            {"key", "text", "start", "end", "sentence_info"},
            payload,
        )
        self.assertGreaterEqual(int(items[0]["end"]), 900)
        self.assertLessEqual(int(items[0]["end"]), 1100)

    def test_concurrent_speech_and_silence_cannot_swap_results(self) -> None:
        speech = Path(
            os.environ.get(
                "ASR_SPEECH_FIXTURE",
                str(_bootstrap.SRC_ROOT / "audio" / "_assets" / "asr_example.wav"),
            )
        )
        self.assertTrue(speech.is_file(), speech)
        rounds = int(os.environ.get("ASR_HTTP_CONCURRENCY_ROUNDS", "2"))
        with tempfile.TemporaryDirectory() as temporary:
            silence = Path(temporary) / "silence.wav"
            write_pcm16_wav(silence, sample_rate=16000, channels=1, seconds=1.0, amplitude=0.0)
            jobs = [("speech", speech), ("silence", silence)] * rounds
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(jobs))) as executor:
                futures = [(kind, executor.submit(self.post, path)) for kind, path in jobs]
                observed = []
                for kind, future in futures:
                    payload = future.result()
                    text, segments, _ = extract_recognition(payload)
                    observed.append((kind, text, segments))
        for kind, text, segments in observed:
            if kind == "silence":
                self.assertEqual(text, "", observed)
                self.assertEqual(segments, [], observed)
            else:
                self.assertTrue(text.strip(), observed)
                self.assertTrue(segments, observed)

    @unittest.skipUnless(os.environ.get("ASR_LONG_AUDIO_FIXTURE"), "set ASR_LONG_AUDIO_FIXTURE for long-audio test")
    def test_long_audio_is_one_document_without_exact_duplicate_segments(self) -> None:
        path = Path(os.environ["ASR_LONG_AUDIO_FIXTURE"])
        payload = self.post(path)
        items = response_items(payload)
        self.assertEqual(len(items), 1, "long audio must preserve data[0] compatibility")
        text, segments, no_speech = extract_recognition(payload)
        self.assertTrue(text or no_speech)
        duration_ms = audio_duration_seconds(path) * 1000
        self.assertLessEqual(float(items[0].get("end", 0)), duration_ms + 100)
        seen: set[tuple[Any, ...]] = set()
        previous_start = -1.0
        for segment in segments:
            start = float(segment["start"])
            end = float(segment["end"])
            key = (segment.get("speaker", segment.get("spk")), start, end, segment.get("text", ""))
            self.assertNotIn(key, seen, f"exact duplicate segment: {key}")
            seen.add(key)
            self.assertGreaterEqual(start, previous_start)
            self.assertGreater(end, start)
            self.assertLessEqual(end, duration_ms + 100)
            previous_start = start


if __name__ == "__main__":
    unittest.main()
