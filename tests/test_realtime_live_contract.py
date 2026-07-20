from __future__ import annotations

import asyncio
import json
import os
import unittest

import numpy as np
import soundfile as sf
from websockets.asyncio.client import connect

try:
    from . import _bootstrap
except ImportError:
    import _bootstrap  # type: ignore


REALTIME_TEST_URL = os.environ.get("REALTIME_TEST_URL", "")
REALTIME_TEST_ACCESS_CODE = os.environ.get("REALTIME_TEST_ACCESS_CODE", "")


@unittest.skipUnless(
    REALTIME_TEST_URL,
    "set REALTIME_TEST_URL for the live WebSocket contract test",
)
class LiveRealtimeContractTests(unittest.TestCase):
    def test_pcm_is_segmented_before_stop_and_final_summary_follows_stop(self) -> None:
        async def run() -> list[dict]:
            source, sample_rate = sf.read(
                str(_bootstrap.SRC_ROOT / "audio" / "_assets" / "asr_example.wav"),
                dtype="float32",
                always_2d=True,
            )
            mono = source.mean(axis=1)
            self.assertEqual(sample_rate, 16_000)
            waveform = np.concatenate((mono, np.zeros(16_000, dtype=np.float32)))
            pcm = (np.clip(waveform, -1, 1) * 32767).astype("<i2")

            observed: list[dict] = []
            async with connect(REALTIME_TEST_URL, max_size=4 * 1024 * 1024) as socket:
                start_event = {"type": "start", "sample_rate": 16_000}
                if REALTIME_TEST_ACCESS_CODE:
                    start_event["access_code"] = REALTIME_TEST_ACCESS_CODE
                await socket.send(json.dumps(start_event))
                ready = json.loads(await asyncio.wait_for(socket.recv(), timeout=10))
                self.assertEqual(ready["type"], "ready")
                observed.append(ready)

                # 100 ms chunks mirror the browser transport.  No stop event is
                # sent until a final segment has already arrived.
                for offset in range(0, len(pcm), 1_600):
                    await socket.send(pcm[offset : offset + 1_600].tobytes())

                while True:
                    event = json.loads(
                        await asyncio.wait_for(socket.recv(), timeout=60)
                    )
                    observed.append(event)
                    if event.get("type") == "segment":
                        break
                segment = observed[-1]
                self.assertTrue(str(segment.get("text", "")).strip(), segment)
                self.assertTrue(segment.get("speaker_label"), segment)
                self.assertGreater(int(segment.get("end_ms", 0)), 0)

                await socket.send(json.dumps({"type": "stop"}))
                while True:
                    event = json.loads(
                        await asyncio.wait_for(socket.recv(), timeout=60)
                    )
                    observed.append(event)
                    if event.get("type") == "session_summary":
                        break
            return observed

        events = asyncio.run(run())
        event_types = [event["type"] for event in events]
        self.assertLess(event_types.index("segment"), event_types.index("session_summary"))


if __name__ == "__main__":
    unittest.main()
