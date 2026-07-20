from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from audio.api import realtime_api
from audio.service.realtime_service import (
    RealtimeConfig,
    RealtimeSession,
    SpeakerIdentityResolver,
    UnknownSpeakerClusterer,
)


class FakeModel:
    def __init__(self, embedding: list[float] | None = None):
        self.embedding = embedding or [1.0, 0.0]
        self.generated = 0

    def generate(self, **kwargs):
        self.generated += 1
        return [{"text": f"测试句子{self.generated}", "segments": []}]

    def extract_embedding(self, wav_path: str):
        return {"embedding": self.embedding}


class FakeVoiceprints:
    def __init__(self, accepted: str | None = None, score: float = 0.2):
        self.accepted = accepted
        self.score = score

    def identify(self, embedding, *, top_k=5, threshold=None):
        matches = (
            [{"speaker_id": self.accepted or "候选人", "score": self.score}]
            if self.score is not None
            else []
        )
        return {
            "accepted": self.accepted is not None,
            "identified_speaker_id": self.accepted,
            "matches": matches,
        }


def pcm(samples: np.ndarray) -> bytes:
    return (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()


def test_unknown_clusterer_reuses_close_voice_and_splits_different_voice():
    clusters = UnknownSpeakerClusterer(threshold=0.8)
    assert clusters.assign([1.0, 0.0])[0] == "陌生人1"
    label, score = clusters.assign([0.99, 0.01])
    assert label == "陌生人1"
    assert score == pytest.approx(0.9999, abs=0.001)
    assert clusters.assign([0.0, 1.0])[0] == "陌生人2"
    assert clusters.count == 2


def test_identity_resolver_prioritizes_enrolled_name():
    async def run():
        resolver = SpeakerIdentityResolver(
            voiceprints=FakeVoiceprints("张三", 0.91), unknown_threshold=0.8
        )
        return await resolver.resolve([1.0, 0.0])

    result = asyncio.run(run())
    assert result == {
        "speaker_label": "张三",
        "speaker_id": "张三",
        "identity_status": "enrolled",
        "identity_score": pytest.approx(0.91),
    }


def test_pause_submits_segment_before_stop_and_stop_flushes_summary():
    events: list[dict] = []

    async def run():
        config = RealtimeConfig(
            speech_rms_threshold=0.01,
            silence_ms=100,
            pre_roll_ms=40,
            post_roll_ms=20,
            min_speech_ms=80,
            max_speech_seconds=2,
        )

        async def send(event):
            events.append(event)

        session = RealtimeSession(
            send,
            config=config,
            model_service=FakeModel(),
            voiceprints=FakeVoiceprints(None, score=None),
        )
        await session.start()
        # 200 ms speech followed by enough silence finalizes while connected.
        await session.feed_pcm16(pcm(np.full(3200, 0.2, dtype=np.float32)))
        await session.feed_pcm16(pcm(np.zeros(2400, dtype=np.float32)))
        await asyncio.wait_for(session._queue.join(), timeout=2)
        assert any(event["type"] == "segment" for event in events)
        await session.stop()

    asyncio.run(run())
    kinds = [event["type"] for event in events]
    assert kinds[0] == "ready"
    assert "speech_start" in kinds
    assert kinds.index("segment") < kinds.index("session_summary")
    segment = next(event for event in events if event["type"] == "segment")
    assert segment["text"] == "测试句子1"
    assert segment["speaker_label"] == "陌生人1"
    assert segment["identity_status"] == "unknown"


def test_continuous_speech_is_forced_into_bounded_turns():
    events: list[dict] = []

    async def run():
        async def send(event):
            events.append(event)

        session = RealtimeSession(
            send,
            config=RealtimeConfig(
                max_speech_seconds=0.2,
                min_speech_ms=40,
                pre_roll_ms=20,
                speech_start_ms=20,
            ),
            model_service=FakeModel(),
            voiceprints=FakeVoiceprints(None, score=None),
        )
        await session.start()
        await session.feed_pcm16(pcm(np.full(16_000, 0.2, dtype=np.float32)))
        await session.stop()

    asyncio.run(run())
    segments = [event for event in events if event["type"] == "segment"]
    assert len(segments) >= 3
    assert all(event["forced_boundary"] for event in segments[:-1])


def test_invalid_pcm_payload_is_rejected():
    async def run():
        async def send(event):
            pass

        session = RealtimeSession(send, model_service=FakeModel())
        await session.start()
        with pytest.raises(ValueError, match="even number"):
            await session.feed_pcm16(b"x")
        await session.stop(emit_summary=False, flush=False)

    asyncio.run(run())


def test_speaker_failure_keeps_the_transcript_and_marks_identity_unknown():
    events: list[dict] = []

    class FailingSpeakerModel(FakeModel):
        def extract_embedding(self, wav_path: str):
            raise RuntimeError("speaker sample is unusable")

    async def run():
        async def send(event):
            events.append(event)

        session = RealtimeSession(
            send,
            config=RealtimeConfig(
                speech_rms_threshold=0.01,
                silence_ms=100,
                min_speech_ms=80,
            ),
            model_service=FailingSpeakerModel(),
            voiceprints=FakeVoiceprints(None, score=None),
        )
        await session.start()
        await session.feed_pcm16(pcm(np.full(3200, 0.2, dtype=np.float32)))
        await session.feed_pcm16(pcm(np.zeros(2400, dtype=np.float32)))
        await session.stop()

    asyncio.run(run())
    segment = next(event for event in events if event["type"] == "segment")
    assert segment["text"] == "测试句子1"
    assert segment["speaker_label"] == "陌生人1"
    assert segment["identity_status"] == "unknown"
    assert segment["identity_reason"] == "speaker_embedding_unavailable"


def test_websocket_protocol_with_injected_session(monkeypatch):
    class FakeSession:
        def __init__(self, send, *, config):
            self.send = send

        async def start(self):
            await self.send({"type": "ready", "sample_rate": 16000})

        async def feed_pcm16(self, payload):
            assert payload == b"\x00\x00"
            await self.send({"type": "speech_start", "start_ms": 0})

        async def stop(self, *, emit_summary=True, flush=True):
            if emit_summary:
                await self.send({"type": "session_summary"})

    monkeypatch.setattr(realtime_api, "RealtimeSession", FakeSession)
    app = FastAPI()
    app.include_router(realtime_api.router)
    with TestClient(app) as client:
        with client.websocket_connect("/avs/audio/v1/realtime") as socket:
            socket.send_text(json.dumps({"type": "start", "sample_rate": 16000}))
            assert socket.receive_json()["type"] == "ready"
            socket.send_bytes(b"\x00\x00")
            assert socket.receive_json()["type"] == "speech_start"
            socket.send_text(json.dumps({"type": "stop"}))
            assert socket.receive_json()["type"] == "session_summary"
