"""Run a reproducible named-speaker product acceptance against a live service."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx
import numpy as np
import soundfile as sf
from websockets.asyncio.client import connect


def _json(response: httpx.Response) -> dict[str, Any]:
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, dict) and payload.get("code", 200) != 200:
        raise RuntimeError(f"business request failed: {payload}")
    return payload


def _without_embeddings(value: Any) -> Any:
    """Return a JSON-safe copy without exact ``embedding`` dictionary keys."""

    if isinstance(value, dict):
        return {
            key: _without_embeddings(item)
            for key, item in value.items()
            if key != "embedding"
        }
    if isinstance(value, list):
        return [_without_embeddings(item) for item in value]
    return value


def _post_audio(
    client: httpx.Client,
    url: str,
    audio: Path,
    fields: dict[str, str] | None = None,
) -> dict[str, Any]:
    with audio.open("rb") as handle:
        return _json(
            client.post(
                url,
                data=fields or {},
                files={"file": (audio.name, handle, "audio/wav")},
            )
        )


def _websocket_url(base_url: str) -> str:
    parsed = urlparse(base_url)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    return urlunparse((scheme, parsed.netloc, "/avs/audio/v1/realtime", "", "", ""))


async def _run_realtime(
    url: str,
    audio: Path,
    access_code: str = "",
) -> list[dict[str, Any]]:
    waveform, sample_rate = sf.read(str(audio), dtype="float32", always_2d=True)
    if sample_rate != 16_000:
        raise RuntimeError(f"acceptance WAV must be 16 kHz, got {sample_rate}")
    mono = waveform.mean(axis=1)
    # A real pause finalizes the segment before the stop control is sent.
    mono = np.concatenate((mono, np.zeros(16_000, dtype=np.float32)))
    pcm = (np.clip(mono, -1, 1) * 32767).astype("<i2")
    events: list[dict[str, Any]] = []

    async with connect(url, max_size=4 * 1024 * 1024) as socket:
        start_event: dict[str, Any] = {"type": "start", "sample_rate": 16_000}
        if access_code:
            start_event["access_code"] = access_code
        await socket.send(json.dumps(start_event))
        ready = json.loads(await asyncio.wait_for(socket.recv(), timeout=10))
        events.append(ready)
        if ready.get("type") != "ready":
            raise RuntimeError(f"unexpected realtime handshake: {ready}")

        for offset in range(0, len(pcm), 1_600):
            await socket.send(pcm[offset : offset + 1_600].tobytes())

        while not any(event.get("type") == "segment" for event in events):
            events.append(
                json.loads(await asyncio.wait_for(socket.recv(), timeout=60))
            )

        await socket.send(json.dumps({"type": "stop"}))
        while not any(event.get("type") == "session_summary" for event in events):
            events.append(
                json.loads(await asyncio.wait_for(socket.recv(), timeout=60))
            )
    return events


def run(
    base_url: str,
    audio: Path,
    speaker_id: str,
    output_dir: Path,
    access_code: str = "",
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    base_url = base_url.rstrip("/")
    # Local acceptance must never be routed through a corporate/system proxy.
    headers = {"X-Cube-Access-Code": access_code} if access_code else {}
    with httpx.Client(timeout=180, trust_env=False, headers=headers) as client:
        health = _json(client.get(f"{base_url}/avs/health"))
        enrollment = _post_audio(
            client,
            f"{base_url}/avs/audio/v1/speaker/enroll",
            audio,
            {"speaker_id": speaker_id},
        )
        identify = _post_audio(
            client,
            f"{base_url}/avs/audio/v1/speaker/identify",
            audio,
            {"top_k": "5"},
        )
        recognition = _post_audio(
            client,
            f"{base_url}/avs/audio/v1/recognition",
            audio,
            {"language": "zh-CN", "diarize": "false", "allow_partial": "false"},
        )
        combined = _post_audio(
            client,
            f"{base_url}/avs/audio/v1/recognition/identified",
            audio,
            {"language": "zh-CN", "num_speakers": "1"},
        )

    realtime_events = asyncio.run(
        _run_realtime(_websocket_url(base_url), audio, access_code)
    )
    identify_data = identify.get("data") or {}
    combined_item = (combined.get("data") or [{}])[0]
    combined_segments = combined_item.get("display_segments") or []
    realtime_segments = [
        event for event in realtime_events if event.get("type") == "segment"
    ]
    checks = {
        "health_ready": health.get("status") == "ready",
        "identify_named_speaker": (
            identify_data.get("accepted") is True
            and identify_data.get("identified_speaker_id") == speaker_id
        ),
        "legacy_asr_has_text": bool(
            str(((recognition.get("data") or [{}])[0]).get("text", "")).strip()
        ),
        "combined_named_speaker": bool(combined_segments)
        and all(segment.get("speaker_label") == speaker_id for segment in combined_segments),
        "realtime_segment_before_stop_summary": bool(realtime_segments)
        and next(
            index for index, event in enumerate(realtime_events) if event.get("type") == "segment"
        )
        < next(
            index
            for index, event in enumerate(realtime_events)
            if event.get("type") == "session_summary"
        ),
        "realtime_named_speaker": bool(realtime_segments)
        and all(event.get("speaker_label") == speaker_id for event in realtime_segments),
    }
    artifact = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_url": base_url,
        "access_code_supplied": bool(access_code),
        "speaker_id": speaker_id,
        "audio": {
            "path": str(audio.resolve()),
            "sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
        },
        "health": health,
        "enrollment": enrollment,
        "identify": identify,
        "legacy_recognition": recognition,
        "combined_recognition": combined,
        "realtime_events": realtime_events,
        "checks": checks,
        "passed": all(checks.values()),
    }
    persisted_artifact = _without_embeddings(artifact)
    (output_dir / "product_acceptance.json").write_text(
        json.dumps(persisted_artifact, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "realtime_events.jsonl").write_text(
        "".join(
            json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n"
            for event in persisted_artifact["realtime_events"]
        ),
        encoding="utf-8",
    )
    if not artifact["passed"]:
        raise RuntimeError(f"product acceptance failed: {checks}")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8088")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--speaker-id", default="张三")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    access_code = os.environ.get("CUBE_LAN_ACCESS_CODE", "").strip()
    result = run(
        args.base_url,
        args.audio.resolve(),
        args.speaker_id,
        args.output_dir.resolve(),
        access_code,
    )
    print(json.dumps({"passed": result["passed"], "checks": result["checks"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
