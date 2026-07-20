"""WebSocket protocol for continuous browser microphone processing."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from audio.service.access_control import is_access_code_valid
from audio.service.realtime_service import RealtimeConfig, RealtimeSession


router = APIRouter(tags=["音视频 / 实时麦克风"])


def _start_config(message: dict[str, Any]) -> RealtimeConfig:
    if not isinstance(message, dict):
        raise ValueError("start event must be a JSON object")
    if message.get("type") != "start":
        raise ValueError("first message must be a start event")
    sample_rate = int(message.get("sample_rate", 16_000))
    identity_threshold = message.get("identity_threshold")
    if identity_threshold is not None:
        identity_threshold = float(identity_threshold)
    return RealtimeConfig(
        sample_rate=sample_rate,
        identity_threshold=identity_threshold,
        unknown_threshold=float(message.get("unknown_threshold", 0.55)),
    )


@router.websocket("/avs/audio/v1/realtime")
async def realtime_microphone(websocket: WebSocket) -> None:
    await websocket.accept()
    send_lock = asyncio.Lock()
    session: RealtimeSession | None = None

    async def send(event: dict[str, Any]) -> None:
        if websocket.application_state != WebSocketState.CONNECTED:
            return
        async with send_lock:
            await websocket.send_json(event)

    try:
        try:
            first = await asyncio.wait_for(websocket.receive_text(), timeout=15)
            start_message = json.loads(first)
            candidate = (
                start_message.get("access_code")
                if isinstance(start_message, dict)
                else None
            )
            if not is_access_code_valid(candidate):
                # Policy violation: close without an error payload so neither
                # the configured secret nor validation detail is disclosed.
                await websocket.close(code=1008)
                return
            config = _start_config(start_message)
        except asyncio.TimeoutError as exc:
            raise ValueError("start event was not received within 15 seconds") from exc
        except json.JSONDecodeError as exc:
            raise ValueError("start event must be valid JSON") from exc

        session = RealtimeSession(send, config=config)
        await session.start()

        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            payload = message.get("bytes")
            if payload is not None:
                await session.feed_pcm16(payload)
                continue
            text = message.get("text")
            if text is None:
                continue
            try:
                control = json.loads(text)
            except json.JSONDecodeError:
                await send(
                    {
                        "type": "error",
                        "code": "INVALID_CONTROL",
                        "message": "控制消息必须是 JSON",
                        "recoverable": True,
                    }
                )
                continue
            if control.get("type") == "stop":
                await session.stop()
                session = None
                await websocket.close(code=1000)
                return
            if control.get("type") == "ping":
                await send({"type": "pong"})
                continue
            await send(
                {
                    "type": "error",
                    "code": "UNKNOWN_CONTROL",
                    "message": f"不支持的控制消息: {control.get('type')!r}",
                    "recoverable": True,
                }
            )
    except WebSocketDisconnect:
        pass
    except ValueError as exc:
        await send(
            {
                "type": "error",
                "code": "INVALID_INPUT",
                "message": str(exc),
                "recoverable": False,
            }
        )
        if websocket.application_state == WebSocketState.CONNECTED:
            await websocket.close(code=1003)
    except Exception as exc:
        await send(
            {
                "type": "error",
                "code": "REALTIME_SESSION_FAILED",
                "message": str(exc),
                "recoverable": False,
            }
        )
        if websocket.application_state == WebSocketState.CONNECTED:
            await websocket.close(code=1011)
    finally:
        if session is not None:
            await session.stop(emit_summary=False, flush=False)


__all__ = ["router"]
