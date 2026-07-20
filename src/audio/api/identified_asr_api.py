"""HTTP endpoint for product-facing ASR plus speaker identity."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, File, Form, UploadFile

from audio.core.result import R
from audio.service.identified_recognition_service import recognize_identified_audio


router = APIRouter(
    prefix="/avs/audio",
    tags=["音视频 / 识别与声纹"],
    responses={404: {"description": "Not found"}},
)


@router.post("/v1/recognition/identified")
async def recognize_identified(
    file: UploadFile = File(...),
    language: str | None = Form("zh-CN"),
    num_speakers: int | None = Form(None),
    identity_threshold: float | None = Form(None),
) -> R[list[dict[str, Any]]]:
    """Diarize one file and replace anonymous labels with enrolled identities."""

    return await recognize_identified_audio(
        file,
        language,
        num_speakers=num_speakers,
        identity_threshold=identity_threshold,
    )


__all__ = ["router"]
