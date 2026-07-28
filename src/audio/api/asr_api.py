import re
import time
from pathlib import Path
from typing import Any, List, Optional

from fastapi import APIRouter, File, UploadFile, Form


from audio.models.asr_models import AIOSLegacyAudioData
from ..core.result import R


_SAFE_LEGACY_KEY_STEM = re.compile(r"[^0-9A-Za-z._\-\u4e00-\u9fff]+")


def _legacy_response_key(
    filename: str | None,
    *,
    epoch_seconds: int | None = None,
) -> str:
    """Build the historical AIOS key without exposing an uploaded path."""

    basename = (filename or "audio").replace("\\", "/").rsplit("/", 1)[-1]
    stem = Path(basename).stem or "audio"
    safe_stem = _SAFE_LEGACY_KEY_STEM.sub("_", stem).strip("._") or "audio"
    timestamp = int(time.time()) if epoch_seconds is None else int(epoch_seconds)
    return f"temp_{timestamp}_{safe_stem}"


def _with_legacy_response_key(result: R[Any], key: str) -> R[Any]:
    """Copy a successful result and change only its legacy HTTP key."""

    if result.code != 200 or not isinstance(result.data, list):
        return result

    copied = result.model_copy(deep=True)
    for item in copied.data or []:
        if isinstance(item, dict):
            item["key"] = key
        elif hasattr(item, "key"):
            item.key = key
    return copied


router = APIRouter(
    prefix="/avs/audio",
    tags=["音视频 / 音频"],
    responses={404: {"description": "Not found"}}, )


@router.post("/v1/recognition")
async def recognize_audio(
    file: UploadFile = File(...),
    hotwords: Optional[str] = Form(None),
    language: Optional[str] = Form("zh-CN"),
) -> R[List[AIOSLegacyAudioData]]:
    """Keep the original AIOS multipart contract exactly unchanged."""

    return await _recognize_with_options(
        file,
        hotwords,
        language,
        diarize=True,
        num_speakers=None,
        allow_partial=False,
    )


@router.post("/v1/recognition/advanced")
async def recognize_audio_advanced(
    file: UploadFile = File(...),
    hotwords: Optional[str] = Form(None),
    language: Optional[str] = Form("zh-CN"),
    diarize: bool = Form(True),
    num_speakers: Optional[int] = Form(None),
    allow_partial: bool = Form(False),
) -> R[List[AIOSLegacyAudioData]]:
    """Expose product controls without changing the legacy AIOS endpoint."""

    return await _recognize_with_options(
        file,
        hotwords,
        language,
        diarize=diarize,
        num_speakers=num_speakers,
        allow_partial=allow_partial,
    )


async def _recognize_with_options(
    file: UploadFile,
    hotwords: Optional[str],
    language: Optional[str],
    *,
    diarize: bool,
    num_speakers: Optional[int],
    allow_partial: bool,
) -> R[List[AIOSLegacyAudioData]]:
    from audio.service.asr_service import recognize_audio as recognize

    legacy_key = _legacy_response_key(file.filename)
    result = await recognize(
        file,
        hotwords,
        language,
        diarize=diarize,
        num_speakers=num_speakers,
        allow_partial=allow_partial,
    )
    return _with_legacy_response_key(result, legacy_key)
