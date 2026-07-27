from typing import List, Optional

from fastapi import APIRouter, File, UploadFile, Form


from audio.models.asr_models import AIOSLegacyAudioData
from ..core.result import R

router = APIRouter(
    prefix="/avs/audio",
    tags=["音视频 / 音频"],
    responses={404: {"description": "Not found"}}, )


@router.post("/v1/recognition")
async def recognize_audio(
    file: UploadFile = File(...),
    hotwords: Optional[str] = Form(None),
    language: Optional[str] = Form("zh-CN"),
    diarize: bool = Form(True),
    num_speakers: Optional[int] = Form(None),
    allow_partial: bool = Form(False),
) -> R[List[AIOSLegacyAudioData]]:
    from audio.service.asr_service import recognize_audio as recognize

    return await recognize(
        file,
        hotwords,
        language,
        diarize=diarize,
        num_speakers=num_speakers,
        allow_partial=allow_partial,
    )
