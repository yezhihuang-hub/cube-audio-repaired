from __future__ import annotations

from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from audio.core.result import R
from audio.service.asr.sherpa_onnx_worker import (
    WorkerRemoteError,
    WorkerStartupError,
    WorkerTimeoutError,
)
from audio.service.audio_normalizer import AudioNormalizationError
from audio.service.asr_service import UploadTooLargeError
from audio.service.voiceprint_service import (
    VoiceprintStoreError,
    voiceprint_service,
)


router = APIRouter(
    prefix="/avs/audio/v1/speaker",
    tags=["音视频 / 声纹"],
    responses={404: {"description": "Not found"}},
)


async def _embedding(file: UploadFile) -> dict[str, Any]:
    try:
        return await voiceprint_service.embedding_from_upload(file)
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except AudioNormalizationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except WorkerStartupError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except WorkerTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except WorkerRemoteError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"speaker model operation failed ({exc.error_type}): {exc}",
        ) from exc


@router.post("/embedding")
async def extract_embedding(file: UploadFile = File(...)) -> R[dict[str, Any]]:
    return R.ok(await _embedding(file))


@router.post("/enroll")
async def enroll_speaker(
    speaker_id: str = Form(...), file: UploadFile = File(...)
) -> R[dict[str, Any]]:
    extracted = await _embedding(file)
    try:
        record = voiceprint_service.enroll(
            speaker_id,
            extracted["embedding"],
            metadata={
                "last_audio_metadata": extracted.get("audio_metadata", {}),
                "model_metadata": extracted.get("model_metadata", {}),
            },
        )
    except VoiceprintStoreError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return R.ok({"enrollment": record, "extraction": extracted})


@router.post("/verify")
async def verify_speaker(
    speaker_id: str = Form(...),
    file: UploadFile = File(...),
    threshold: float | None = Form(None),
) -> R[dict[str, Any]]:
    extracted = await _embedding(file)
    try:
        result = voiceprint_service.verify(
            speaker_id, extracted["embedding"], threshold=threshold
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=404, detail=f"speaker is not enrolled: {speaker_id}"
        ) from exc
    except VoiceprintStoreError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result["extraction"] = extracted
    return R.ok(result)


@router.post("/identify")
async def identify_speaker(
    file: UploadFile = File(...),
    top_k: int = Form(5),
    threshold: float | None = Form(None),
) -> R[dict[str, Any]]:
    extracted = await _embedding(file)
    try:
        result = voiceprint_service.identify(
            extracted["embedding"], top_k=top_k, threshold=threshold
        )
    except VoiceprintStoreError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result["extraction"] = extracted
    return R.ok(result)


@router.get("/enroll")
def list_enrollments() -> R[list[dict[str, Any]]]:
    return R.ok(voiceprint_service.list())


@router.delete("/enroll/{speaker_id}")
def delete_enrollment(speaker_id: str) -> R[dict[str, Any]]:
    try:
        deleted = voiceprint_service.delete(speaker_id)
    except VoiceprintStoreError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(
            status_code=404, detail=f"speaker is not enrolled: {speaker_id}"
        )
    return R.ok({"speaker_id": speaker_id, "deleted": True})

