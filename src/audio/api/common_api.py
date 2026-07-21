from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from audio.service.asr.sherpa_onnx_model_service import sherpa_onnx_model_service


router = APIRouter(
    prefix="/avs",
    tags=["音视频 / 音频"],
    responses={404: {"description": "Not found"}},
)


@router.get("/health")
def health_check(deep: bool = Query(False)) -> dict:
    """Liveness plus model/worker readiness; ``deep`` performs correlated RPC."""

    return sherpa_onnx_model_service.health(deep=deep)


@router.get("/ready")
def readiness_check() -> dict:
    status = sherpa_onnx_model_service.health(deep=False)
    if status.get("status") != "ready":
        raise HTTPException(status_code=503, detail=status)
    return status
