"""Safe FastAPI upload-to-ASR orchestration.

The module deliberately contains no artificial long-audio chunk merger.  The
worker runs VAD/diarization once over the normalized logical file and transcribes
the resulting real time intervals.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import tempfile
import time
from typing import AsyncIterator
from uuid import uuid4

from fastapi import HTTPException, UploadFile
from loguru import logger

from audio.core.result import R
from audio.service.audio_normalizer import (
    AudioNormalizationError,
    NormalizedAudio,
    is_silence,
    normalize_audio,
)
from audio.service.result_aggregation import aggregate_recognition_result
from audio.service.asr.sherpa_onnx_model_service import sherpa_onnx_model_service
from audio.service.asr.sherpa_onnx_worker import (
    WorkerRemoteError,
    WorkerStartupError,
    WorkerTimeoutError,
)
from audio.service.asr.sherpa_qwen3_asr_backend import normalize_sherpa_hotwords


MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(1024 * 1024 * 1024)))
MAX_AUDIO_SECONDS = float(os.environ.get("MAX_AUDIO_SECONDS", "14400"))
ASR_REQUEST_TIMEOUT = float(os.environ.get("ASR_REQUEST_TIMEOUT", "1800"))
FFMPEG_TIMEOUT = float(os.environ.get("FFMPEG_TIMEOUT", "600"))
UPLOAD_CHUNK_BYTES = 1024 * 1024
MAX_CONCURRENT_REQUESTS = max(1, int(os.environ.get("MAX_CONCURRENT_REQUESTS", "8")))
SUPPORTED_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".wma",
    ".flac",
    ".ogg",
    ".opus",
    ".aac",
    ".webm",
}
SUPPORTED_LANGUAGES = {
    "auto",
    "ar",
    "cs",
    "da",
    "de",
    "el",
    "en",
    "en-gb",
    "en-us",
    "es",
    "fa",
    "fi",
    "fil",
    "fr",
    "hi",
    "hu",
    "id",
    "it",
    "ja",
    "ko",
    "mk",
    "ms",
    "nl",
    "pl",
    "pt",
    "ro",
    "ru",
    "sv",
    "th",
    "tr",
    "vi",
    "yue",
    "yue-hk",
    "zh",
    "zh-cn",
}

_request_semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)


class UploadTooLargeError(ValueError):
    pass


@dataclass
class PreparedUpload:
    request_id: str
    original_filename: str
    source_path: str
    normalized: NormalizedAudio

    @property
    def key(self) -> str:
        stem = Path(self.original_filename).stem or "audio"
        safe = re.sub(r"[^0-9A-Za-z._\-\u4e00-\u9fff]+", "_", stem).strip("._")
        return f"{safe or 'audio'}_{self.request_id}"


async def save_upload_limited(
    upload: UploadFile,
    destination: str | Path,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> int:
    """Stream an UploadFile into a request-private path with a hard size limit."""

    target = Path(destination)
    total = 0
    with target.open("xb") as handle:
        while True:
            chunk = await upload.read(UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise UploadTooLargeError(
                    f"upload exceeds configured limit of {max_bytes} bytes"
                )
            handle.write(chunk)
    if total == 0:
        raise AudioNormalizationError("uploaded audio is empty")
    return total


async def prepare_upload(upload: UploadFile, directory: str | Path) -> PreparedUpload:
    filename = Path(upload.filename or "audio.bin").name
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise AudioNormalizationError(
            f"unsupported audio extension {suffix or '<none>'}; supported: {supported}"
        )
    request_id = uuid4().hex
    base = Path(directory)
    source = base / f"source{suffix}"
    normalized_path = base / "normalized.wav"
    await save_upload_limited(upload, source)
    normalized = await asyncio.to_thread(
        normalize_audio,
        source,
        normalized_path,
        target_sample_rate=16_000,
        ffmpeg_timeout=FFMPEG_TIMEOUT,
    )
    if normalized.metadata.duration_seconds > MAX_AUDIO_SECONDS:
        raise AudioNormalizationError(
            "audio duration "
            f"{normalized.metadata.duration_seconds:.3f}s exceeds configured limit "
            f"{MAX_AUDIO_SECONDS:.3f}s"
        )
    return PreparedUpload(
        request_id=request_id,
        original_filename=filename,
        source_path=str(source),
        normalized=normalized,
    )


@asynccontextmanager
async def normalized_upload(upload: UploadFile) -> AsyncIterator[PreparedUpload]:
    """Create and always clean a random request-private working directory."""

    with tempfile.TemporaryDirectory(prefix="cube-audio-") as directory:
        yield await prepare_upload(upload, directory)


def _validate_request_options(language: str | None, hotwords: str | None) -> str:
    normalized_language = (language or "zh-CN").strip().lower()
    if normalized_language not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"language {language!r} is not supported by Qwen3-ASR; "
                f"choose one of {sorted(SUPPORTED_LANGUAGES)}"
            ),
        )
    try:
        # Validate at the HTTP boundary with the exact same normalization and
        # limits used by the production Sherpa backend.  Keep forwarding the
        # caller's original string so legal hotword behavior is unchanged.
        normalize_sherpa_hotwords(hotwords)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return normalized_language


async def recognize_audio(
    file: UploadFile,
    hotwords: str | None = None,
    language: str | None = "zh-CN",
    *,
    diarize: bool = True,
    num_speakers: int | None = None,
    allow_partial: bool = False,
) -> R:
    """Recognize one uploaded logical file and return exactly one data item."""

    normalized_language = _validate_request_options(language, hotwords)
    if num_speakers is not None and not 1 <= num_speakers <= 20:
        raise HTTPException(
            status_code=422, detail="num_speakers must be between 1 and 20"
        )
    if num_speakers is not None and not diarize:
        raise HTTPException(
            status_code=422, detail="num_speakers requires diarize=true"
        )
    started = time.monotonic()

    try:
        # This is a cached fast path after normal warmup, and the strict
        # manifest gate for WARMUP_ENABLED=0 or an idle-worker restart.
        await asyncio.to_thread(sherpa_onnx_model_service.start, timeout=180)
        async with _request_semaphore:
            async with normalized_upload(file) as prepared:
                metadata = prepared.normalized.metadata.to_dict()
                metadata.update(
                    {
                        "original_filename": prepared.original_filename,
                        "upload_bytes": Path(prepared.source_path).stat().st_size,
                    }
                )
                if is_silence(prepared.normalized.samples):
                    result = aggregate_recognition_result(
                        key=prepared.key,
                        duration_ms=int(
                            round(prepared.normalized.metadata.duration_seconds * 1000)
                        ),
                        segments=[],
                        audio_metadata=metadata,
                        model_metadata=sherpa_onnx_model_service.health(),
                        warnings=["NO_SPEECH"],
                    )
                    result["request_id"] = prepared.request_id
                    return R.ok([result])

                response = await asyncio.to_thread(
                    sherpa_onnx_model_service.generate,
                    input=prepared.normalized.path,
                    hotwords=hotwords,
                    language=normalized_language,
                    key=prepared.key,
                    diarize=diarize,
                    num_speakers=num_speakers,
                    allow_partial=allow_partial,
                    timeout=ASR_REQUEST_TIMEOUT,
                )
                if len(response) != 1:
                    raise RuntimeError(
                        f"worker contract violation: expected one result, got {len(response)}"
                    )
                response[0]["audio_metadata"] = metadata
                response[0]["request_id"] = prepared.request_id
                response[0].setdefault("model_metadata", {}).update(
                    {
                        "language_request": language or "zh-CN",
                        "diarization_requested": diarize,
                        "requested_num_speakers": num_speakers,
                    }
                )
                logger.info(
                    "Recognition {} completed in {:.3f}s for {:.3f}s audio",
                    prepared.request_id,
                    time.monotonic() - started,
                    prepared.normalized.metadata.duration_seconds,
                )
                return R.ok(response)
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except AudioNormalizationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except WorkerStartupError as exc:
        raise HTTPException(
            status_code=503, detail=f"model worker startup failed: {exc}"
        ) from exc
    except WorkerTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except WorkerRemoteError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"model operation failed ({exc.error_type}): {exc}",
        ) from exc


async def warmup() -> bool:
    """Start the model worker, complete READY handshake, and run a smoke decode."""

    if os.environ.get("WARMUP_ENABLED", "1") != "1":
        logger.info("ASR warmup disabled by WARMUP_ENABLED")
        return False
    strict = os.environ.get("WARMUP_STRICT", "1") == "1"
    asset = Path(__file__).resolve().parents[1] / "_assets" / "asr_example.wav"
    try:
        await asyncio.to_thread(sherpa_onnx_model_service.start, timeout=180)
        if asset.is_file():
            with tempfile.TemporaryDirectory(prefix="cube-audio-warmup-") as directory:
                normalized = await asyncio.to_thread(
                    normalize_audio,
                    asset,
                    Path(directory) / "warmup.wav",
                    target_sample_rate=16_000,
                    ffmpeg_timeout=FFMPEG_TIMEOUT,
                )
                await asyncio.to_thread(
                    sherpa_onnx_model_service.generate,
                    input=normalized.path,
                    key="warmup",
                    diarize=False,
                    allow_partial=False,
                    timeout=180,
                )
        logger.info("ASR worker warmup completed")
        return True
    except Exception as exc:
        logger.exception("ASR worker warmup failed: {}", exc)
        if strict:
            raise
        return False


async def shutdown_services() -> None:
    await asyncio.to_thread(sherpa_onnx_model_service.shutdown)


__all__ = [
    "PreparedUpload",
    "UploadTooLargeError",
    "normalized_upload",
    "prepare_upload",
    "recognize_audio",
    "save_upload_limited",
    "shutdown_services",
    "warmup",
]
