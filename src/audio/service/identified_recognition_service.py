"""File recognition enriched with enrolled speaker identities.

The ASR worker owns the diarization decision.  This service keeps that output
intact, concatenates all real intervals belonging to each anonymous diarization
speaker, and performs exactly one voiceprint lookup for that logical speaker.
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
import time
from typing import Any, Iterable, Mapping

from fastapi import HTTPException, UploadFile
from loguru import logger

from audio.core.result import R
from audio.service.audio_normalizer import AudioNormalizationError, is_silence
from audio.service.result_aggregation import aggregate_recognition_result
from audio.service.asr.sherpa_onnx_model_service import sherpa_onnx_model_service
from audio.service.asr.sherpa_onnx_worker import (
    WorkerRemoteError,
    WorkerStartupError,
    WorkerTimeoutError,
)
from audio.service.asr_service import (
    ASR_REQUEST_TIMEOUT,
    UploadTooLargeError,
    _request_semaphore,
    _validate_request_options,
    normalized_upload,
)
from audio.service.voiceprint_service import (
    VoiceprintStoreError,
    voiceprint_service,
)


MIN_EMBEDDING_SAMPLES = 8_000
SAMPLE_RATE = 16_000


def _clip_interval(
    segment: Mapping[str, Any], *, sample_count: int, sample_rate: int = SAMPLE_RATE
) -> tuple[int, int]:
    """Convert a millisecond segment to a safe, in-bounds sample interval."""

    start_ms = max(0, int(segment.get("start", 0)))
    end_ms = max(start_ms, int(segment.get("end", start_ms)))
    start = min(sample_count, int(round(start_ms * sample_rate / 1000)))
    end = min(sample_count, int(round(end_ms * sample_rate / 1000)))
    return start, max(start, end)


def _speaker_order(segments: Iterable[Mapping[str, Any]]) -> list[str]:
    """Return diarization labels in deterministic first-appearance order."""

    ordered: list[str] = []
    seen: set[str] = set()
    for segment in segments:
        speaker = str(segment.get("spk", segment.get("speaker", "0")))
        if speaker not in seen:
            seen.add(speaker)
            ordered.append(speaker)
    return ordered


def _format_timestamp(milliseconds: int) -> str:
    value = max(0, int(milliseconds))
    minutes, remainder = divmod(value, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"{minutes:02d}:{seconds:02d}.{millis:03d}"


def _unknown_identity(
    original_spk: str,
    speaker_label: str,
    *,
    audio_seconds: float,
    threshold: float | None,
    reason: str,
) -> dict[str, Any]:
    return {
        "original_spk": original_spk,
        "speaker_label": speaker_label,
        "speaker_id": None,
        "identity_status": "unknown",
        "identity_score": None,
        "audio_seconds": round(audio_seconds, 6),
        "identity_threshold": threshold,
        "reason": reason,
        "matches": [],
    }


async def _resolve_speaker_identities(
    *,
    segments: list[dict[str, Any]],
    samples: Any,
    directory: Path,
    identity_threshold: float | None,
) -> list[dict[str, Any]]:
    """Extract one embedding per diarized speaker and assign product labels."""

    import numpy as np
    import soundfile as sf

    waveform = np.asarray(samples, dtype=np.float32).reshape(-1)
    identities: list[dict[str, Any]] = []
    pending_unknowns: list[dict[str, Any]] = []

    for order_index, speaker in enumerate(_speaker_order(segments)):
        pieces: list[Any] = []
        for segment in segments:
            segment_speaker = str(segment.get("spk", segment.get("speaker", "0")))
            if segment_speaker != speaker:
                continue
            start, end = _clip_interval(segment, sample_count=len(waveform))
            if end > start:
                pieces.append(waveform[start:end])

        combined_samples = sum(len(piece) for piece in pieces)
        duration = combined_samples / SAMPLE_RATE
        if combined_samples < MIN_EMBEDDING_SAMPLES:
            identity = _unknown_identity(
                speaker,
                "",
                audio_seconds=duration,
                threshold=identity_threshold,
                reason="insufficient_speaker_audio",
            )
            pending_unknowns.append(identity)
            identities.append(identity)
            continue

        speaker_path = directory / f"speaker-{order_index:02d}.wav"

        def write_fragments() -> None:
            # Stream views into the WAV instead of materializing a second copy
            # of a potentially hours-long speaker track in parent-process RAM.
            with sf.SoundFile(
                str(speaker_path),
                mode="w",
                samplerate=SAMPLE_RATE,
                channels=1,
                subtype="PCM_16",
                format="WAV",
            ) as output:
                for piece in pieces:
                    output.write(np.ascontiguousarray(piece, dtype=np.float32))

        try:
            await asyncio.to_thread(write_fragments)
            extraction = await asyncio.to_thread(
                sherpa_onnx_model_service.extract_embedding,
                str(speaker_path),
                timeout=ASR_REQUEST_TIMEOUT,
            )
            identification = await asyncio.to_thread(
                voiceprint_service.identify,
                extraction["embedding"],
                threshold=identity_threshold,
            )
        except Exception as exc:
            # A single noisy/degenerate speaker track must not discard an
            # otherwise valid ASR transcript for the whole meeting.
            identity = _unknown_identity(
                speaker,
                "",
                audio_seconds=duration,
                threshold=identity_threshold,
                reason="speaker_identity_failed",
            )
            identity["identity_error"] = str(exc)
            pending_unknowns.append(identity)
            identities.append(identity)
            continue
        finally:
            try:
                speaker_path.unlink(missing_ok=True)
            except OSError:
                pass
        matches = list(identification.get("matches") or [])
        best_score = float(matches[0]["score"]) if matches else None
        speaker_id = identification.get("identified_speaker_id")
        if identification.get("accepted") and speaker_id:
            identities.append(
                {
                    "original_spk": speaker,
                    "speaker_label": str(speaker_id),
                    "speaker_id": str(speaker_id),
                    "identity_status": "enrolled",
                    "identity_score": best_score,
                    "audio_seconds": round(duration, 6),
                    "identity_threshold": identification.get("threshold"),
                    "threshold_source": identification.get("threshold_source"),
                    "reason": None,
                    "matches": matches,
                }
            )
        else:
            identity = _unknown_identity(
                speaker,
                "",
                audio_seconds=duration,
                threshold=identification.get("threshold", identity_threshold),
                reason=("not_enrolled" if not matches else "below_identity_threshold"),
            )
            identity["identity_score"] = best_score
            identity["threshold_source"] = identification.get("threshold_source")
            identity["matches"] = matches
            pending_unknowns.append(identity)
            identities.append(identity)

    # Number only unknown speakers, in first-appearance order.  Known identities
    # do not consume a number, so a conversation starts naturally at 陌生人1.
    for index, identity in enumerate(pending_unknowns, start=1):
        identity["speaker_label"] = f"陌生人{index}"
    return identities


def _enrich_result(
    result: dict[str, Any], identities: list[dict[str, Any]]
) -> dict[str, Any]:
    by_speaker = {item["original_spk"]: item for item in identities}
    enhanced: list[dict[str, Any]] = []
    for raw in result.get("segments") or []:
        segment = dict(raw)
        original_spk = str(segment.get("spk", segment.get("speaker", "0")))
        identity = by_speaker.get(original_spk)
        if identity is None:
            # Defensive fallback for malformed worker results.  The label stays
            # honest instead of attaching another speaker's identity.
            identity = _unknown_identity(
                original_spk,
                "陌生人",
                audio_seconds=0.0,
                threshold=None,
                reason="missing_speaker_identity",
            )
        segment.update(
            {
                "original_spk": original_spk,
                "speaker_label": identity["speaker_label"],
                "speaker_id": identity["speaker_id"],
                "identity_status": identity["identity_status"],
                "identity_score": identity["identity_score"],
            }
        )
        enhanced.append(segment)

    # Keep the established ``segments`` field while enriching the same records;
    # ``display_segments`` is an explicit product-facing copy.
    result["segments"] = enhanced
    result["display_segments"] = [dict(item) for item in enhanced]
    result["speaker_identities"] = identities
    result["transcript_lines"] = [
        (
            f"[{_format_timestamp(int(item.get('start', 0)))}–"
            f"{_format_timestamp(int(item.get('end', item.get('start', 0))))}] "
            f"{item['speaker_label']}：{str(item.get('text', ''))}"
        )
        for item in enhanced
        if str(item.get("text", "")).strip()
    ]

    # sentence_info remains compatible but receives the product labels too.
    sentence_by_key = {
        (
            int(item.get("start", 0)),
            int(item.get("end", 0)),
            str(item.get("spk", "0")),
        ): item
        for item in enhanced
    }
    for sentence in result.get("sentence_info") or []:
        key = (
            int(sentence.get("start", 0)),
            int(sentence.get("end", 0)),
            str(sentence.get("spk", "0")),
        )
        matching = sentence_by_key.get(key)
        if matching:
            sentence.update(
                {
                    "speaker_label": matching["speaker_label"],
                    "speaker_id": matching["speaker_id"],
                    "identity_status": matching["identity_status"],
                    "identity_score": matching["identity_score"],
                }
            )
    return result


async def recognize_identified_audio(
    file: UploadFile,
    language: str | None = "zh-CN",
    *,
    num_speakers: int | None = None,
    identity_threshold: float | None = None,
) -> R:
    """Recognize, diarize, and bind file segments to enrolled identities."""

    _validate_request_options(language, None)
    if num_speakers is not None and not 1 <= num_speakers <= 20:
        raise HTTPException(
            status_code=422, detail="num_speakers must be between 1 and 20"
        )
    if identity_threshold is not None and (
        not math.isfinite(identity_threshold) or not -1 <= identity_threshold <= 1
    ):
        raise HTTPException(
            status_code=422, detail="identity_threshold must be finite and in [-1, 1]"
        )

    started = time.monotonic()
    try:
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
                duration_ms = int(
                    round(prepared.normalized.metadata.duration_seconds * 1000)
                )
                if is_silence(prepared.normalized.samples):
                    result = aggregate_recognition_result(
                        key=prepared.key,
                        duration_ms=duration_ms,
                        segments=[],
                        audio_metadata=metadata,
                        model_metadata=sherpa_onnx_model_service.health(),
                        warnings=["NO_SPEECH"],
                    )
                else:
                    response = await asyncio.to_thread(
                        sherpa_onnx_model_service.generate,
                        input=prepared.normalized.path,
                        key=prepared.key,
                        diarize=True,
                        num_speakers=num_speakers,
                        allow_partial=False,
                        timeout=ASR_REQUEST_TIMEOUT,
                    )
                    if len(response) != 1:
                        raise RuntimeError(
                            "worker contract violation: expected one result, "
                            f"got {len(response)}"
                        )
                    result = response[0]
                    result["audio_metadata"] = metadata

                result["request_id"] = prepared.request_id
                result.setdefault("model_metadata", {}).update(
                    {
                        "language_request": language or "zh-CN",
                        "diarization_requested": True,
                        "requested_num_speakers": num_speakers,
                        "speaker_identity_requested": True,
                        "identity_threshold_request": identity_threshold,
                    }
                )
                identities = await _resolve_speaker_identities(
                    segments=list(result.get("segments") or []),
                    samples=prepared.normalized.samples,
                    directory=Path(prepared.normalized.path).parent,
                    identity_threshold=identity_threshold,
                )
                _enrich_result(result, identities)
                logger.info(
                    "Identified recognition {} completed in {:.3f}s for {:.3f}s audio",
                    prepared.request_id,
                    time.monotonic() - started,
                    prepared.normalized.metadata.duration_seconds,
                )
                return R.ok([result])
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except AudioNormalizationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except VoiceprintStoreError as exc:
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


__all__ = [
    "MIN_EMBEDDING_SAMPLES",
    "recognize_identified_audio",
]
