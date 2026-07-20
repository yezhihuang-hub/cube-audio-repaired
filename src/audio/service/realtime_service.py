"""Realtime microphone session orchestration for PCM16 WebSocket clients.

The acoustic models are offline models.  "Realtime" here means that the server
detects utterance boundaries while audio is arriving and submits each completed
turn immediately; stopping the session is not what triggers transcription.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import tempfile
from typing import Any, Awaitable, Callable, Iterable
from uuid import uuid4

import numpy as np
import soundfile as sf

from audio.service.asr.sherpa_onnx_model_service import (
    sherpa_onnx_model_service,
)
from audio.service.voiceprint_service import (
    VoiceprintStoreError,
    cosine_similarity,
    normalize_embedding,
    voiceprint_service,
)


EventSender = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass(frozen=True)
class RealtimeConfig:
    sample_rate: int = 16_000
    frame_ms: int = 20
    speech_rms_threshold: float = 0.004
    speech_start_ms: int = 40
    silence_ms: int = 600
    pre_roll_ms: int = 240
    post_roll_ms: int = 160
    min_speech_ms: int = 400
    max_speech_seconds: float = 12.0
    unknown_threshold: float = 0.55
    identity_threshold: float | None = None
    max_chunk_bytes: int = 1024 * 1024
    max_session_seconds: float = 2 * 60 * 60
    queue_size: int = 8

    def __post_init__(self) -> None:
        if self.sample_rate != 16_000:
            raise ValueError("sample_rate must be 16000")
        if not -1 <= self.unknown_threshold <= 1:
            raise ValueError("unknown_threshold must be in [-1, 1]")
        if self.identity_threshold is not None and not -1 <= self.identity_threshold <= 1:
            raise ValueError("identity_threshold must be in [-1, 1]")
        if self.max_speech_seconds <= 0:
            raise ValueError("max_speech_seconds must be positive")


@dataclass(frozen=True)
class Utterance:
    sequence: int
    samples: np.ndarray
    start_sample: int
    end_sample: int
    forced_boundary: bool = False


class UnknownSpeakerClusterer:
    """Session-local online centroid clustering for non-enrolled speakers."""

    def __init__(self, threshold: float = 0.55):
        if not -1 <= threshold <= 1:
            raise ValueError("unknown speaker threshold must be in [-1, 1]")
        self.threshold = float(threshold)
        self._clusters: list[dict[str, Any]] = []

    @property
    def count(self) -> int:
        return len(self._clusters)

    def assign(self, embedding: Iterable[float]) -> tuple[str, float | None]:
        vector = normalize_embedding(embedding)
        best_index: int | None = None
        best_score = -math.inf
        for index, cluster in enumerate(self._clusters):
            if cluster.get("centroid") is None:
                continue
            try:
                score = cosine_similarity(cluster["centroid"], vector)
            except VoiceprintStoreError:
                continue
            if score > best_score:
                best_index, best_score = index, score

        if best_index is not None and best_score >= self.threshold:
            cluster = self._clusters[best_index]
            count = int(cluster["count"])
            cluster["centroid"] = normalize_embedding(
                [
                    (old * count + new) / (count + 1)
                    for old, new in zip(cluster["centroid"], vector)
                ]
            )
            cluster["count"] = count + 1
            return str(cluster["label"]), float(best_score)

        label = f"陌生人{len(self._clusters) + 1}"
        self._clusters.append({"label": label, "centroid": vector, "count": 1})
        return label, None

    def reserve_unresolved(self) -> str:
        """Reserve an honest label when a turn cannot yield an embedding.

        The label is intentionally not merged later: without a usable vector,
        claiming that it is the same unknown person would be fabricated data.
        """

        label = f"陌生人{len(self._clusters) + 1}"
        self._clusters.append(
            {"label": label, "centroid": None, "count": 0, "unresolved": True}
        )
        return label


class SpeakerIdentityResolver:
    """Resolve an embedding against enrollment, then unknown-session clusters."""

    def __init__(
        self,
        *,
        voiceprints: Any = voiceprint_service,
        identity_threshold: float | None = None,
        unknown_threshold: float = 0.55,
    ):
        self.voiceprints = voiceprints
        self.identity_threshold = identity_threshold
        self.unknowns = UnknownSpeakerClusterer(unknown_threshold)

    async def resolve(self, embedding: Iterable[float]) -> dict[str, Any]:
        result = await asyncio.to_thread(
            self.voiceprints.identify,
            embedding,
            top_k=5,
            threshold=self.identity_threshold,
        )
        matches = result.get("matches") or []
        best_score = float(matches[0]["score"]) if matches else None
        if result.get("accepted") and result.get("identified_speaker_id"):
            speaker_id = str(result["identified_speaker_id"])
            return {
                "speaker_label": speaker_id,
                "speaker_id": speaker_id,
                "identity_status": "enrolled",
                "identity_score": best_score,
            }

        label, cluster_score = self.unknowns.assign(embedding)
        return {
            "speaker_label": label,
            "speaker_id": None,
            "identity_status": "unknown",
            # The enrollment score is the useful confidence exposed to users;
            # when no enrollment exists, expose the repeat-cluster similarity.
            "identity_score": best_score if best_score is not None else cluster_score,
        }

    def unresolved(self, reason: str) -> dict[str, Any]:
        return {
            "speaker_label": self.unknowns.reserve_unresolved(),
            "speaker_id": None,
            "identity_status": "unknown",
            "identity_score": None,
            "identity_reason": reason,
        }


class RealtimeSession:
    """Incremental VAD, bounded processing queue, and model result streaming."""

    def __init__(
        self,
        send_event: EventSender,
        *,
        config: RealtimeConfig | None = None,
        model_service: Any = sherpa_onnx_model_service,
        voiceprints: Any = voiceprint_service,
    ):
        self.send_event = send_event
        self.config = config or RealtimeConfig()
        self.model_service = model_service
        self.identity = SpeakerIdentityResolver(
            voiceprints=voiceprints,
            identity_threshold=self.config.identity_threshold,
            unknown_threshold=self.config.unknown_threshold,
        )
        self.session_id = uuid4().hex
        self._queue: asyncio.Queue[Utterance | None] = asyncio.Queue(
            maxsize=self.config.queue_size
        )
        self._worker_task: asyncio.Task[None] | None = None
        self._temporary: tempfile.TemporaryDirectory[str] | None = None
        self._closed = False
        self._pending = np.empty(0, dtype=np.float32)
        self._processed_samples = 0
        self._received_samples = 0
        self._pre_roll: deque[tuple[int, np.ndarray]] = deque(
            maxlen=max(1, self.config.pre_roll_ms // self.config.frame_ms)
        )
        self._speech_frames: list[np.ndarray] = []
        self._speech_start_sample: int | None = None
        self._last_voiced_end: int | None = None
        self._voiced_frames = 0
        self._voiced_run = 0
        self._silence_frames = 0
        self._noise_rms = 0.001
        self._sequence = 0
        self._submitted = 0
        self._completed = 0
        self._dropped = 0

    @property
    def is_speaking(self) -> bool:
        return self._speech_start_sample is not None

    async def start(self) -> None:
        if self._worker_task is not None:
            return
        self._temporary = tempfile.TemporaryDirectory(prefix="cube-realtime-")
        self._worker_task = asyncio.create_task(
            self._processing_loop(), name=f"realtime-{self.session_id}"
        )
        await self.send_event(
            {
                "type": "ready",
                "session_id": self.session_id,
                "sample_rate": self.config.sample_rate,
                "format": "pcm_s16le",
                "channels": 1,
            }
        )

    async def feed_pcm16(self, payload: bytes) -> None:
        if self._closed:
            raise RuntimeError("realtime session is closed")
        if not payload:
            return
        if len(payload) > self.config.max_chunk_bytes:
            raise ValueError(
                f"audio chunk exceeds {self.config.max_chunk_bytes} byte limit"
            )
        if len(payload) % 2:
            raise ValueError("PCM16 audio payload must contain an even number of bytes")
        incoming = (
            np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
        )
        if (
            self._received_samples + len(incoming)
            > self.config.max_session_seconds * self.config.sample_rate
        ):
            raise ValueError("realtime session exceeds configured duration limit")
        self._received_samples += len(incoming)
        self._pending = np.concatenate((self._pending, incoming))
        frame_samples = self.config.sample_rate * self.config.frame_ms // 1000
        while len(self._pending) >= frame_samples:
            frame = self._pending[:frame_samples]
            self._pending = self._pending[frame_samples:]
            await self._consume_frame(frame)

    def _is_voiced(self, frame: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
        threshold = max(self.config.speech_rms_threshold, self._noise_rms * 3.0)
        voiced = rms >= threshold
        if not self.is_speaking and not voiced:
            self._noise_rms = 0.97 * self._noise_rms + 0.03 * rms
        return voiced

    async def _consume_frame(self, frame: np.ndarray) -> None:
        start = self._processed_samples
        end = start + len(frame)
        self._processed_samples = end
        voiced = self._is_voiced(frame)

        if not self.is_speaking:
            self._pre_roll.append((start, frame.copy()))
            self._voiced_run = self._voiced_run + 1 if voiced else 0
            required = max(1, self.config.speech_start_ms // self.config.frame_ms)
            if self._voiced_run < required:
                return
            self._speech_start_sample = self._pre_roll[0][0]
            self._speech_frames = [item[1] for item in self._pre_roll]
            self._last_voiced_end = end
            self._voiced_frames = self._voiced_run
            self._silence_frames = 0
            self._pre_roll.clear()
            await self.send_event(
                {
                    "type": "speech_start",
                    "session_id": self.session_id,
                    "start_ms": self._ms(self._speech_start_sample),
                }
            )
            return

        self._speech_frames.append(frame.copy())
        if voiced:
            self._last_voiced_end = end
            self._voiced_frames += 1
            self._silence_frames = 0
        else:
            self._silence_frames += 1

        assert self._speech_start_sample is not None
        duration = (end - self._speech_start_sample) / self.config.sample_rate
        if duration >= self.config.max_speech_seconds:
            await self._finalize_utterance(end, forced=True)
            return
        silence_needed = max(1, self.config.silence_ms // self.config.frame_ms)
        if self._silence_frames >= silence_needed:
            post_roll = self.config.sample_rate * self.config.post_roll_ms // 1000
            useful_end = min(end, (self._last_voiced_end or end) + post_roll)
            await self._finalize_utterance(useful_end, forced=False)

    async def _finalize_utterance(self, end_sample: int, *, forced: bool) -> None:
        if self._speech_start_sample is None or not self._speech_frames:
            self._reset_detector()
            return
        waveform = np.concatenate(self._speech_frames)
        available_end = self._speech_start_sample + len(waveform)
        end_sample = max(self._speech_start_sample, min(end_sample, available_end))
        waveform = waveform[: end_sample - self._speech_start_sample]
        voiced_ms = self._voiced_frames * self.config.frame_ms
        if voiced_ms >= self.config.min_speech_ms and len(waveform):
            self._sequence += 1
            utterance = Utterance(
                sequence=self._sequence,
                samples=waveform.astype(np.float32, copy=False),
                start_sample=self._speech_start_sample,
                end_sample=end_sample,
                forced_boundary=forced,
            )
            try:
                self._queue.put_nowait(utterance)
                self._submitted += 1
            except asyncio.QueueFull:
                self._dropped += 1
                await self.send_event(
                    {
                        "type": "error",
                        "session_id": self.session_id,
                        "code": "PROCESSING_BACKLOG",
                        "message": "实时处理队列已满，本段音频已丢弃",
                        "recoverable": True,
                    }
                )
        self._reset_detector()

    def _reset_detector(self) -> None:
        self._speech_frames = []
        self._speech_start_sample = None
        self._last_voiced_end = None
        self._voiced_frames = 0
        self._voiced_run = 0
        self._silence_frames = 0
        self._pre_roll.clear()

    async def _processing_loop(self) -> None:
        while True:
            utterance = await self._queue.get()
            try:
                if utterance is None:
                    return
                await self._process_utterance(utterance)
            finally:
                self._queue.task_done()

    async def _process_utterance(self, utterance: Utterance) -> None:
        await self.send_event(
            {
                "type": "processing",
                "session_id": self.session_id,
                "sequence": utterance.sequence,
                "start_ms": self._ms(utterance.start_sample),
                "end_ms": self._ms(utterance.end_sample),
            }
        )
        assert self._temporary is not None
        wav_path = Path(self._temporary.name) / f"turn-{utterance.sequence:06d}.wav"
        try:
            await asyncio.to_thread(
                sf.write,
                str(wav_path),
                utterance.samples,
                self.config.sample_rate,
                subtype="PCM_16",
            )
            response = await asyncio.to_thread(
                self.model_service.generate,
                input=str(wav_path),
                key=f"realtime-{self.session_id}-{utterance.sequence}",
                diarize=False,
                allow_partial=False,
            )
            if len(response) != 1:
                raise RuntimeError(
                    f"worker contract violation: expected one result, got {len(response)}"
                )
            recognition = response[0]
            text = str(recognition.get("text") or "").strip()
            if not text:
                text = "".join(
                    str(item.get("text") or "")
                    for item in recognition.get("segments") or []
                    if item.get("status", "ok") == "ok"
                ).strip()
            try:
                # The speaker worker requires at least 0.5 s.  Keep ASR on the
                # exact turn, then zero-pad only the speaker copy when a short
                # but otherwise valid final utterance is flushed by the user.
                if len(utterance.samples) < self.config.sample_rate // 2:
                    speaker_samples = np.pad(
                        utterance.samples,
                        (0, self.config.sample_rate // 2 - len(utterance.samples)),
                    )
                    await asyncio.to_thread(
                        sf.write,
                        str(wav_path),
                        speaker_samples,
                        self.config.sample_rate,
                        subtype="PCM_16",
                    )
                extracted = await asyncio.to_thread(
                    self.model_service.extract_embedding, str(wav_path)
                )
                identity = await self.identity.resolve(extracted["embedding"])
            except Exception as identity_exc:
                # Recognition remains useful even when a very short/noisy turn
                # cannot be embedded.  Do not turn that into a lost transcript.
                identity = self.identity.unresolved("speaker_embedding_unavailable")
                identity["identity_warning"] = str(identity_exc)
            event = {
                "type": "segment",
                "session_id": self.session_id,
                "sequence": utterance.sequence,
                "start_ms": self._ms(utterance.start_sample),
                "end_ms": self._ms(utterance.end_sample),
                "text": text,
                "forced_boundary": utterance.forced_boundary,
                **identity,
            }
            await self.send_event(event)
            self._completed += 1
        except Exception as exc:
            await self.send_event(
                {
                    "type": "error",
                    "session_id": self.session_id,
                    "code": "SEGMENT_PROCESSING_FAILED",
                    "message": f"第 {utterance.sequence} 段处理失败: {exc}",
                    "sequence": utterance.sequence,
                    "recoverable": True,
                }
            )
        finally:
            try:
                wav_path.unlink(missing_ok=True)
            except OSError:
                pass

    async def stop(self, *, emit_summary: bool = True, flush: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        if flush:
            if len(self._pending):
                if self.is_speaking:
                    self._speech_frames.append(self._pending.copy())
                    self._processed_samples += len(self._pending)
                    self._last_voiced_end = self._processed_samples
                self._pending = np.empty(0, dtype=np.float32)
            if self.is_speaking:
                await self._finalize_utterance(
                    self._processed_samples, forced=False
                )
        else:
            self._pending = np.empty(0, dtype=np.float32)
            self._reset_detector()
            # Discard work not yet started, but let any active to_thread call
            # finish before the temporary directory is removed.
            while True:
                try:
                    queued = self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                else:
                    self._queue.task_done()
                    if queued is not None:
                        self._dropped += 1

        if self._worker_task is not None:
            await self._queue.put(None)
            await self._queue.join()
            await self._worker_task
        if emit_summary:
            await self.send_event(
                {
                    "type": "session_summary",
                    "session_id": self.session_id,
                    "duration_ms": self._ms(self._received_samples),
                    "segments_submitted": self._submitted,
                    "segments_completed": self._completed,
                    "segments_dropped": self._dropped,
                    "unknown_speakers": self.identity.unknowns.count,
                }
            )
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None

    def _ms(self, samples: int) -> int:
        return int(round(samples * 1000 / self.config.sample_rate))


__all__ = [
    "RealtimeConfig",
    "RealtimeSession",
    "SpeakerIdentityResolver",
    "UnknownSpeakerClusterer",
    "Utterance",
]
