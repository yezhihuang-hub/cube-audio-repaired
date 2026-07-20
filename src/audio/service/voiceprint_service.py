"""Persistent speaker enrollment, verification, and identification services."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Any, Iterable, Mapping

if TYPE_CHECKING:
    from fastapi import UploadFile


DEFAULT_VERIFICATION_THRESHOLD = float(
    os.environ.get("VOICEPRINT_VERIFICATION_THRESHOLD", "0.60")
)


class VoiceprintStoreError(ValueError):
    pass


def normalize_embedding(values: Iterable[float]) -> list[float]:
    vector = [float(value) for value in values]
    if not vector:
        raise VoiceprintStoreError("embedding must not be empty")
    if not all(math.isfinite(value) for value in vector):
        raise VoiceprintStoreError("embedding contains NaN or infinity")
    norm = math.sqrt(sum(value * value for value in vector))
    if norm <= 0:
        raise VoiceprintStoreError("embedding norm must be positive")
    return [value / norm for value in vector]


def cosine_similarity(left: Iterable[float], right: Iterable[float]) -> float:
    a = normalize_embedding(left)
    b = normalize_embedding(right)
    if len(a) != len(b):
        raise VoiceprintStoreError(
            f"embedding dimension mismatch: {len(a)} != {len(b)}"
        )
    return float(sum(x * y for x, y in zip(a, b)))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_speaker_id(speaker_id: str) -> str:
    value = speaker_id.strip()
    if not value:
        raise VoiceprintStoreError("speaker_id must not be empty")
    if len(value) > 128:
        raise VoiceprintStoreError("speaker_id must be at most 128 characters")
    if any(ord(char) < 32 for char in value):
        raise VoiceprintStoreError("speaker_id contains control characters")
    return value


class VoiceprintService:
    """A small atomic JSON enrollment store around normalized model embeddings."""

    def __init__(self, store_path: str | Path | None = None):
        self.store_path = Path(
            store_path
            or os.environ.get("VOICEPRINT_STORE_PATH", "./data/voiceprints.json")
        ).resolve()
        self._lock = threading.RLock()

    @staticmethod
    def _empty_store() -> dict[str, Any]:
        return {"version": 1, "speakers": {}}

    def _load_unlocked(self) -> dict[str, Any]:
        if not self.store_path.is_file():
            return self._empty_store()
        try:
            data = json.loads(self.store_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise VoiceprintStoreError(
                f"cannot read voiceprint store {self.store_path}: {exc}"
            ) from exc
        if data.get("version") != 1 or not isinstance(data.get("speakers"), dict):
            raise VoiceprintStoreError("unsupported or corrupt voiceprint store")
        return data

    def _save_unlocked(self, data: Mapping[str, Any]) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.store_path.with_name(
            f".{self.store_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        temporary.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(temporary, self.store_path)

    def enroll(
        self,
        speaker_id: str,
        embedding: Iterable[float],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        speaker_id = _validate_speaker_id(speaker_id)
        vector = normalize_embedding(embedding)
        now = _utc_now()
        with self._lock:
            data = self._load_unlocked()
            current = data["speakers"].get(speaker_id)
            if current is None:
                centroid = vector
                sample_count = 1
                created_at = now
            else:
                previous = normalize_embedding(current["embedding"])
                if len(previous) != len(vector):
                    raise VoiceprintStoreError(
                        f"stored embedding dimension {len(previous)} does not match {len(vector)}"
                    )
                previous_count = int(current.get("sample_count", 1))
                centroid = normalize_embedding(
                    [
                        (previous[index] * previous_count + vector[index])
                        / (previous_count + 1)
                        for index in range(len(vector))
                    ]
                )
                sample_count = previous_count + 1
                created_at = str(current.get("created_at") or now)
            record = {
                "speaker_id": speaker_id,
                "embedding": centroid,
                "dimension": len(centroid),
                "sample_count": sample_count,
                "created_at": created_at,
                "updated_at": now,
                "metadata": dict(metadata or {}),
            }
            data["speakers"][speaker_id] = record
            self._save_unlocked(data)
            return self._public_record(record)

    @staticmethod
    def _public_record(record: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "speaker_id": record["speaker_id"],
            "dimension": int(record["dimension"]),
            "sample_count": int(record["sample_count"]),
            "created_at": record["created_at"],
            "updated_at": record["updated_at"],
            "metadata": deepcopy(record.get("metadata", {})),
        }

    def get(self, speaker_id: str) -> dict[str, Any]:
        speaker_id = _validate_speaker_id(speaker_id)
        with self._lock:
            record = self._load_unlocked()["speakers"].get(speaker_id)
            if record is None:
                raise KeyError(speaker_id)
            return deepcopy(record)

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            records = self._load_unlocked()["speakers"].values()
            return sorted(
                (self._public_record(record) for record in records),
                key=lambda item: item["speaker_id"],
            )

    def delete(self, speaker_id: str) -> bool:
        speaker_id = _validate_speaker_id(speaker_id)
        with self._lock:
            data = self._load_unlocked()
            if speaker_id not in data["speakers"]:
                return False
            del data["speakers"][speaker_id]
            self._save_unlocked(data)
            return True

    def verify(
        self,
        speaker_id: str,
        embedding: Iterable[float],
        *,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        record = self.get(speaker_id)
        score = cosine_similarity(record["embedding"], embedding)
        effective = DEFAULT_VERIFICATION_THRESHOLD if threshold is None else float(threshold)
        if not -1 <= effective <= 1:
            raise VoiceprintStoreError("verification threshold must be in [-1, 1]")
        return {
            "speaker_id": speaker_id,
            "score": score,
            "threshold": effective,
            "verified": score >= effective,
            "threshold_source": (
                "request" if threshold is not None else "deployment_default_unvalidated"
            ),
            "sample_count": int(record.get("sample_count", 1)),
        }

    def identify(
        self,
        embedding: Iterable[float],
        *,
        top_k: int = 5,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        if top_k < 1 or top_k > 100:
            raise VoiceprintStoreError("top_k must be between 1 and 100")
        query = normalize_embedding(embedding)
        effective = DEFAULT_VERIFICATION_THRESHOLD if threshold is None else float(threshold)
        if not -1 <= effective <= 1:
            raise VoiceprintStoreError("identification threshold must be in [-1, 1]")
        with self._lock:
            records = list(self._load_unlocked()["speakers"].values())
        matches = [
            {
                "speaker_id": record["speaker_id"],
                "score": cosine_similarity(record["embedding"], query),
                "sample_count": int(record.get("sample_count", 1)),
            }
            for record in records
        ]
        matches.sort(key=lambda item: (-item["score"], item["speaker_id"]))
        matches = matches[:top_k]
        accepted = matches[0] if matches and matches[0]["score"] >= effective else None
        return {
            "identified_speaker_id": accepted["speaker_id"] if accepted else None,
            "accepted": accepted is not None,
            "threshold": effective,
            "threshold_source": (
                "request" if threshold is not None else "deployment_default_unvalidated"
            ),
            "matches": matches,
        }

    async def embedding_from_upload(self, upload: "UploadFile") -> dict[str, Any]:
        from audio.service.asr.sherpa_onnx_model_service import (
            sherpa_onnx_model_service,
        )
        from audio.service.asr_service import normalized_upload

        async with normalized_upload(upload) as prepared:
            result = await asyncio.to_thread(
                sherpa_onnx_model_service.extract_embedding,
                prepared.normalized.path,
            )
            result["audio_metadata"] = prepared.normalized.metadata.to_dict()
            result["key"] = prepared.key
            return result


voiceprint_service = VoiceprintService()


__all__ = [
    "DEFAULT_VERIFICATION_THRESHOLD",
    "VoiceprintService",
    "VoiceprintStoreError",
    "cosine_similarity",
    "normalize_embedding",
    "voiceprint_service",
]
