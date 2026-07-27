from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AIOSLegacySentenceInfo(BaseModel):
    """Original AIOS sentence contract exposed by ``/v1/recognition``.

    The recognition pipeline intentionally keeps richer internal segment
    metadata.  FastAPI validates the endpoint response through this model so
    those implementation details cannot leak into the legacy AIOS contract.
    """

    model_config = ConfigDict(extra="ignore")

    text: str = ""
    start: int
    end: int
    spk: int = 0


class AIOSLegacyAudioData(BaseModel):
    """Original AIOS audio document contract."""

    model_config = ConfigDict(extra="ignore")

    key: str
    text: str = ""
    start: int = 0
    end: int = 0
    sentence_info: list[AIOSLegacySentenceInfo] = Field(default_factory=list)


class SentenceInfo(BaseModel):
    model_config = ConfigDict(extra="allow")

    text: str = ""
    start: int
    end: int
    spk: str = "0"
    status: str = "ok"
    error: str | None = None


class AudioData(BaseModel):
    """One logical audio document, regardless of source duration."""

    model_config = ConfigDict(extra="allow")

    key: str
    request_id: str | None = None
    text: str = ""
    start: int = 0
    end: int = 0
    timestamp: list[list[int]] = Field(default_factory=list)
    sentence_info: list[SentenceInfo] = Field(default_factory=list)
    segments: list[SentenceInfo] = Field(default_factory=list)
    partial: bool = False
    warnings: list[str] = Field(default_factory=list)
    no_speech: bool = False
    audio_metadata: dict[str, Any] = Field(default_factory=dict)
    model_metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def keep_compatibility_fields_consistent(self) -> "AudioData":
        if not self.segments and self.sentence_info:
            self.segments = list(self.sentence_info)
        elif not self.sentence_info and self.segments:
            self.sentence_info = list(self.segments)
        if self.timestamp:
            self.start = min(self.start, self.timestamp[0][0])
            self.end = max(self.end, self.timestamp[-1][1])
        return self


__all__ = [
    "AIOSLegacyAudioData",
    "AIOSLegacySentenceInfo",
    "AudioData",
    "SentenceInfo",
]
