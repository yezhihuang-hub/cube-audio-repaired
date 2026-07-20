"""Compatibility facade for the former extension-specific converters.

All formats now use the same validated normalization path.  New code should call
``audio_normalizer.normalize_audio`` directly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import os
from typing import Optional

from loguru import logger

from .audio_normalizer import AudioNormalizationError, normalize_audio


SUPPORTED_FORMATS = {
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


class AudioConverter(ABC):
    @abstractmethod
    def convert(self, input_path: str, output_path: str) -> bool:
        raise NotImplementedError

    @classmethod
    def get_converter(cls, extension: str) -> Optional["AudioConverter"]:
        return FFMpegConverter() if cls.is_supported_format(extension) else None

    @staticmethod
    def is_supported_format(extension: str) -> bool:
        return extension.lower() in SUPPORTED_FORMATS


class FFMpegConverter(AudioConverter):
    def convert(self, input_path: str, output_path: str) -> bool:
        try:
            normalize_audio(
                input_path,
                output_path,
                target_sample_rate=16_000,
                ffmpeg_timeout=float(os.environ.get("FFMPEG_TIMEOUT", "600")),
            )
            return True
        except AudioNormalizationError as exc:
            logger.error("Audio conversion failed: {}", exc)
            return False


class MP3Converter(FFMpegConverter):
    pass


class M4AConverter(FFMpegConverter):
    pass


class WMAConverter(FFMpegConverter):
    pass


__all__ = [
    "AudioConverter",
    "FFMpegConverter",
    "M4AConverter",
    "MP3Converter",
    "SUPPORTED_FORMATS",
    "WMAConverter",
]
