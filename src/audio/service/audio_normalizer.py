"""Audio decoding, normalization, and lightweight speech-boundary helpers.

Every uploaded file passes through :func:`normalize_audio`, including WAV files.
The normalized artifact is always a mono, 16 kHz, PCM16 WAV and is the only file
that model code is allowed to consume.  FFmpeg is preferred because it supports
all advertised containers; a SoundFile fallback keeps ordinary WAV/FLAC inputs
usable in minimal CPU test environments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import math
import shutil
import subprocess
from typing import Any, Iterable


class AudioNormalizationError(ValueError):
    """Raised when an input cannot be decoded into a safe model waveform."""


@dataclass(frozen=True)
class AudioMetadata:
    sample_rate: int
    channels: int
    frames: int
    duration_seconds: float
    format: str
    subtype: str
    decoder: str
    peak: float
    rms: float
    source_sample_rate: int | None = None
    source_channels: int | None = None
    source_format: str | None = None
    source_subtype: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NormalizedAudio:
    path: str
    samples: Any
    sample_rate: int
    metadata: AudioMetadata


def _resample_linear(samples: Any, source_rate: int, target_rate: int) -> Any:
    """Deterministic dependency-light fallback resampler.

    Production paths normally use FFmpeg's resampler.  This fallback exists for
    WAV-only tests and installations where FFmpeg is deliberately absent.
    """

    import numpy as np

    if source_rate <= 0 or target_rate <= 0:
        raise AudioNormalizationError("sample rates must be positive")
    if source_rate == target_rate or len(samples) == 0:
        return np.asarray(samples, dtype=np.float32)

    output_length = max(1, int(round(len(samples) * target_rate / source_rate)))
    source_positions = np.arange(len(samples), dtype=np.float64)
    target_positions = np.linspace(0, len(samples) - 1, output_length, dtype=np.float64)
    return np.interp(target_positions, source_positions, samples).astype(np.float32)


def _soundfile_decode_and_write(
    input_path: Path,
    output_path: Path,
    target_sample_rate: int,
) -> str:
    import numpy as np
    import soundfile as sf

    try:
        audio, sample_rate = sf.read(
            str(input_path), dtype="float32", always_2d=True
        )
    except Exception as exc:  # pragma: no cover - backend-specific details
        raise AudioNormalizationError(f"audio decode failed: {exc}") from exc

    if audio.shape[0] == 0:
        raise AudioNormalizationError("audio contains no samples")
    if not np.isfinite(audio).all():
        raise AudioNormalizationError("audio contains NaN or infinite samples")

    # Mean downmix is deterministic and avoids silently selecting one channel.
    mono = audio.mean(axis=1, dtype=np.float32)
    mono = _resample_linear(mono, int(sample_rate), target_sample_rate)
    mono = np.clip(mono, -1.0, 1.0).astype(np.float32, copy=False)
    sf.write(str(output_path), mono, target_sample_rate, subtype="PCM_16")
    return "soundfile-linear-fallback"


def _ffmpeg_decode_and_write(
    input_path: Path,
    output_path: Path,
    target_sample_rate: int,
    timeout: float,
) -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg executable was not found")

    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-map_metadata",
        "-1",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(target_sample_rate),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        "-y",
        str(output_path),
    ]
    try:
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioNormalizationError(
            f"audio conversion exceeded {timeout:g} seconds"
        ) from exc

    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise AudioNormalizationError(
            f"ffmpeg could not decode the input: {detail[-1000:]}"
        )
    return "ffmpeg"


def normalize_audio(
    input_path: str | Path,
    output_path: str | Path,
    *,
    target_sample_rate: int = 16_000,
    ffmpeg_timeout: float = 120,
) -> NormalizedAudio:
    """Decode any supported input into a validated model-ready WAV.

    The function never writes over its input.  It verifies the produced file
    instead of trusting its extension, converts samples to finite float32, and
    records metadata used in API and benchmark artifacts.
    """

    import numpy as np
    import soundfile as sf

    source = Path(input_path).resolve()
    target = Path(output_path).resolve()
    if source == target:
        raise AudioNormalizationError("input and output paths must differ")
    if not source.is_file():
        raise AudioNormalizationError(f"input audio does not exist: {source}")
    if target_sample_rate <= 0:
        raise AudioNormalizationError("target_sample_rate must be positive")

    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        source_info = sf.info(str(source))
    except Exception:
        source_info = None
    try:
        decoder = _ffmpeg_decode_and_write(
            source, target, target_sample_rate, ffmpeg_timeout
        )
    except FileNotFoundError:
        decoder = _soundfile_decode_and_write(source, target, target_sample_rate)

    try:
        info = sf.info(str(target))
        audio, sample_rate = sf.read(
            str(target), dtype="float32", always_2d=True
        )
    except Exception as exc:
        raise AudioNormalizationError(
            f"normalized WAV validation failed: {exc}"
        ) from exc

    if int(sample_rate) != target_sample_rate:
        raise AudioNormalizationError(
            f"normalizer produced {sample_rate} Hz, expected {target_sample_rate} Hz"
        )
    if audio.shape[0] == 0:
        raise AudioNormalizationError("audio contains no samples")
    if not np.isfinite(audio).all():
        raise AudioNormalizationError("normalized audio contains NaN or infinity")

    # FFmpeg was explicitly asked for mono, but downmix defensively if a backend
    # returned more than one channel.
    mono = audio.mean(axis=1, dtype=np.float32)
    mono = np.clip(mono, -1.0, 1.0).astype(np.float32, copy=False)
    peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
    rms = float(math.sqrt(float(np.mean(np.square(mono, dtype=np.float64)))))
    metadata = AudioMetadata(
        sample_rate=target_sample_rate,
        channels=1,
        frames=int(len(mono)),
        duration_seconds=round(len(mono) / target_sample_rate, 6),
        format=str(info.format or "WAV"),
        subtype=str(info.subtype or "PCM_16"),
        decoder=decoder,
        peak=peak,
        rms=rms,
        source_sample_rate=(int(source_info.samplerate) if source_info else None),
        source_channels=(int(source_info.channels) if source_info else None),
        source_format=(str(source_info.format) if source_info else None),
        source_subtype=(str(source_info.subtype) if source_info else None),
    )
    return NormalizedAudio(
        path=str(target), samples=mono, sample_rate=target_sample_rate, metadata=metadata
    )


def is_silence(
    samples: Any,
    *,
    peak_threshold: float = 0.003,
    rms_threshold: float = 0.001,
) -> bool:
    """Return ``True`` for digital silence and uniformly tiny waveforms."""

    import numpy as np

    waveform = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(waveform) == 0:
        return True
    if not np.isfinite(waveform).all():
        raise AudioNormalizationError("audio contains NaN or infinite samples")
    peak = float(np.max(np.abs(waveform)))
    rms = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))
    return peak < peak_threshold and rms < rms_threshold


def detect_energy_speech_segments(
    samples: Any,
    sample_rate: int,
    *,
    frame_ms: int = 30,
    hop_ms: int = 10,
    absolute_rms_threshold: float = 0.0025,
    relative_peak_threshold: float = 0.08,
    min_speech_ms: int = 180,
    max_silence_ms: int = 300,
    pad_ms: int = 80,
) -> list[tuple[float, float]]:
    """Find speech-like boundaries from frame energy.

    This is a deterministic fallback for environments where the Silero model is
    unavailable.  The returned boundaries are measured from the actual waveform;
    they are never inferred from recognized text.
    """

    import numpy as np

    waveform = np.asarray(samples, dtype=np.float32).reshape(-1)
    if sample_rate <= 0:
        raise AudioNormalizationError("sample_rate must be positive")
    if len(waveform) == 0 or is_silence(waveform):
        return []
    if not np.isfinite(waveform).all():
        raise AudioNormalizationError("audio contains NaN or infinite samples")

    frame = max(1, int(sample_rate * frame_ms / 1000))
    hop = max(1, int(sample_rate * hop_ms / 1000))
    starts = list(range(0, len(waveform), hop))
    energies = np.empty(len(starts), dtype=np.float32)
    for index, start in enumerate(starts):
        chunk = waveform[start : min(start + frame, len(waveform))]
        energies[index] = float(
            np.sqrt(np.mean(np.square(chunk, dtype=np.float64)))
        )

    peak_energy = float(np.max(energies))
    threshold = max(absolute_rms_threshold, peak_energy * relative_peak_threshold)
    voiced = energies >= threshold
    if not bool(np.any(voiced)):
        return []

    max_gap_frames = max(0, int(round(max_silence_ms / hop_ms)))
    min_frames = max(1, int(math.ceil(min_speech_ms / hop_ms)))
    raw: list[tuple[int, int]] = []
    index = 0
    while index < len(voiced):
        if not voiced[index]:
            index += 1
            continue
        begin = index
        last_voiced = index
        index += 1
        while index < len(voiced):
            if voiced[index]:
                last_voiced = index
            elif index - last_voiced > max_gap_frames:
                break
            index += 1
        if last_voiced - begin + 1 >= min_frames:
            raw.append((starts[begin], min(len(waveform), starts[last_voiced] + frame)))

    if not raw:
        return []

    pad = int(sample_rate * pad_ms / 1000)
    padded: list[tuple[int, int]] = []
    for begin, end in raw:
        begin = max(0, begin - pad)
        end = min(len(waveform), end + pad)
        if padded and begin <= padded[-1][1]:
            padded[-1] = (padded[-1][0], max(padded[-1][1], end))
        else:
            padded.append((begin, end))
    return [(begin / sample_rate, end / sample_rate) for begin, end in padded]


__all__ = [
    "AudioMetadata",
    "AudioNormalizationError",
    "NormalizedAudio",
    "detect_energy_speech_segments",
    "is_silence",
    "normalize_audio",
]
