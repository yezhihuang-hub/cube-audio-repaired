#!/usr/bin/env python3
"""Prepare official AliMeeting far-field TextGrid labels as standard RTTM.

The official Eval archive names a label ``Rxxxx_Mxxxx.TextGrid`` but names the
matching array recording ``Rxxxx_Mxxxx_MSxxx.wav``. This tool performs a
strict one-to-one prefix match and uses the complete WAV stem as the RTTM
recording id. Its conversion mirrors AliMeeting's official
``speaker/local/make_textgrid_rttm.py`` without adding that script's extra
``textgrid`` and unused ``tqdm`` dependencies.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any


ITEM_RE = re.compile(r"^item \[(\d+)\]:$")
INTERVAL_RE = re.compile(r"^intervals \[(\d+)\]:$")


@dataclass(frozen=True)
class LabelSegment:
    recording_id: str
    speaker: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def _praat_string(raw: str, *, path: Path, line_number: int) -> str:
    value = raw.strip()
    if len(value) < 2 or not value.startswith('"') or not value.endswith('"'):
        raise ValueError(f"Malformed Praat string at {path}:{line_number}: {raw!r}")
    return value[1:-1].replace('""', '"')


def parse_textgrid(path: Path, recording_id: str) -> list[LabelSegment]:
    """Parse the long-text Praat form used by the official AliMeeting archive."""

    segments: list[LabelSegment] = []
    tier_speaker: str | None = None
    tier_count = 0
    interval: dict[str, Any] | None = None

    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), 1
    ):
        stripped = line.strip()
        if ITEM_RE.fullmatch(stripped):
            if interval is not None:
                raise ValueError(f"Incomplete interval before {path}:{line_number}")
            tier_speaker = None
            continue
        if stripped.startswith("name = "):
            if tier_speaker is not None:
                raise ValueError(f"Duplicate tier name at {path}:{line_number}")
            _praat_string(
                stripped.split("=", 1)[1], path=path, line_number=line_number
            )
            tier_count += 1
            tier_speaker = str(tier_count)
            continue
        if INTERVAL_RE.fullmatch(stripped):
            if interval is not None:
                raise ValueError(f"Incomplete interval before {path}:{line_number}")
            if tier_speaker is None:
                raise ValueError(f"Interval outside a named tier at {path}:{line_number}")
            interval = {"speaker": tier_speaker, "line": line_number}
            continue
        if interval is None:
            continue
        if stripped.startswith("xmin = "):
            interval["start"] = float(stripped.split("=", 1)[1].strip())
        elif stripped.startswith("xmax = "):
            interval["end"] = float(stripped.split("=", 1)[1].strip())
        elif stripped.startswith("text = "):
            mark = _praat_string(
                stripped.split("=", 1)[1], path=path, line_number=line_number
            )
            missing = {"start", "end", "speaker"} - interval.keys()
            if missing:
                raise ValueError(
                    f"Interval starting at {path}:{interval['line']} lacks {sorted(missing)}"
                )
            if mark.strip():
                start = round(float(interval["start"]), 2)
                end = round(float(interval["end"]), 2)
                if end <= start:
                    raise ValueError(
                        f"Non-positive rounded interval at {path}:{interval['line']}"
                    )
                segments.append(
                    LabelSegment(recording_id, str(interval["speaker"]), start, end)
                )
            interval = None

    if interval is not None:
        raise ValueError(f"Incomplete final interval in {path}")
    if tier_count == 0 or not segments:
        raise ValueError(f"No labeled speech intervals found in {path}")
    segments.sort(key=lambda segment: segment.start)
    return segments


def rttm_text(segments: list[LabelSegment]) -> str:
    return "".join(
        "SPEAKER {:s} 1 {:.2f} {:.2f} <NA> <NA> {:s} <NA> <NA>\n".format(
            segment.recording_id,
            segment.start,
            segment.duration,
            segment.speaker,
        )
        for segment in segments
    )


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(far_root: Path, output_dir: Path, *, expected_recordings: int) -> dict[str, Any]:
    far_root = Path(far_root).resolve()
    output_dir = Path(output_dir).resolve()
    audio_dir = far_root / "audio_dir"
    textgrid_dir = far_root / "textgrid_dir"
    if not audio_dir.is_dir() or not textgrid_dir.is_dir():
        raise ValueError(
            f"Expected audio_dir and textgrid_dir under AliMeeting far root: {far_root}"
        )
    textgrids = sorted(textgrid_dir.glob("*.TextGrid"))
    if expected_recordings and len(textgrids) != expected_recordings:
        raise ValueError(
            f"Expected {expected_recordings} TextGrid files, found {len(textgrids)}"
        )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory must be empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    import soundfile as sf  # type: ignore

    meetings: list[dict[str, Any]] = []
    matched_audio: set[Path] = set()
    for textgrid_path in textgrids:
        candidates = sorted(audio_dir.glob(f"{textgrid_path.stem}_*.wav"))
        exact = audio_dir / f"{textgrid_path.stem}.wav"
        if exact.is_file():
            candidates.append(exact)
        candidates = sorted({candidate.resolve() for candidate in candidates})
        if len(candidates) != 1:
            raise ValueError(
                f"Expected exactly one far WAV for {textgrid_path.name}, found {candidates}"
            )
        audio_path = candidates[0]
        if audio_path in matched_audio:
            raise ValueError(f"Far WAV matched more than once: {audio_path}")
        matched_audio.add(audio_path)

        segments = parse_textgrid(textgrid_path, audio_path.stem)
        output_path = output_dir / f"{audio_path.stem}.rttm"
        output_path.write_text(rttm_text(segments), encoding="utf-8")
        info = sf.info(str(audio_path))
        speakers = sorted({segment.speaker for segment in segments}, key=int)
        meetings.append(
            {
                "recording_id": audio_path.stem,
                "audio_path": str(audio_path),
                "textgrid_path": str(textgrid_path.resolve()),
                "rttm_path": str(output_path),
                "audio_seconds": float(info.frames) / float(info.samplerate),
                "sample_rate": int(info.samplerate),
                "channels": int(info.channels),
                "reference_speakers": len(speakers),
                "reference_segments": len(segments),
                "reference_speaker_seconds": sum(
                    segment.duration for segment in segments
                ),
                "textgrid_sha256": file_sha256(textgrid_path),
                "rttm_sha256": file_sha256(output_path),
            }
        )

    all_wavs = {path.resolve() for path in audio_dir.glob("*.wav")}
    if matched_audio != all_wavs:
        raise ValueError(
            "Not every far WAV had exactly one TextGrid match; unmatched="
            f"{sorted(str(path) for path in all_wavs - matched_audio)}"
        )
    manifest = {
        "dataset": "AliMeeting official Eval far-field",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "far_root": str(far_root),
        "converter": "scripts/prepare_alimeeting_eval.py",
        "official_behavior_mirrored": (
            "tier-order numeric speakers; non-empty marks; onset/end rounded to "
            "0.01s; global onset sort; overlap retained"
        ),
        "recordings": len(meetings),
        "meetings": meetings,
    }
    (output_dir / "PREPARATION_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--far-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-recordings", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.expected_recordings < 0:
        raise SystemExit("--expected-recordings must be >= 0")
    manifest = prepare(
        args.far_root,
        args.output_dir,
        expected_recordings=args.expected_recordings,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
