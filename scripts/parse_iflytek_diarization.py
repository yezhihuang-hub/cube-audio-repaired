#!/usr/bin/env python3
"""Convert an iFlytek text export into a diarization reference JSON file.

The export format uses markers such as ``说话人2 03:17`` followed by one or
more transcript paragraphs.  The timestamp is the segment start; the next
speaker marker supplies its end.  Vendor output is an external reference, not
human-annotated ground truth, so the generated metadata records that limitation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


SPEAKER_MARKER = re.compile(
    r"^说话人(?P<speaker>\d+)\s+"
    r"(?P<timestamp>(?:\d{1,2}:)?\d{2}:\d{2})\s*$"
)


def timestamp_seconds(value: str) -> float:
    parts = [int(part) for part in value.split(":")]
    if len(parts) == 2:
        minutes, seconds = parts
        return float(minutes * 60 + seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return float(hours * 3600 + minutes * 60 + seconds)
    raise ValueError(f"unsupported timestamp: {value}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_export(text: str, *, final_end_seconds: float | None = None) -> dict[str, Any]:
    segments: list[dict[str, Any]] = []
    active: dict[str, Any] | None = None
    text_lines: list[str] = []

    def finish_active(next_start: float | None) -> None:
        nonlocal active, text_lines
        if active is None:
            return
        transcript = "\n".join(text_lines).strip()
        active["text"] = transcript
        active["end_seconds"] = next_start
        segments.append(active)
        active = None
        text_lines = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        marker = SPEAKER_MARKER.match(line)
        if marker:
            start = timestamp_seconds(marker.group("timestamp"))
            finish_active(start)
            active = {
                "speaker": f"speaker_{marker.group('speaker')}",
                "source_label": f"说话人{marker.group('speaker')}",
                "start_seconds": start,
                "source_timestamp": marker.group("timestamp"),
            }
            continue
        if active is not None:
            text_lines.append(raw_line.strip())

    finish_active(final_end_seconds)
    if not segments:
        raise ValueError("no iFlytek speaker markers were found")

    counts = Counter(segment["speaker"] for segment in segments)
    return {
        "format": "iflytek-speaker-timestamp-export",
        "reference_kind": "vendor_generated_external_reference",
        "limitations": [
            "This is vendor-generated output, not human-annotated ground truth.",
            "Only segment start times are exported; each end is inferred from the next marker.",
            "Overlapping speech cannot be represented by this export format.",
        ],
        "speaker_count": len(counts),
        "segment_count": len(segments),
        "segments_per_speaker": dict(sorted(counts.items())),
        "segments": segments,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--audio-duration", type=float)
    args = parser.parse_args()

    result = parse_export(
        args.input.read_text(encoding="utf-8-sig"),
        final_end_seconds=args.audio_duration,
    )
    result["source_file"] = str(args.input.resolve())
    result["source_sha256"] = sha256_file(args.input)
    if args.audio:
        result["audio_file"] = str(args.audio.resolve())
        result["audio_sha256"] = sha256_file(args.audio)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
