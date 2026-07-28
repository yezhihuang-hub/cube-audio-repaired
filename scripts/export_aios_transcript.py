#!/usr/bin/env python3
"""Export an AIOS recognition response as a readable speaker transcript."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _timestamp(milliseconds: int) -> str:
    total_seconds, millis = divmod(max(0, int(milliseconds)), 1000)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def _join_text(left: str, right: str) -> str:
    if not left:
        return right
    if not right:
        return left
    separator = (
        " "
        if left[-1].isascii()
        and left[-1].isalnum()
        and right[0].isascii()
        and right[0].isalnum()
        else ""
    )
    return f"{left}{separator}{right}"


def _load_segments(document: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    data = document.get("data")
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        raise ValueError("expected a successful AIOS response with data[0]")
    item = data[0]
    segments = item.get("sentence_info")
    if not isinstance(segments, list):
        raise ValueError("expected data[0].sentence_info to be a list")
    return item, [segment for segment in segments if isinstance(segment, dict)]


def _merge_segments(
    segments: list[dict[str, Any]],
    *,
    merge_gap_ms: int,
    max_duration_ms: int,
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for segment in segments:
        text = str(segment.get("text") or "").strip()
        if not text:
            continue
        current = {
            "text": text,
            "start": int(segment.get("start") or 0),
            "end": int(segment.get("end") or 0),
            "spk": segment.get("spk", 0),
        }
        if merged:
            previous = merged[-1]
            gap = current["start"] - previous["end"]
            combined_duration = current["end"] - previous["start"]
            if (
                current["spk"] == previous["spk"]
                and gap <= merge_gap_ms
                and combined_duration <= max_duration_ms
            ):
                previous["text"] = _join_text(previous["text"], current["text"])
                previous["end"] = max(previous["end"], current["end"])
                continue
        merged.append(current)
    return merged


def export_transcript(
    source: Path,
    destination: Path,
    *,
    merge_gap_ms: int = 3000,
    max_duration_ms: int = 45000,
    style: str = "inline",
) -> dict[str, Any]:
    document = json.loads(source.read_text(encoding="utf-8-sig"))
    item, raw_segments = _load_segments(document)
    segments = _merge_segments(
        raw_segments,
        merge_gap_ms=merge_gap_ms,
        max_duration_ms=max_duration_ms,
    )

    speakers = sorted(
        {str(segment["spk"]) for segment in segments},
        key=lambda value: (not value.isdigit(), int(value) if value.isdigit() else value),
    )
    labels = {speaker: f"说话人{index}" for index, speaker in enumerate(speakers, start=1)}
    block_labels = {
        speaker: f"SPEAKER_{index:02d}" for index, speaker in enumerate(speakers)
    }
    duration_ms = int(item.get("end") or max((row["end"] for row in segments), default=0))

    lines = [
        f"来源：{source.name}",
        f"音频时长：{_timestamp(duration_ms)}",
        f"说话人数：{len(speakers)}",
        f"原始段落：{len(raw_segments)}",
        f"合并后段落：{len(segments)}",
        "",
    ]
    for segment in segments:
        speaker_id = str(segment["spk"])
        timestamp = (
            f"[{_timestamp(segment['start'])} - {_timestamp(segment['end'])}]"
        )
        if style == "speaker-blocks":
            lines.extend(
                [
                    f"{block_labels[speaker_id]} {timestamp}",
                    segment["text"],
                    "",
                ]
            )
        else:
            lines.append(f"{timestamp} {labels[speaker_id]}：{segment['text']}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return {
        "duration_ms": duration_ms,
        "speaker_count": len(speakers),
        "raw_segment_count": len(raw_segments),
        "merged_segment_count": len(segments),
        "style": style,
        "destination": str(destination),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--merge-gap-ms", type=int, default=3000)
    parser.add_argument("--max-duration-ms", type=int, default=45000)
    parser.add_argument(
        "--style",
        choices=("inline", "speaker-blocks"),
        default="inline",
    )
    args = parser.parse_args()

    summary = export_transcript(
        args.source,
        args.destination,
        merge_gap_ms=args.merge_gap_ms,
        max_duration_ms=args.max_duration_ms,
        style=args.style,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
