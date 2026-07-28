"""Pure helpers for building one logical recognition result per audio file."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Iterable, Mapping


def _speaker(segment: Mapping[str, Any]) -> str | None:
    value = segment.get("spk", segment.get("speaker"))
    return None if value is None else str(value)


def _join_text(left: str, right: str) -> str:
    left = left or ""
    right = right or ""
    if not left:
        return right
    if not right:
        return left
    if left[-1].isascii() and right[0].isascii() and left[-1].isalnum() and right[0].isalnum():
        return f"{left} {right}"
    return f"{left}{right}"


def merge_adjacent_segments(
    segments: Iterable[Mapping[str, Any]],
    *,
    max_gap_ms: int = 300,
    require_same_speaker: bool = True,
    max_duration_ms: int | None = None,
) -> list[dict[str, Any]]:
    """Merge neighboring boundaries without fabricating or extending time.

    Segments are only merged when they overlap or their real boundary gap is at
    most ``max_gap_ms``.  ``max_duration_ms`` can cap a product-facing paragraph
    without changing the model-sized intervals used during ASR.  When text is
    present it is concatenated carefully; no character-count timing heuristic
    is used.
    """

    if max_gap_ms < 0:
        raise ValueError("max_gap_ms must not be negative")
    if max_duration_ms is not None and max_duration_ms <= 0:
        raise ValueError("max_duration_ms must be positive when provided")

    ordered = sorted(
        (dict(item) for item in segments),
        key=lambda item: (int(item.get("start", 0)), int(item.get("end", 0))),
    )
    merged: list[dict[str, Any]] = []
    for item in ordered:
        item["start"] = int(item.get("start", 0))
        item["end"] = int(item.get("end", item["start"]))
        if item["end"] <= item["start"]:
            continue
        if not merged:
            merged.append(item)
            continue

        current = merged[-1]
        same_speaker = _speaker(current) == _speaker(item)
        gap = item["start"] - current["end"]
        statuses_match = current.get("status", "ok") == item.get("status", "ok")
        merged_duration = max(current["end"], item["end"]) - current["start"]
        if (
            gap <= max_gap_ms
            and statuses_match
            and (same_speaker or not require_same_speaker)
            and (
                max_duration_ms is None
                or merged_duration <= max_duration_ms
            )
        ):
            current["end"] = max(current["end"], item["end"])
            if "text" in current or "text" in item:
                current["text"] = _join_text(
                    str(current.get("text", "")), str(item.get("text", ""))
                )
            for key in ("warnings",):
                if key in item:
                    current[key] = list(dict.fromkeys([
                        *current.get(key, []), *item.get(key, [])
                    ]))
        else:
            merged.append(item)
    return merged


def smooth_short_speaker_turns(
    segments: Iterable[Mapping[str, Any]],
    *,
    max_duration_ms: int = 700,
    max_gap_ms: int = 300,
) -> list[dict[str, Any]]:
    """Remove only isolated A-B-A label flicker from diarization boundaries.

    A short middle turn is reassigned only when both real, non-overlapping
    neighbors belong to the same speaker and both gaps are small.  True
    overlapping speech is deliberately preserved.
    """

    if max_duration_ms < 0:
        raise ValueError("max_duration_ms must not be negative")
    if max_gap_ms < 0:
        raise ValueError("max_gap_ms must not be negative")

    ordered = sorted(
        (dict(item) for item in segments),
        key=lambda item: (int(item.get("start", 0)), int(item.get("end", 0))),
    )
    if max_duration_ms == 0 or len(ordered) < 3:
        return ordered

    for index in range(1, len(ordered) - 1):
        previous = ordered[index - 1]
        current = ordered[index]
        following = ordered[index + 1]
        previous_speaker = _speaker(previous)
        current_speaker = _speaker(current)
        following_speaker = _speaker(following)
        if (
            previous_speaker is None
            or previous_speaker != following_speaker
            or current_speaker == previous_speaker
        ):
            continue

        start = int(current.get("start", 0))
        end = int(current.get("end", start))
        left_gap = start - int(previous.get("end", start))
        right_gap = int(following.get("start", end)) - end
        if (
            0 <= end - start <= max_duration_ms
            and 0 <= left_gap <= max_gap_ms
            and 0 <= right_gap <= max_gap_ms
        ):
            current["spk"] = previous_speaker
            current.pop("speaker", None)
    return ordered


def relabel_speakers_by_first_appearance(
    segments: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return deterministic contiguous speaker IDs in first-appearance order."""

    output: list[dict[str, Any]] = []
    labels: dict[str, str] = {}
    for raw in segments:
        item = dict(raw)
        speaker = _speaker(item) or "0"
        if speaker not in labels:
            labels[speaker] = str(len(labels))
        item["spk"] = labels[speaker]
        item.pop("speaker", None)
        output.append(item)
    return output


def split_long_segments(
    segments: Iterable[Mapping[str, Any]],
    *,
    max_duration_ms: int = 28_000,
) -> list[dict[str, Any]]:
    """Split real time ranges into non-overlapping model-sized intervals."""

    if max_duration_ms <= 0:
        raise ValueError("max_duration_ms must be positive")
    output: list[dict[str, Any]] = []
    for raw in segments:
        item = dict(raw)
        start = int(item.get("start", 0))
        end = int(item.get("end", start))
        while end - start > max_duration_ms:
            part = dict(item)
            part["start"] = start
            part["end"] = start + max_duration_ms
            output.append(part)
            start += max_duration_ms
        if end > start:
            part = dict(item)
            part["start"] = start
            part["end"] = end
            output.append(part)
    return output


def deduplicate_segments(
    segments: Iterable[Mapping[str, Any]],
    *,
    overlap_ratio: float = 0.6,
) -> list[dict[str, Any]]:
    """Remove only clear duplicate outputs, preserving true overlap speech.

    Two segments are duplicates only if speaker and non-empty text are identical
    and their intersection covers most of the shorter segment.  Different
    speakers are intentionally retained because they may represent real overlap.
    """

    if not 0 <= overlap_ratio <= 1:
        raise ValueError("overlap_ratio must be between 0 and 1")
    output: list[dict[str, Any]] = []
    for item in sorted(
        (dict(value) for value in segments),
        key=lambda value: (int(value.get("start", 0)), int(value.get("end", 0))),
    ):
        text = "".join(str(item.get("text", "")).split())
        duplicate_index: int | None = None
        for index in range(len(output) - 1, -1, -1):
            previous = output[index]
            if int(previous.get("end", 0)) <= int(item.get("start", 0)):
                break
            if not text or "".join(str(previous.get("text", "")).split()) != text:
                continue
            if _speaker(previous) != _speaker(item):
                continue
            intersection = max(
                0,
                min(int(previous["end"]), int(item["end"]))
                - max(int(previous["start"]), int(item["start"])),
            )
            shorter = min(
                int(previous["end"]) - int(previous["start"]),
                int(item["end"]) - int(item["start"]),
            )
            if shorter > 0 and intersection / shorter >= overlap_ratio:
                duplicate_index = index
                break
        if duplicate_index is None:
            output.append(item)
        else:
            previous = output[duplicate_index]
            # Keep the union boundary so no real coverage disappears.
            previous["start"] = min(int(previous["start"]), int(item["start"]))
            previous["end"] = max(int(previous["end"]), int(item["end"]))
    return output


def aggregate_recognition_result(
    *,
    key: str,
    duration_ms: int,
    segments: Iterable[Mapping[str, Any]],
    audio_metadata: Mapping[str, Any] | None = None,
    model_metadata: Mapping[str, Any] | None = None,
    warnings: Iterable[str] = (),
    partial: bool | None = None,
) -> dict[str, Any]:
    """Build the single-document response consumed by the HTTP service."""

    duration_ms = max(0, int(duration_ms))
    cleaned: list[dict[str, Any]] = []
    for raw in deduplicate_segments(segments):
        item = dict(raw)
        item["start"] = max(0, min(duration_ms, int(item.get("start", 0))))
        item["end"] = max(item["start"], min(duration_ms, int(item.get("end", 0))))
        item["spk"] = _speaker(item) or "0"
        item.pop("speaker", None)
        item.setdefault("text", "")
        item.setdefault("status", "ok")
        if item["end"] > item["start"]:
            cleaned.append(item)

    failures = [item for item in cleaned if item.get("status") != "ok"]
    is_partial = bool(failures) if partial is None else bool(partial)
    successful = [item for item in cleaned if item.get("status") == "ok"]
    text = ""
    for item in successful:
        text = _join_text(text, str(item.get("text", "")))

    warning_list = list(dict.fromkeys(str(value) for value in warnings if value))
    no_speech = not cleaned and ("NO_SPEECH" in warning_list or not text)
    public_segments = deepcopy(cleaned)
    sentence_info = [
        {
            "text": str(item.get("text", "")),
            "start": int(item["start"]),
            "end": int(item["end"]),
            "spk": str(item.get("spk", "0")),
            "status": str(item.get("status", "ok")),
            "error": item.get("error"),
        }
        for item in public_segments
    ]
    return {
        "key": key,
        "text": text,
        "start": 0,
        "end": duration_ms,
        "timestamp": [[item["start"], item["end"]] for item in successful],
        "sentence_info": sentence_info,
        "segments": public_segments,
        "partial": is_partial,
        "warnings": warning_list,
        "no_speech": no_speech,
        "audio_metadata": dict(audio_metadata or {}),
        "model_metadata": dict(model_metadata or {}),
    }


__all__ = [
    "aggregate_recognition_result",
    "deduplicate_segments",
    "merge_adjacent_segments",
    "relabel_speakers_by_first_appearance",
    "smooth_short_speaker_turns",
    "split_long_segments",
]
