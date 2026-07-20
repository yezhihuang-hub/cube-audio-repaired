from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True, order=True)
class RTTMSegment:
    recording_id: str
    start: float
    duration: float
    speaker: str
    channel: str = "1"

    @property
    def end(self) -> float:
        return self.start + self.duration


def parse_rttm(path: Path) -> list[RTTMSegment]:
    segments: list[RTTMSegment] = []
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            fields = stripped.split()
            if len(fields) < 8 or fields[0].upper() != "SPEAKER":
                raise ValueError(f"Malformed RTTM at {path}:{line_number}: {stripped!r}")
            start = float(fields[3])
            duration = float(fields[4])
            if start < 0 or duration <= 0:
                raise ValueError(f"Invalid RTTM interval at {path}:{line_number}")
            segments.append(RTTMSegment(fields[1], start, duration, fields[7], fields[2]))
    return segments


def load_rttm_path(path: Path) -> list[RTTMSegment]:
    path = Path(path)
    if path.is_file():
        return parse_rttm(path)
    if path.is_dir():
        files = sorted(path.rglob("*.rttm"))
        if not files:
            raise FileNotFoundError(f"No RTTM files below {path}")
        segments: list[RTTMSegment] = []
        for file in files:
            segments.extend(parse_rttm(file))
        return segments
    raise FileNotFoundError(path)


def write_rttm(path: Path, segments: Iterable[RTTMSegment]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(segments, key=lambda value: (value.recording_id, value.start, value.end, value.speaker))
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for segment in ordered:
            handle.write(
                f"SPEAKER {segment.recording_id} {segment.channel} "
                f"{segment.start:.3f} {segment.duration:.3f} <NA> <NA> {segment.speaker} <NA> <NA>\n"
            )


def _hungarian_max(weights: Sequence[Sequence[int]]) -> dict[int, int]:
    """Return column->row assignment maximizing a rectangular nonnegative matrix."""

    if not weights or not weights[0]:
        return {}
    row_count = len(weights)
    original_columns = len(weights[0])
    size = max(row_count, original_columns)
    maximum = max(max(row) for row in weights)
    # Classic Hungarian implementation expects rows <= columns. Square padding
    # also gives every reference speaker a valid unmatched dummy column.
    costs = [[maximum] * size for _ in range(size)]
    for i in range(row_count):
        if len(weights[i]) != original_columns:
            raise ValueError("Jagged weight matrix")
        for j in range(original_columns):
            costs[i][j] = maximum - weights[i][j]

    u = [0] * (size + 1)
    v = [0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)
    for i in range(1, size + 1):
        p[0] = i
        j0 = 0
        minimum = [math.inf] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, size + 1):
                if used[j]:
                    continue
                current = costs[i0 - 1][j - 1] - u[i0] - v[j]
                if current < minimum[j]:
                    minimum[j] = current
                    way[j] = j0
                if minimum[j] < delta:
                    delta = minimum[j]
                    j1 = j
            for j in range(size + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minimum[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    column_to_row: dict[int, int] = {}
    for column in range(1, size + 1):
        row = p[column]
        if row and row <= row_count and column <= original_columns:
            column_to_row[column - 1] = row - 1
    return column_to_row


def _interval_to_frames(start: float, end: float, frame_step: float, frame_count: int) -> range:
    # Frame k represents its midpoint (k + 0.5) * step.
    first = max(0, math.ceil(start / frame_step - 0.5))
    stop = min(frame_count, math.ceil(end / frame_step - 0.5))
    return range(first, max(first, stop))


def score_recording(
    reference: Sequence[RTTMSegment],
    system: Sequence[RTTMSegment],
    *,
    duration: float,
    collar: float = 0.25,
    frame_step: float = 0.01,
) -> dict[str, object]:
    """Dependency-free frame approximation of collar-aware overlap DER/JER.

    Frames containing overlapping reference speakers remain in scoring. A
    one-to-one Hungarian mapping maximizes reference/system speaker overlap.
    """

    if duration <= 0 or frame_step <= 0 or collar < 0:
        raise ValueError("duration/frame_step must be positive and collar nonnegative")
    recording_ids = {segment.recording_id for segment in reference} | {
        segment.recording_id for segment in system
    }
    if len(recording_ids) > 1:
        raise ValueError(f"score_recording received multiple recording ids: {recording_ids}")
    recording_id = next(iter(recording_ids), "unknown")
    reference_speakers = sorted({segment.speaker for segment in reference})
    system_speakers = sorted({segment.speaker for segment in system})
    ref_index = {speaker: index for index, speaker in enumerate(reference_speakers)}
    sys_index = {speaker: index for index, speaker in enumerate(system_speakers)}
    frame_count = math.ceil(duration / frame_step)
    reference_masks = [0] * frame_count
    system_masks = [0] * frame_count
    ignored = bytearray(frame_count)
    for segment in reference:
        bit = 1 << ref_index[segment.speaker]
        for frame in _interval_to_frames(segment.start, min(segment.end, duration), frame_step, frame_count):
            reference_masks[frame] |= bit
        for boundary in (segment.start, min(segment.end, duration)):
            collar_start = max(0.0, boundary - collar)
            collar_end = min(duration, boundary + collar)
            for frame in _interval_to_frames(collar_start, collar_end, frame_step, frame_count):
                ignored[frame] = 1
    for segment in system:
        bit = 1 << sys_index[segment.speaker]
        for frame in _interval_to_frames(segment.start, min(segment.end, duration), frame_step, frame_count):
            system_masks[frame] |= bit

    overlap = [[0] * len(system_speakers) for _ in reference_speakers]
    for frame, (ref_mask, sys_mask) in enumerate(zip(reference_masks, system_masks)):
        if ignored[frame]:
            continue
        for ref_i in range(len(reference_speakers)):
            if not ref_mask & (1 << ref_i):
                continue
            for sys_i in range(len(system_speakers)):
                if sys_mask & (1 << sys_i):
                    overlap[ref_i][sys_i] += 1
    sys_to_ref = _hungarian_max(overlap)

    miss_frames = false_alarm_frames = confusion_frames = reference_frames = 0
    evaluated_frames = 0
    for frame, (ref_mask, sys_mask) in enumerate(zip(reference_masks, system_masks)):
        if ignored[frame]:
            continue
        evaluated_frames += 1
        number_ref = ref_mask.bit_count()
        number_sys = sys_mask.bit_count()
        reference_frames += number_ref
        correct = 0
        for sys_i, mapped_ref_i in sys_to_ref.items():
            if (sys_mask & (1 << sys_i)) and (ref_mask & (1 << mapped_ref_i)):
                correct += 1
        miss_frames += max(0, number_ref - number_sys)
        false_alarm_frames += max(0, number_sys - number_ref)
        confusion_frames += max(0, min(number_ref, number_sys) - correct)

    if reference_frames == 0:
        der = None
        miss_rate = false_alarm_rate = confusion_rate = None
    else:
        miss_rate = miss_frames / reference_frames
        false_alarm_rate = false_alarm_frames / reference_frames
        confusion_rate = confusion_frames / reference_frames
        der = miss_rate + false_alarm_rate + confusion_rate

    # JER is macro-averaged over reference speakers after the same optimal map.
    ref_to_sys = {ref_i: sys_i for sys_i, ref_i in sys_to_ref.items()}
    speaker_jaccard_errors: list[float] = []
    for ref_i in range(len(reference_speakers)):
        mapped_sys = ref_to_sys.get(ref_i)
        intersection = union = 0
        for frame, (ref_mask, sys_mask) in enumerate(zip(reference_masks, system_masks)):
            if ignored[frame]:
                continue
            ref_active = bool(ref_mask & (1 << ref_i))
            sys_active = mapped_sys is not None and bool(sys_mask & (1 << mapped_sys))
            intersection += int(ref_active and sys_active)
            union += int(ref_active or sys_active)
        speaker_jaccard_errors.append(1.0 - intersection / union if union else 0.0)
    jer = sum(speaker_jaccard_errors) / len(speaker_jaccard_errors) if speaker_jaccard_errors else None
    mapping = {
        system_speakers[sys_i]: reference_speakers[ref_i]
        for sys_i, ref_i in sys_to_ref.items()
    }
    return {
        "recording_id": recording_id,
        "duration_seconds": duration,
        "collar_seconds": collar,
        "frame_step_seconds": frame_step,
        "reference_speakers": len(reference_speakers),
        "system_speakers": len(system_speakers),
        "speaker_count_abs_error": abs(len(reference_speakers) - len(system_speakers)),
        "mapping_system_to_reference": mapping,
        "evaluated_seconds": evaluated_frames * frame_step,
        "reference_speaker_seconds": reference_frames * frame_step,
        "miss_seconds": miss_frames * frame_step,
        "false_alarm_seconds": false_alarm_frames * frame_step,
        "confusion_seconds": confusion_frames * frame_step,
        "miss_rate": miss_rate,
        "false_alarm_rate": false_alarm_rate,
        "confusion_rate": confusion_rate,
        "der": der,
        "jer": jer,
    }

