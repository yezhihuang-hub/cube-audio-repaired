#!/usr/bin/env python3
"""Compare cube-audio speaker labels with an iFlytek timestamp export.

The comparison is label-invariant: system cluster IDs are mapped to iFlytek
speaker IDs by maximizing time overlap.  Because the iFlytek export contains
rounded start times but no precise ends or overlap annotations, the result is
an external-reference agreement score, not a formal DER.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment


def extract_system_segments(payload: dict[str, Any]) -> list[dict[str, Any]]:
    data = payload.get("data")
    if not isinstance(data, list):
        raise ValueError("system response does not contain a data list")
    segments: list[dict[str, Any]] = []
    for document in data:
        if not isinstance(document, dict):
            continue
        items = document.get("segments") or document.get("sentence_info") or []
        for item in items:
            if not isinstance(item, dict):
                continue
            start = float(item["start"]) / 1000.0
            end = float(item["end"]) / 1000.0
            if end <= start:
                continue
            segments.append(
                {
                    "speaker": str(item.get("spk", item.get("speaker", "0"))),
                    "start_seconds": start,
                    "end_seconds": end,
                    "text": str(item.get("text", "")),
                }
            )
    return sorted(segments, key=lambda item: (item["start_seconds"], item["end_seconds"]))


def overlap_seconds(first: dict[str, Any], second: dict[str, Any]) -> float:
    return max(
        0.0,
        min(first["end_seconds"], second["end_seconds"])
        - max(first["start_seconds"], second["start_seconds"]),
    )


def compare(
    reference_segments: Iterable[dict[str, Any]],
    system_segments: Iterable[dict[str, Any]],
    *,
    boundary_tolerance_seconds: float = 2.0,
) -> dict[str, Any]:
    reference = list(reference_segments)
    system = list(system_segments)
    if not reference or not system:
        raise ValueError("reference and system segments must both be non-empty")

    reference_speakers = sorted({item["speaker"] for item in reference})
    system_speakers = sorted({item["speaker"] for item in system})
    ref_index = {speaker: index for index, speaker in enumerate(reference_speakers)}
    sys_index = {speaker: index for index, speaker in enumerate(system_speakers)}
    overlap = np.zeros((len(system_speakers), len(reference_speakers)), dtype=float)

    covered_system_seconds = 0.0
    for system_item in system:
        for reference_item in reference:
            duration = overlap_seconds(system_item, reference_item)
            if duration <= 0:
                continue
            overlap[
                sys_index[system_item["speaker"]],
                ref_index[reference_item["speaker"]],
            ] += duration
            covered_system_seconds += duration

    row_indices, column_indices = linear_sum_assignment(-overlap)
    mapping = {
        system_speakers[row]: reference_speakers[column]
        for row, column in zip(row_indices, column_indices, strict=True)
        if overlap[row, column] > 0
    }
    correct_seconds = sum(
        overlap[row, column]
        for row, column in zip(row_indices, column_indices, strict=True)
    )
    agreement = (
        correct_seconds / covered_system_seconds if covered_system_seconds else 0.0
    )

    reference_overlap_seconds = overlap.sum(axis=0)
    per_reference: dict[str, Any] = {}
    for reference_speaker, column in ref_index.items():
        mapped_system = next(
            (
                system_speaker
                for system_speaker, mapped_reference in mapping.items()
                if mapped_reference == reference_speaker
            ),
            None,
        )
        correct = (
            overlap[sys_index[mapped_system], column]
            if mapped_system is not None
            else 0.0
        )
        denominator = reference_overlap_seconds[column]
        per_reference[reference_speaker] = {
            "mapped_system_speaker": mapped_system,
            "system_speech_overlap_seconds": round(float(denominator), 3),
            "correctly_mapped_seconds": round(float(correct), 3),
            "agreement": round(float(correct / denominator), 6)
            if denominator
            else 0.0,
        }

    system_boundaries = [
        current["start_seconds"]
        for previous, current in zip(system, system[1:])
        if current["speaker"] != previous["speaker"]
    ]
    reference_boundaries = [
        item["start_seconds"] for item in reference[1:]
    ]
    unmatched_system = set(range(len(system_boundaries)))
    matched = 0
    absolute_errors: list[float] = []
    for reference_boundary in reference_boundaries:
        candidates = [
            (abs(system_boundaries[index] - reference_boundary), index)
            for index in unmatched_system
            if abs(system_boundaries[index] - reference_boundary)
            <= boundary_tolerance_seconds
        ]
        if not candidates:
            continue
        error, index = min(candidates)
        unmatched_system.remove(index)
        matched += 1
        absolute_errors.append(error)
    boundary_precision = matched / len(system_boundaries) if system_boundaries else 0.0
    boundary_recall = matched / len(reference_boundaries) if reference_boundaries else 0.0
    boundary_f1 = (
        2 * boundary_precision * boundary_recall
        / (boundary_precision + boundary_recall)
        if boundary_precision + boundary_recall
        else 0.0
    )

    return {
        "metric_kind": "vendor_external_reference_agreement_not_formal_der",
        "system_speaker_count": len(system_speakers),
        "reference_speaker_count": len(reference_speakers),
        "system_segment_count": len(system),
        "reference_segment_count": len(reference),
        "system_segments_per_speaker": dict(
            sorted(Counter(item["speaker"] for item in system).items())
        ),
        "optimal_label_mapping": mapping,
        "covered_system_speech_seconds": round(covered_system_seconds, 3),
        "correctly_mapped_seconds": round(float(correct_seconds), 3),
        "duration_weighted_speaker_agreement": round(float(agreement), 6),
        "per_reference_speaker": per_reference,
        "boundary_comparison": {
            "tolerance_seconds": boundary_tolerance_seconds,
            "reference_boundaries": len(reference_boundaries),
            "system_boundaries": len(system_boundaries),
            "matched_boundaries": matched,
            "precision": round(boundary_precision, 6),
            "recall": round(boundary_recall, 6),
            "f1": round(boundary_f1, 6),
            "mean_absolute_error_seconds": round(
                sum(absolute_errors) / len(absolute_errors), 3
            )
            if absolute_errors
            else None,
        },
        "limitations": [
            "iFlytek output is vendor-generated rather than human-annotated truth.",
            "iFlytek timestamps are rounded to seconds and only mark segment starts.",
            "iFlytek end times are inferred from the next start and include intervening silence.",
            "The agreement metric evaluates system-labelled speech overlap and is not DER.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("system_response", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--boundary-tolerance", type=float, default=2.0)
    args = parser.parse_args()

    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    system_payload = json.loads(args.system_response.read_text(encoding="utf-8"))
    result = compare(
        reference["segments"],
        extract_system_segments(system_payload),
        boundary_tolerance_seconds=args.boundary_tolerance,
    )
    result["reference_file"] = str(args.reference.resolve())
    result["system_response_file"] = str(args.system_response.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
