#!/usr/bin/env python3
"""Compare two benchmark summary JSON files without changing score semantics."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from benchmark_common import atomic_write_csv, atomic_write_json, utc_now_iso  # noqa: E402


LOWER_IS_BETTER = {
    "cer",
    "eer",
    "eer_percent",
    "min_dcf",
    "min_dcf_normalized",
    "der",
    "jer_macro",
    "miss_rate",
    "false_alarm_rate",
    "confusion_rate",
    "failure_rate",
    "failures",
    "trial_failures",
    "embedding_failures",
    "aggregate_rtf",
}


def numeric_metrics(summary: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in summary.items()
        if key in LOWER_IS_BETTER
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8-sig"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8-sig"))
    baseline_metrics = numeric_metrics(baseline)
    candidate_metrics = numeric_metrics(candidate)
    rows: list[dict[str, Any]] = []
    for metric in sorted(set(baseline_metrics) & set(candidate_metrics)):
        before = baseline_metrics[metric]
        after = candidate_metrics[metric]
        delta = after - before
        rows.append(
            {
                "metric": metric,
                "baseline": before,
                "candidate": after,
                "delta_candidate_minus_baseline": delta,
                "relative_change": delta / before if before else None,
                "direction": "lower_is_better",
                "candidate_improved": after < before,
                "candidate_equal": after == before,
            }
        )
    comparison = {
        "created_at_utc": utc_now_iso(),
        "baseline_path": str(args.baseline.resolve()),
        "candidate_path": str(args.candidate.resolve()),
        "baseline_benchmark": baseline.get("benchmark"),
        "candidate_benchmark": candidate.get("benchmark"),
        "comparable_metrics": rows,
        "note": "Only identically named metrics are compared; all listed metrics are lower-is-better.",
    }
    output_dir = args.output_dir.resolve()
    atomic_write_json(output_dir / "benchmark_comparison.json", comparison)
    atomic_write_csv(
        output_dir / "benchmark_comparison.csv",
        rows,
        [
            "metric",
            "baseline",
            "candidate",
            "delta_candidate_minus_baseline",
            "relative_change",
            "direction",
            "candidate_improved",
            "candidate_equal",
        ],
    )
    print(json.dumps(comparison, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

