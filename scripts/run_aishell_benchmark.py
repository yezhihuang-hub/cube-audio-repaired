#!/usr/bin/env python3
"""Run AISHELL-1 test utterances through the product multipart HTTP API.

Every selected utterance is retained. HTTP/model failures use an empty
hypothesis, so the reference characters become deletions instead of silently
disappearing from the denominator.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from benchmark_common import (  # noqa: E402
    atomic_write_csv,
    atomic_write_json,
    atomic_write_jsonl,
    audio_duration_seconds,
    canonical_json_sha256,
    edit_counts,
    establish_run_manifest,
    extract_recognition,
    file_sha256,
    iter_progress,
    load_jsonl,
    normalize_asr_text,
    normalize_sha256,
    platform_manifest,
    post_multipart_file,
    require_business_success,
    stable_hash_key,
    utc_now_iso,
)


def locate_transcript(root: Path) -> Path:
    preferred = [
        root / "transcript" / "aishell_transcript_v0.8.txt",
        root / "data_aishell" / "transcript" / "aishell_transcript_v0.8.txt",
    ]
    for candidate in preferred:
        if candidate.is_file():
            return candidate
    matches = sorted(root.rglob("aishell_transcript*.txt"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one AISHELL transcript under {root}; found {len(matches)}"
        )
    return matches[0]


def load_transcripts(path: Path) -> dict[str, str]:
    transcripts: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            parts = line.strip().split(maxsplit=1)
            if not parts:
                continue
            if len(parts) != 2:
                raise ValueError(f"Malformed transcript line {line_number}: {line.rstrip()!r}")
            utterance_id, text = parts
            transcripts[utterance_id] = text
    return transcripts


def discover_test_items(root: Path, transcripts: dict[str, str]) -> list[tuple[str, Path, str]]:
    wav_files = sorted(root.rglob("*.wav"))
    test_wavs = [
        path
        for path in wav_files
        if "test" in {part.lower() for part in path.parts} and path.stem in transcripts
    ]
    if not test_wavs:
        # Some test-only mirrors omit a directory literally named "test".
        test_wavs = [path for path in wav_files if path.stem in transcripts]
    unique: dict[str, Path] = {}
    for path in test_wavs:
        if path.stem in unique and unique[path.stem] != path:
            raise ValueError(f"Duplicate AISHELL utterance id {path.stem}: {unique[path.stem]} and {path}")
        unique[path.stem] = path
    return [(utterance_id, path, transcripts[utterance_id]) for utterance_id, path in unique.items()]


def score_one(
    item: tuple[str, Path, str],
    *,
    url: str,
    timeout: float,
    hash_audio: bool,
) -> dict[str, Any]:
    utterance_id, audio_path, reference_raw = item
    duration = 0.0
    hypothesis_raw = ""
    response_payload: Any = None
    http_status: int | None = None
    latency_ms = 0.0
    error: str | None = None
    try:
        duration = audio_duration_seconds(audio_path)
        result = post_multipart_file(
            url,
            audio_path,
            fields={"language": "zh-CN", "diarize": "false"},
            timeout=timeout,
        )
        http_status = result.status
        latency_ms = result.elapsed_ms
        response_payload = result.payload if result.payload is not None else result.response_text
        payload = require_business_success(result)
        hypothesis_raw, _, no_speech = extract_recognition(payload)
        if no_speech and hypothesis_raw:
            raise RuntimeError("Response marked no_speech but also returned non-empty text")
    except Exception as exc:
        # Empty hypothesis is deliberate: the complete reference becomes D.
        hypothesis_raw = ""
        error = f"{type(exc).__name__}: {exc}"
    reference_norm = normalize_asr_text(reference_raw)
    hypothesis_norm = normalize_asr_text(hypothesis_raw)
    counts = edit_counts(reference_norm, hypothesis_norm)
    record: dict[str, Any] = {
        "id": utterance_id,
        "audio_path": str(audio_path.resolve()),
        "audio_bytes": audio_path.stat().st_size,
        "audio_seconds": duration,
        "ref_raw": reference_raw,
        "hyp_raw": hypothesis_raw,
        "ref_norm": reference_norm,
        "hyp_norm": hypothesis_norm,
        "S": counts.substitutions,
        "D": counts.deletions,
        "I": counts.insertions,
        "N_ref": counts.reference_length,
        "errors": counts.errors,
        "utterance_cer": counts.rate,
        "latency_ms": latency_ms,
        "rtf": (latency_ms / 1000 / duration) if duration > 0 else None,
        "http_status": http_status,
        "error": error,
        "response": response_payload,
    }
    if hash_audio:
        record["audio_sha256"] = file_sha256(audio_path)
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8088/avs/audio/v1/recognition",
        help="Recognition multipart endpoint",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=0, help="0 means all 7,176 official test utterances")
    parser.add_argument(
        "--expected-count",
        type=int,
        default=7176,
        help="Expected full-test utterance count when --limit=0; use 0 to disable",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--hash-audio", action="store_true")
    parser.add_argument(
        "--model-sha256",
        required=True,
        help="SHA-256 of the exact ASR model artifact loaded by the service",
    )
    parser.add_argument(
        "--service-version",
        required=True,
        help="Immutable service build/version identifier",
    )
    parser.add_argument(
        "--preprocessing-description",
        required=True,
        help="Exact service-side audio preprocessing/model-input description",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.limit < 0 or args.expected_count < 0 or args.workers < 1:
        raise SystemExit("--limit/--expected-count must be >= 0 and --workers must be >= 1")
    try:
        model_sha256 = normalize_sha256(args.model_sha256, field_name="--model-sha256")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    service_version = args.service_version.strip()
    preprocessing_description = args.preprocessing_description.strip()
    if not service_version or not preprocessing_description:
        raise SystemExit("--service-version and --preprocessing-description must not be empty")
    root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    transcript_path = locate_transcript(root)
    transcripts = load_transcripts(transcript_path)
    all_items = discover_test_items(root, transcripts)
    if not all_items:
        raise SystemExit(f"No AISHELL test WAV files found under {root}")
    if args.limit == 0 and args.expected_count and len(all_items) != args.expected_count:
        raise SystemExit(
            f"Incomplete or unexpected AISHELL full test split: expected "
            f"{args.expected_count} utterances, found {len(all_items)}. "
            "Use --expected-count to override, or --expected-count 0 to disable intentionally."
        )
    # A fixed SHA-256 ordering makes a smoke subset reproducible across filesystems.
    selected = sorted(all_items, key=lambda item: stable_hash_key(item[0]))
    if args.limit:
        selected = selected[: args.limit]

    records_path = output_dir / "asr_records.jsonl"
    transcript_sha256 = file_sha256(transcript_path)
    selection_identity = [
        {
            "id": utterance_id,
            "audio_path": str(audio_path.resolve()),
            "audio_bytes": audio_path.stat().st_size,
            "audio_mtime_ns": audio_path.stat().st_mtime_ns,
            "reference": reference,
        }
        for utterance_id, audio_path, reference in selected
    ]
    run_fingerprint = {
        "benchmark": "AISHELL-1 test",
        "dataset_root": str(root),
        "endpoint": args.url,
        "expected_count": args.expected_count,
        "failure_policy": "empty hypothesis; full reference counted as deletions",
        "hash_audio": bool(args.hash_audio),
        "limit": args.limit,
        "model_sha256": model_sha256,
        "normalization": "Unicode NFKC; ASCII lowercase; remove Unicode whitespace/punctuation",
        "preprocessing_description": preprocessing_description,
        "request_fields": {"diarize": "false", "language": "zh-CN"},
        "selected_utterances": len(selected),
        "selection_sha256": canonical_json_sha256(selection_identity),
        "service_version": service_version,
        "timeout_seconds": args.timeout,
        "transcript_sha256": transcript_sha256,
        "workers": args.workers,
    }
    manifest_path = output_dir / "asr_run_manifest.json"
    try:
        run_manifest = establish_run_manifest(
            manifest_path,
            run_fingerprint,
            resume=args.resume,
            protected_artifacts=(
                records_path,
                output_dir / "asr_records.csv",
                output_dir / "asr_failures.jsonl",
                output_dir / "asr_summary.json",
            ),
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not args.resume:
        # Ensure an interrupted fresh run cannot later resume stale records that
        # predate the newly written manifest.
        atomic_write_jsonl(records_path, [])
    previous = {record["id"]: record for record in load_jsonl(records_path)} if args.resume else {}
    records_by_id: dict[str, dict[str, Any]] = {}
    rejected_previous = 0
    for utterance_id, audio_path, reference in selected:
        record = previous.get(utterance_id)
        if record is None:
            continue
        reusable = (
            not record.get("error")
            and record.get("ref_raw") == reference
            and record.get("audio_bytes") == audio_path.stat().st_size
            and all(field in record for field in ("S", "D", "I", "N_ref"))
        )
        if reusable and args.hash_audio:
            reusable = record.get("audio_sha256") == file_sha256(audio_path)
        if reusable:
            records_by_id[utterance_id] = record
        else:
            rejected_previous += 1
    pending = [item for item in selected if item[0] not in records_by_id]
    print(
        f"AISHELL selected={len(selected)} resumed={len(records_by_id)} "
        f"retried_or_invalid={rejected_previous} pending={len(pending)}",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                score_one,
                item,
                url=args.url,
                timeout=args.timeout,
                hash_audio=args.hash_audio,
            ): item[0]
            for item in pending
        }
        completed = 0
        for future in concurrent.futures.as_completed(futures):
            utterance_id = futures[future]
            records_by_id[utterance_id] = future.result()
            completed += 1
            iter_progress(completed, len(pending), "AISHELL")
            # A process interruption loses at most 24 completed requests.
            if completed % 25 == 0:
                ordered_checkpoint = [records_by_id[item[0]] for item in selected if item[0] in records_by_id]
                atomic_write_jsonl(records_path, ordered_checkpoint)

    records = [records_by_id[item[0]] for item in selected]
    total_s = sum(record["S"] for record in records)
    total_d = sum(record["D"] for record in records)
    total_i = sum(record["I"] for record in records)
    total_ref = sum(record["N_ref"] for record in records)
    failures = [record for record in records if record["error"]]
    total_audio = sum(record["audio_seconds"] for record in records)
    total_latency = sum(record["latency_ms"] for record in records) / 1000
    summary = {
        "benchmark": "AISHELL-1 test",
        "protocol": {
            "normalization": "Unicode NFKC; ASCII lowercase; remove Unicode whitespace/punctuation",
            "aggregation": "micro CER",
            "failure_policy": "empty hypothesis; full reference counted as deletions",
            "subset_order": "SHA-256(utterance_id)",
        },
        "created_at_utc": utc_now_iso(),
        "run_manifest_path": str(manifest_path),
        "run_fingerprint_sha256": run_manifest["fingerprint_sha256"],
        "model_sha256": model_sha256,
        "service_version": service_version,
        "preprocessing_description": preprocessing_description,
        "dataset_root": str(root),
        "transcript_path": str(transcript_path.resolve()),
        "transcript_sha256": transcript_sha256,
        "available_test_utterances": len(all_items),
        "selected_utterances": len(records),
        "limit": args.limit,
        "endpoint": args.url,
        "workers": args.workers,
        "S": total_s,
        "D": total_d,
        "I": total_i,
        "N_ref": total_ref,
        "errors": total_s + total_d + total_i,
        "cer": ((total_s + total_d + total_i) / total_ref) if total_ref else None,
        "failures": len(failures),
        "failure_rate": len(failures) / len(records),
        "metric_comparability": (
            "official CER comparable: zero request/model failures"
            if not failures
            else "penalized end-to-end service CER; nonzero failures prevent direct model-only comparison"
        ),
        "audio_seconds": total_audio,
        "latency_seconds": total_latency,
        "aggregate_rtf": total_latency / total_audio if total_audio else None,
        "environment": platform_manifest(),
    }
    atomic_write_jsonl(records_path, records)
    atomic_write_jsonl(output_dir / "asr_failures.jsonl", failures)
    csv_fields = [
        "id",
        "audio_path",
        "ref_raw",
        "hyp_raw",
        "S",
        "D",
        "I",
        "N_ref",
        "utterance_cer",
        "audio_seconds",
        "latency_ms",
        "rtf",
        "http_status",
        "error",
    ]
    atomic_write_csv(output_dir / "asr_records.csv", records, csv_fields)
    atomic_write_json(output_dir / "asr_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
