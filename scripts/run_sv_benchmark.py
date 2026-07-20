#!/usr/bin/env python3
"""Score public speaker-verification trials through the HTTP embedding endpoint.

Supported trial rows are either ``<label> <enroll> <test>`` or
``<enroll> <test> <label>``. Labels may be 1/0, target/nontarget, or
true/false. Embeddings are cached by absolute path, size and mtime.

If either side of a trial fails, ``score_raw`` remains null and the evaluation
score is deliberately worst-case for that trial label (target=-1.000001,
non-target=+1.000001). This conservative policy guarantees failures cannot
improve the reported EER/minDCF by being skipped.
"""

from __future__ import annotations

import argparse
from array import array
import concurrent.futures
import csv
import heapq
import json
import math
import os
import shlex
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from benchmark_common import (  # noqa: E402
    atomic_write_json,
    atomic_write_jsonl,
    audio_duration_seconds,
    canonical_json_sha256,
    cosine_similarity,
    establish_run_manifest,
    extract_embedding,
    file_sha256,
    iter_progress,
    load_jsonl,
    normalize_sha256,
    platform_manifest,
    post_multipart_file,
    require_business_success,
    stable_hash_key,
    utc_now_iso,
    verification_metrics,
)


TRUE_LABELS = {"1", "true", "target", "same", "yes"}
FALSE_LABELS = {"0", "false", "nontarget", "non-target", "different", "no"}


class ModelIdentityError(RuntimeError):
    """The service response cannot prove it used the declared speaker model."""


def parse_label(value: str) -> bool | None:
    lowered = value.strip().lower()
    if lowered in TRUE_LABELS:
        return True
    if lowered in FALSE_LABELS:
        return False
    return None


@dataclass(frozen=True)
class Trial:
    trial_id: str
    label: bool
    enroll_key: str
    test_key: str


def iter_trials(path: Path) -> Iterator[Trial]:
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            fields = shlex.split(stripped)
            if len(fields) != 3:
                raise ValueError(f"Expected three columns at {path}:{line_number}: {stripped!r}")
            first = parse_label(fields[0])
            last = parse_label(fields[2])
            if first is not None and last is None:
                label, enroll, test = first, fields[1], fields[2]
            elif last is not None and first is None:
                label, enroll, test = last, fields[0], fields[1]
            else:
                raise ValueError(f"Cannot unambiguously locate label at {path}:{line_number}")
            trial_id = f"{line_number:08d}:{enroll}:{test}"
            yield Trial(trial_id, label, enroll, test)


def select_trials(path: Path, limit: int) -> tuple[int, list[Trial] | None]:
    """Return total count plus a bounded hash subset, or None for official order."""

    if limit == 0:
        count = sum(1 for _ in iter_trials(path))
        if count == 0:
            raise ValueError(f"No trials found in {path}")
        return count, None
    counter = [0]

    def counted() -> Iterator[Trial]:
        for trial in iter_trials(path):
            counter[0] += 1
            yield trial

    selected = heapq.nsmallest(limit, counted(), key=lambda trial: stable_hash_key(trial.trial_id))
    if counter[0] == 0:
        raise ValueError(f"No trials found in {path}")
    return counter[0], selected


class AudioResolver:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self._by_basename: dict[str, list[Path]] | None = None

    def resolve(self, key: str) -> Path:
        normalized = key.replace("\\", "/").lstrip("./")
        relative = Path(*normalized.split("/"))
        relatives = [relative]
        # 3D-Speaker's official trials use utterance IDs without the .wav
        # suffix, while CN-Celeb trials commonly carry relative file names.
        # Resolve both formats without rewriting the authoritative trial file.
        if not relative.suffix:
            relatives.extend(relative.with_suffix(ext) for ext in (".wav", ".flac", ".mp3"))
        candidates = [
            base / candidate
            for candidate in relatives
            for base in (self.root, self.root / "wav", self.root / "data", self.root / "eval", self.root / "test")
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        if self._by_basename is None:
            index: dict[str, list[Path]] = {}
            for path in self.root.rglob("*"):
                if path.is_file():
                    index.setdefault(path.name, []).append(path.resolve())
            self._by_basename = index
        lookup_names = [candidate.name for candidate in relatives]
        matches = [path for name in lookup_names for path in self._by_basename.get(name, [])]
        suffixes = [candidate.as_posix().lower() for candidate in relatives]
        suffix_matches = [path for path in matches if any(path.as_posix().lower().endswith(suffix) for suffix in suffixes)]
        if len(suffix_matches) == 1:
            return suffix_matches[0]
        if len(matches) == 1:
            return matches[0]
        raise FileNotFoundError(f"Cannot uniquely resolve trial audio {key!r} under {self.root}")


def cache_key(path: Path, *, audio_sha256: str | None = None) -> str:
    stat = path.stat()
    content_sha256 = audio_sha256 or file_sha256(path)
    return canonical_json_sha256(
        {
            "audio_sha256": content_sha256,
            "path": str(path.resolve()),
            "size": stat.st_size,
        }
    )


def reusable_embedding_record(
    record: dict[str, Any], *, expected_model_sha256: str
) -> bool:
    """Return true only for a complete successful embedding cache record."""

    if record.get("error") or not isinstance(record.get("cache_key"), str):
        return False
    if record.get("reported_model_sha256") != expected_model_sha256:
        return False
    if not isinstance(record.get("path"), str):
        return False
    audio_sha256 = record.get("audio_sha256")
    if (
        not isinstance(audio_sha256, str)
        or len(audio_sha256) != 64
        or any(ch not in "0123456789abcdef" for ch in audio_sha256.lower())
    ):
        return False
    audio_bytes = record.get("audio_bytes")
    if not isinstance(audio_bytes, int) or audio_bytes < 0:
        return False
    expected_key = canonical_json_sha256(
        {
            "audio_sha256": audio_sha256.lower(),
            "path": record["path"],
            "size": audio_bytes,
        }
    )
    if record["cache_key"] != expected_key:
        return False
    embedding = record.get("embedding")
    if not isinstance(embedding, list) or not embedding:
        return False
    if not all(isinstance(value, (int, float)) and math.isfinite(float(value)) for value in embedding):
        return False
    return record.get("embedding_dim") == len(embedding)


def fetch_embedding(
    path: Path,
    *,
    url: str,
    timeout: float,
    expected_cache_key: str | None = None,
    audio_sha256: str | None = None,
    expected_model_sha256: str,
) -> dict[str, Any]:
    content_sha256 = audio_sha256 or file_sha256(path)
    record: dict[str, Any] = {
        "path": str(path.resolve()),
        "cache_key": expected_cache_key or cache_key(path, audio_sha256=content_sha256),
        "audio_sha256": content_sha256,
        "audio_bytes": path.stat().st_size,
        "audio_seconds": None,
        "embedding": None,
        "embedding_dim": None,
        "reported_model_sha256": None,
        "reported_model_file": None,
        "latency_ms": 0.0,
        "http_status": None,
        "error": None,
        "response": None,
    }
    try:
        record["audio_seconds"] = audio_duration_seconds(path)
        result = post_multipart_file(url, path, timeout=timeout)
        record["latency_ms"] = result.elapsed_ms
        record["http_status"] = result.status
        record["response"] = result.payload if result.payload is not None else result.response_text
        payload = require_business_success(result)
        data = payload.get("data")
        metadata = data.get("model_metadata") if isinstance(data, dict) else None
        if not isinstance(metadata, dict):
            raise ModelIdentityError(
                "response data.model_metadata is missing; cannot authenticate the loaded model"
            )
        reported_sha256 = normalize_sha256(
            metadata.get("speaker_embedding_model_sha256", ""),
            field_name="response speaker_embedding_model_sha256",
        )
        record["reported_model_sha256"] = reported_sha256
        record["reported_model_file"] = metadata.get(
            "speaker_embedding_model_file"
        )
        if reported_sha256 != expected_model_sha256:
            raise ModelIdentityError(
                "service model SHA-256 mismatch: "
                f"reported={reported_sha256}, expected={expected_model_sha256}"
            )
        embedding = extract_embedding(payload)
        record["embedding"] = embedding
        record["embedding_dim"] = len(embedding)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--trials", required=True, type=Path)
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8088/avs/audio/v1/speaker/embedding",
        help="Speaker embedding multipart endpoint",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=0, help="0 means every official trial")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--p-target", type=float, default=0.01)
    parser.add_argument("--c-miss", type=float, default=1.0)
    parser.add_argument("--c-fa", type=float, default=1.0)
    parser.add_argument(
        "--model-sha256",
        required=True,
        help="SHA-256 of the exact speaker-embedding model loaded by the service",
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
    if args.limit < 0 or args.workers < 1:
        raise SystemExit("--limit must be >= 0 and --workers must be >= 1")
    try:
        model_sha256 = normalize_sha256(args.model_sha256, field_name="--model-sha256")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    service_version = args.service_version.strip()
    preprocessing_description = args.preprocessing_description.strip()
    if not service_version or not preprocessing_description:
        raise SystemExit("--service-version and --preprocessing-description must not be empty")
    benchmark_script_sha256 = file_sha256(Path(__file__).resolve())
    benchmark_common_sha256 = file_sha256(
        (SCRIPT_DIR / "benchmark_common.py").resolve()
    )
    root = args.dataset_root.resolve()
    trials_path = args.trials.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    available_trial_count, selected_subset = select_trials(trials_path, args.limit)

    def selected_trials() -> Iterator[Trial]:
        if selected_subset is not None:
            yield from selected_subset
        else:
            yield from iter_trials(trials_path)

    audio_keys: set[str] = set()
    selected_trial_count = 0
    for trial in selected_trials():
        audio_keys.add(trial.enroll_key)
        audio_keys.add(trial.test_key)
        selected_trial_count += 1
    resolver = AudioResolver(root)
    resolved: dict[str, Path] = {}
    resolution_errors: dict[str, str] = {}
    for key in sorted(audio_keys):
        try:
            resolved[key] = resolver.resolve(key)
        except Exception as exc:
            resolution_errors[key] = f"{type(exc).__name__}: {exc}"

    embedding_path = output_dir / "sv_embeddings.jsonl"
    embedding_manifest_path = output_dir / "sv_embedding_cache_manifest.json"
    score_path = output_dir / "sv_trial_scores.jsonl"
    score_csv_path = output_dir / "sv_trial_scores.csv"
    failure_path = output_dir / "sv_failures.jsonl"
    summary_path = output_dir / "sv_summary.json"
    trials_sha256 = file_sha256(trials_path)
    unique_paths = sorted(set(resolved.values()), key=lambda path: str(path).lower())
    audio_identities: dict[Path, dict[str, Any]] = {}
    for path in unique_paths:
        audio_sha256 = file_sha256(path)
        audio_identities[path] = {
            "audio_sha256": audio_sha256,
            "cache_key": cache_key(path, audio_sha256=audio_sha256),
            "path": str(path.resolve()),
            "size": path.stat().st_size,
        }
    audio_selection_identity = [audio_identities[path] for path in unique_paths]
    run_fingerprint = {
        "benchmark": "speaker verification public trials",
        "benchmark_common_sha256": benchmark_common_sha256,
        "benchmark_script_sha256": benchmark_script_sha256,
        "c_fa": args.c_fa,
        "c_miss": args.c_miss,
        "dataset_root": str(root),
        "endpoint": args.url,
        "failure_policy": "target=-1.000001; non-target=+1.000001",
        "limit": args.limit,
        "model_sha256": model_sha256,
        "p_target": args.p_target,
        "preprocessing_description": preprocessing_description,
        "resolution_error_keys": sorted(resolution_errors),
        "selected_audio_sha256": canonical_json_sha256(audio_selection_identity),
        "selected_trials": selected_trial_count,
        "service_version": service_version,
        "timeout_seconds": args.timeout,
        "trials_sha256": trials_sha256,
        "workers": args.workers,
    }
    run_manifest_path = output_dir / "sv_run_manifest.json"
    try:
        run_manifest = establish_run_manifest(
            run_manifest_path,
            run_fingerprint,
            resume=args.resume,
            protected_artifacts=(score_path, score_csv_path, failure_path, summary_path),
        )
        # The embedding cache has a protocol-independent identity, so the JSONL
        # plus this manifest can be copied to another 3D-Speaker protocol output
        # directory without mixing models or service preprocessing versions.
        embedding_cache_fingerprint = {
            "cache_record_schema": 2,
            "audio_identity_scheme": "SHA-256(content)+absolute-path+size",
            "cache_key_scheme": "SHA-256(canonical audio identity JSON)",
            "model_sha256": model_sha256,
            "preprocessing_description": preprocessing_description,
            "service_version": service_version,
        }
        embedding_manifest = establish_run_manifest(
            embedding_manifest_path,
            embedding_cache_fingerprint,
            resume=args.resume,
            protected_artifacts=(embedding_path,),
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not args.resume:
        atomic_write_jsonl(embedding_path, [])
    cached_records = load_jsonl(embedding_path) if args.resume else []
    valid_cached_records = [
        record
        for record in cached_records
        if reusable_embedding_record(
            record, expected_model_sha256=model_sha256
        )
    ]
    embeddings_by_cache_key = {record["cache_key"]: record for record in valid_cached_records}
    pending_paths = [
        path
        for path in unique_paths
        if audio_identities[path]["cache_key"] not in embeddings_by_cache_key
    ]
    selected_cached_count = len(unique_paths) - len(pending_paths)
    rejected_cached_count = len(cached_records) - len(valid_cached_records)
    print(
        f"SV trials={selected_trial_count} unique_audio={len(unique_paths)} "
        f"resumed={selected_cached_count} retried_or_invalid={rejected_cached_count} "
        f"pending={len(pending_paths)}",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                fetch_embedding,
                path,
                url=args.url,
                timeout=args.timeout,
                expected_cache_key=audio_identities[path]["cache_key"],
                audio_sha256=audio_identities[path]["audio_sha256"],
                expected_model_sha256=model_sha256,
            ): path
            for path in pending_paths
        }
        completed = 0
        for future in concurrent.futures.as_completed(futures):
            record = future.result()
            embeddings_by_cache_key[record["cache_key"]] = record
            completed += 1
            iter_progress(completed, len(pending_paths), "SV embeddings")
            if completed % 25 == 0:
                atomic_write_jsonl(
                    embedding_path,
                    sorted(
                        embeddings_by_cache_key.values(),
                        key=lambda cached: (str(cached.get("path", "")).lower(), cached["cache_key"]),
                    ),
                )

    embedding_records = [
        embeddings_by_cache_key[audio_identities[path]["cache_key"]]
        for path in unique_paths
    ]
    atomic_write_jsonl(
        embedding_path,
        sorted(
            embeddings_by_cache_key.values(),
            key=lambda cached: (str(cached.get("path", "")).lower(), cached["cache_key"]),
        ),
    )
    identity_failures = [
        record
        for record in embedding_records
        if str(record.get("error") or "").startswith("ModelIdentityError:")
    ]
    if identity_failures:
        sample = identity_failures[0]["error"]
        raise SystemExit(
            "Speaker-model identity verification failed for "
            f"{len(identity_failures)} response(s); refusing to score: {sample}"
        )
    by_path = {record["path"]: record for record in embedding_records}
    temporary_outputs: list[tuple[str, Path]] = []
    open_handles = []
    try:
        for destination in (score_path, score_csv_path, failure_path):
            fd, temporary_name = tempfile.mkstemp(
                prefix=f".{destination.name}.", suffix=".tmp", dir=output_dir
            )
            temporary_outputs.append((temporary_name, destination))
            encoding = "utf-8-sig" if destination.suffix == ".csv" else "utf-8"
            open_handles.append(os.fdopen(fd, "w", encoding=encoding, newline=""))
        score_jsonl, score_csv, failure_jsonl = open_handles
        csv_fields = [
            "trial_id",
            "label",
            "label_name",
            "enroll_key",
            "test_key",
            "score_raw",
            "score_eval",
            "failure_penalty",
            "error",
        ]
        csv_writer = csv.DictWriter(score_csv, fieldnames=csv_fields, extrasaction="ignore")
        csv_writer.writeheader()
        labels = bytearray()
        scores = array("d")
        failed_trial_count = 0
        scored_trial_count = 0
        for trial in selected_trials():
            enroll_path = resolved.get(trial.enroll_key)
            test_path = resolved.get(trial.test_key)
            error_parts: list[str] = []
            enroll_record = by_path.get(str(enroll_path)) if enroll_path else None
            test_record = by_path.get(str(test_path)) if test_path else None
            if trial.enroll_key in resolution_errors:
                error_parts.append(f"enroll resolution: {resolution_errors[trial.enroll_key]}")
            if trial.test_key in resolution_errors:
                error_parts.append(f"test resolution: {resolution_errors[trial.test_key]}")
            if enroll_record and enroll_record.get("error"):
                error_parts.append(f"enroll embedding: {enroll_record['error']}")
            if test_record and test_record.get("error"):
                error_parts.append(f"test embedding: {test_record['error']}")
            raw_score: float | None = None
            if not error_parts and enroll_record and test_record:
                try:
                    raw_score = cosine_similarity(enroll_record["embedding"], test_record["embedding"])
                except Exception as exc:
                    error_parts.append(f"score: {type(exc).__name__}: {exc}")
            evaluation_score = raw_score
            failure_penalty = False
            if evaluation_score is None:
                evaluation_score = -1.000001 if trial.label else 1.000001
                failure_penalty = True
            record = {
                "trial_id": trial.trial_id,
                "label": 1 if trial.label else 0,
                "label_name": "target" if trial.label else "non-target",
                "enroll_key": trial.enroll_key,
                "test_key": trial.test_key,
                "enroll_path": str(enroll_path) if enroll_path else None,
                "test_path": str(test_path) if test_path else None,
                "score_raw": raw_score,
                "score_eval": evaluation_score,
                "failure_penalty": failure_penalty,
                "error": "; ".join(error_parts) or None,
            }
            encoded = json.dumps(record, ensure_ascii=False, sort_keys=True)
            score_jsonl.write(encoded + "\n")
            csv_writer.writerow(record)
            if record["error"]:
                failure_jsonl.write(encoded + "\n")
                failed_trial_count += 1
            labels.append(1 if trial.label else 0)
            scores.append(float(evaluation_score))
            scored_trial_count += 1
            if scored_trial_count == selected_trial_count or scored_trial_count % 100_000 == 0:
                print(f"[SV trials] {scored_trial_count}/{selected_trial_count}", flush=True)
        for handle in open_handles:
            handle.flush()
            handle.close()
        open_handles.clear()
        for temporary_name, destination in temporary_outputs:
            os.replace(temporary_name, destination)
        temporary_outputs.clear()
    finally:
        for handle in open_handles:
            handle.close()
        for temporary_name, _ in temporary_outputs:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)

    metrics = verification_metrics(
        labels,
        scores,
        p_target=args.p_target,
        c_miss=args.c_miss,
        c_fa=args.c_fa,
    )
    failed_embeddings = [record for record in embedding_records if record.get("error")]
    reported_model_hashes = sorted(
        {
            str(record["reported_model_sha256"])
            for record in embedding_records
            if record.get("reported_model_sha256")
        }
    )
    reported_model_files = sorted(
        {
            str(record["reported_model_file"])
            for record in embedding_records
            if record.get("reported_model_file")
        }
    )
    summary = {
        "benchmark": "speaker verification public trials",
        "benchmark_common_sha256": benchmark_common_sha256,
        "benchmark_script_sha256": benchmark_script_sha256,
        "created_at_utc": utc_now_iso(),
        "run_manifest_path": str(run_manifest_path),
        "run_fingerprint_sha256": run_manifest["fingerprint_sha256"],
        "embedding_cache_manifest_path": str(embedding_manifest_path),
        "embedding_cache_fingerprint_sha256": embedding_manifest["fingerprint_sha256"],
        "model_sha256": model_sha256,
        "service_reported_model_sha256_values": reported_model_hashes,
        "service_reported_model_files": reported_model_files,
        "service_version": service_version,
        "preprocessing_description": preprocessing_description,
        "dataset_root": str(root),
        "trials_path": str(trials_path),
        "trials_sha256": trials_sha256,
        "endpoint": args.url,
        "available_trials": available_trial_count,
        "selected_trials": scored_trial_count,
        "target_trials": metrics.target_trials,
        "non_target_trials": metrics.non_target_trials,
        "unique_audio": len(unique_paths),
        "embedding_failures": len(failed_embeddings) + len(resolution_errors),
        "trial_failures": failed_trial_count,
        "failure_policy": "target score=-1.000001; non-target score=+1.000001 (worst-case, not skipped)",
        "eer": metrics.eer,
        "eer_percent": metrics.eer * 100,
        "eer_threshold": metrics.eer_threshold,
        "dcf_raw": metrics.min_dcf,
        "official_min_dcf": metrics.min_dcf_normalized,
        "min_dcf": metrics.min_dcf,
        "min_dcf_normalized": metrics.min_dcf_normalized,
        "min_dcf_threshold": metrics.min_dcf_threshold,
        "p_target": args.p_target,
        "c_miss": args.c_miss,
        "c_fa": args.c_fa,
        "metric_comparability": (
            "official EER/minDCF comparable: zero embedding, resolution, and trial failures"
            if not failed_embeddings and not resolution_errors and failed_trial_count == 0
            else "penalized service-level metrics; nonzero failures prevent direct official model comparison"
        ),
        "environment": platform_manifest(),
    }
    atomic_write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
