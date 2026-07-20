from __future__ import annotations

import csv
import hashlib
import http.client
import json
import math
import mimetypes
import os
import tempfile
import time
import unicodedata
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence
from urllib.parse import urlsplit


SUCCESS_CODES = {0, 200, "0", "200"}
RUN_MANIFEST_SCHEMA_VERSION = 1


def utc_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
                handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_write_csv(path: Path, records: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not Path(path).exists():
        return []
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    return records


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    """Hash a JSON-compatible value with a stable, whitespace-free encoding."""

    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def normalize_sha256(value: str, *, field_name: str = "SHA-256") -> str:
    """Validate and normalize a user-supplied SHA-256 fingerprint."""

    normalized = str(value or "").strip().lower()
    if len(normalized) != 64 or any(ch not in "0123456789abcdef" for ch in normalized):
        raise ValueError(f"{field_name} must contain exactly 64 hexadecimal characters")
    return normalized


def establish_run_manifest(
    path: Path,
    fingerprint: Mapping[str, Any],
    *,
    resume: bool,
    protected_artifacts: Iterable[Path] = (),
) -> dict[str, Any]:
    """Create or validate the immutable identity of a benchmark run.

    A resume is rejected before network work begins when an existing manifest
    does not match.  Legacy output without a manifest is also rejected rather
    than silently mixing records produced by an unknown model or service.
    """

    path = Path(path)
    normalized_fingerprint = json.loads(
        json.dumps(fingerprint, ensure_ascii=False, sort_keys=True)
    )
    fingerprint_sha256 = canonical_json_sha256(normalized_fingerprint)
    expected = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "fingerprint_sha256": fingerprint_sha256,
        "fingerprint": normalized_fingerprint,
    }
    if resume and path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot read run manifest {path}: {exc}") from exc
        existing_fingerprint = existing.get("fingerprint")
        existing_hash = existing.get("fingerprint_sha256")
        if (
            existing.get("schema_version") != RUN_MANIFEST_SCHEMA_VERSION
            or existing_fingerprint != normalized_fingerprint
            or existing_hash != fingerprint_sha256
            or canonical_json_sha256(existing_fingerprint) != fingerprint_sha256
        ):
            raise ValueError(
                f"Run fingerprint mismatch for --resume at {path}. "
                f"existing={existing_hash!r}, requested={fingerprint_sha256!r}. "
                "Use the original model/service/dataset settings or a new output directory."
            )
        return existing

    protected = [Path(candidate) for candidate in protected_artifacts]
    if resume and any(candidate.exists() for candidate in protected):
        found = ", ".join(str(candidate) for candidate in protected if candidate.exists())
        raise ValueError(
            f"Cannot safely resume legacy output without {path}; existing artifacts: {found}"
        )

    manifest = {
        **expected,
        "created_at_utc": utc_now_iso(),
    }
    atomic_write_json(path, manifest)
    return manifest


def stable_hash_key(value: str) -> tuple[str, str]:
    return hashlib.sha256(value.encode("utf-8")).hexdigest(), value


def normalize_asr_text(text: str) -> str:
    """AISHELL scoring normalization fixed by the phase-three report.

    It performs NFKC, ASCII lower-casing, and removes Unicode whitespace and
    punctuation. It intentionally does not convert simplified/traditional
    Chinese, numbers, or homophones.
    """

    normalized = unicodedata.normalize("NFKC", text or "")
    normalized = "".join(ch.lower() if ch.isascii() else ch for ch in normalized)
    return "".join(
        ch
        for ch in normalized
        if not ch.isspace() and not unicodedata.category(ch).startswith("P")
    )


@dataclass(frozen=True)
class EditCounts:
    substitutions: int
    deletions: int
    insertions: int
    reference_length: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        if self.reference_length == 0:
            return 0.0 if self.errors == 0 else math.inf
        return self.errors / self.reference_length


def edit_counts(reference: Sequence[Any], hypothesis: Sequence[Any]) -> EditCounts:
    """Levenshtein S/D/I counts with deterministic tie-breaking."""

    n, m = len(reference), len(hypothesis)
    distance = [[0] * (m + 1) for _ in range(n + 1)]
    operation = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        distance[i][0] = i
        operation[i][0] = "D"
    for j in range(1, m + 1):
        distance[0][j] = j
        operation[0][j] = "I"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                distance[i][j] = distance[i - 1][j - 1]
                operation[i][j] = "="
                continue
            candidates = (
                (distance[i - 1][j - 1] + 1, 0, "S"),
                (distance[i - 1][j] + 1, 1, "D"),
                (distance[i][j - 1] + 1, 2, "I"),
            )
            best = min(candidates)
            distance[i][j], _, operation[i][j] = best

    substitutions = deletions = insertions = 0
    i, j = n, m
    while i or j:
        op = operation[i][j]
        if op == "=":
            i -= 1
            j -= 1
        elif op == "S":
            substitutions += 1
            i -= 1
            j -= 1
        elif op == "D":
            deletions += 1
            i -= 1
        elif op == "I":
            insertions += 1
            j -= 1
        else:
            raise RuntimeError(f"Broken Levenshtein backtrace at ({i}, {j})")
    return EditCounts(substitutions, deletions, insertions, n)


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError(f"Embedding dimensions differ: {len(left)} != {len(right)}")
    if not left:
        raise ValueError("Embeddings must not be empty")
    dot = sum(float(a) * float(b) for a, b in zip(left, right))
    norm_left = math.sqrt(sum(float(a) * float(a) for a in left))
    norm_right = math.sqrt(sum(float(b) * float(b) for b in right))
    if norm_left <= 0 or norm_right <= 0:
        raise ValueError("Zero-norm embedding")
    score = dot / (norm_left * norm_right)
    return max(-1.0, min(1.0, score))


def decide_same_speaker(score: float, threshold: float) -> bool:
    if not math.isfinite(score) or not math.isfinite(threshold):
        raise ValueError("Score and threshold must be finite")
    return score >= threshold


@dataclass(frozen=True)
class VerificationMetrics:
    eer: float
    eer_threshold: float
    min_dcf: float
    min_dcf_normalized: float
    min_dcf_threshold: float
    target_trials: int
    non_target_trials: int


def verification_metrics(
    labels: Sequence[bool],
    scores: Sequence[float],
    *,
    p_target: float = 0.01,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
) -> VerificationMetrics:
    if len(labels) != len(scores) or not labels:
        raise ValueError("labels and scores must have the same non-zero length")
    if not 0 < p_target < 1:
        raise ValueError("p_target must be in (0, 1)")
    # CN-Celeb1 v2 has 3,604,800 trials. NumPy keeps the scores, labels,
    # ordering, and cumulative counts in compact typed arrays instead of
    # allocating millions of Python tuples/lists.
    try:
        import numpy as np  # type: ignore

        score_array = np.asarray(scores, dtype=np.float64)
        label_array = np.asarray(labels, dtype=np.bool_)
        if score_array.ndim != 1 or label_array.ndim != 1:
            raise ValueError("labels and scores must be one-dimensional")
        if not bool(np.isfinite(score_array).all()):
            raise ValueError("All verification scores must be finite")
        targets = int(label_array.sum())
        non_targets = int(len(label_array) - targets)
        if not targets or not non_targets:
            raise ValueError("Both target and non-target trials are required")
        order = np.argsort(-score_array, kind="stable")
        sorted_scores = score_array[order]
        sorted_labels = label_array[order]
        cumulative_targets = np.cumsum(sorted_labels, dtype=np.int64)
        group_ends = np.flatnonzero(
            np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
        )
        thresholds = sorted_scores[group_ends]
        accepted = group_ends.astype(np.int64) + 1
        accepted_targets = cumulative_targets[group_ends]
        fnr = (targets - accepted_targets) / targets
        fpr = (accepted - accepted_targets) / non_targets
        thresholds = np.r_[sorted_scores[0] + 1e-12, thresholds]
        fnr = np.r_[1.0, fnr]
        fpr = np.r_[0.0, fpr]
        differences = fnr - fpr
        exact = np.flatnonzero(differences == 0)
        if len(exact):
            index = int(exact[0])
            eer = float(fnr[index])
            eer_threshold = float(thresholds[index])
        else:
            crossings = np.flatnonzero(
                (differences[:-1] > 0) & (differences[1:] < 0)
            )
            if not len(crossings):
                index = int(np.argmin(np.abs(differences)))
                eer = float((fnr[index] + fpr[index]) / 2)
                eer_threshold = float(thresholds[index])
            else:
                index = int(crossings[0])
                left_difference = float(differences[index])
                right_difference = float(differences[index + 1])
                weight = left_difference / (left_difference - right_difference)
                eer = float(fnr[index] + weight * (fnr[index + 1] - fnr[index]))
                eer_threshold = float(
                    thresholds[index]
                    + weight * (thresholds[index + 1] - thresholds[index])
                )
        dcf = c_miss * fnr * p_target + c_fa * fpr * (1 - p_target)
        best_index = int(np.argmin(dcf))
        best_dcf = float(dcf[best_index])
        normalization = min(c_miss * p_target, c_fa * (1 - p_target))
        return VerificationMetrics(
            eer=eer,
            eer_threshold=eer_threshold,
            min_dcf=best_dcf,
            min_dcf_normalized=best_dcf / normalization,
            min_dcf_threshold=float(thresholds[best_index]),
            target_trials=targets,
            non_target_trials=non_targets,
        )
    except ImportError:
        pass

    pairs = [(bool(label), float(score)) for label, score in zip(labels, scores)]
    if any(not math.isfinite(score) for _, score in pairs):
        raise ValueError("All verification scores must be finite")
    targets = sum(label for label, _ in pairs)
    non_targets = len(pairs) - targets
    if not targets or not non_targets:
        raise ValueError("Both target and non-target trials are required")

    # Threshold is inclusive: score >= threshold means accept. Begin above the
    # maximum score (accept none), then include each tied score as one group.
    grouped: dict[float, list[bool]] = {}
    for label, score in pairs:
        grouped.setdefault(score, []).append(label)
    ordered_scores = sorted(grouped, reverse=True)
    points: list[tuple[float, float, float]] = [(ordered_scores[0] + 1e-12, 1.0, 0.0)]
    accepted_target = accepted_non_target = 0
    for threshold in ordered_scores:
        group = grouped[threshold]
        accepted_target += sum(group)
        accepted_non_target += len(group) - sum(group)
        fnr = (targets - accepted_target) / targets
        fpr = accepted_non_target / non_targets
        points.append((threshold, fnr, fpr))

    eer = 1.0
    eer_threshold = points[0][0]
    for index, current in enumerate(points):
        threshold, fnr, fpr = current
        difference = fnr - fpr
        if difference == 0:
            eer = fnr
            eer_threshold = threshold
            break
        if index == 0:
            continue
        previous_threshold, previous_fnr, previous_fpr = points[index - 1]
        previous_difference = previous_fnr - previous_fpr
        if previous_difference >= 0 >= difference:
            denominator = previous_difference - difference
            weight = 0.0 if denominator == 0 else previous_difference / denominator
            eer = previous_fnr + weight * (fnr - previous_fnr)
            if math.isfinite(previous_threshold):
                eer_threshold = previous_threshold + weight * (threshold - previous_threshold)
            else:
                eer_threshold = threshold
            break

    normalization = min(c_miss * p_target, c_fa * (1 - p_target))
    best_dcf = math.inf
    best_threshold = points[0][0]
    for threshold, fnr, fpr in points:
        dcf = c_miss * fnr * p_target + c_fa * fpr * (1 - p_target)
        if dcf < best_dcf:
            best_dcf = dcf
            best_threshold = threshold
    return VerificationMetrics(
        eer=eer,
        eer_threshold=eer_threshold,
        min_dcf=best_dcf,
        min_dcf_normalized=best_dcf / normalization,
        min_dcf_threshold=best_threshold,
        target_trials=targets,
        non_target_trials=non_targets,
    )


def audio_duration_seconds(path: Path) -> float:
    path = Path(path)
    try:
        with wave.open(str(path), "rb") as wav:
            return wav.getnframes() / wav.getframerate()
    except (wave.Error, EOFError):
        try:
            import soundfile as sf  # type: ignore

            info = sf.info(str(path))
            return float(info.frames) / float(info.samplerate)
        except Exception as exc:
            raise ValueError(f"Cannot determine audio duration for {path}: {exc}") from exc


@dataclass(frozen=True)
class HTTPResult:
    status: int
    elapsed_ms: float
    payload: Any
    response_text: str


def post_multipart_file(
    url: str,
    file_path: Path,
    *,
    file_field: str = "file",
    fields: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = 300.0,
) -> HTTPResult:
    """Stream a multipart upload with only the Python standard library."""

    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Unsupported URL: {url}")
    boundary = f"----cube-audio-{uuid.uuid4().hex}"
    crlf = b"\r\n"
    preamble = bytearray()
    for name, value in (fields or {}).items():
        if value is None:
            continue
        preamble.extend(f"--{boundary}\r\n".encode("ascii"))
        preamble.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        if isinstance(value, bool):
            value = "true" if value else "false"
        preamble.extend(str(value).encode("utf-8"))
        preamble.extend(crlf)
    safe_name = Path(file_path).name.replace('"', "_")
    content_type = mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
    preamble.extend(f"--{boundary}\r\n".encode("ascii"))
    preamble.extend(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{safe_name}"\r\n'.encode("utf-8")
    )
    preamble.extend(f"Content-Type: {content_type}\r\n\r\n".encode("ascii"))
    epilogue = f"\r\n--{boundary}--\r\n".encode("ascii")
    content_length = len(preamble) + Path(file_path).stat().st_size + len(epilogue)
    target = parsed.path or "/"
    if parsed.query:
        target += "?" + parsed.query
    connection_class = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    connection = connection_class(parsed.hostname, parsed.port, timeout=timeout)
    started = time.perf_counter()
    try:
        connection.putrequest("POST", target)
        connection.putheader("Content-Type", f"multipart/form-data; boundary={boundary}")
        connection.putheader("Content-Length", str(content_length))
        connection.putheader("Accept", "application/json")
        for name, value in (headers or {}).items():
            connection.putheader(str(name), str(value))
        connection.endheaders()
        connection.send(preamble)
        with Path(file_path).open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                connection.send(chunk)
        connection.send(epilogue)
        response = connection.getresponse()
        body = response.read()
        elapsed_ms = (time.perf_counter() - started) * 1000
        text = body.decode("utf-8", errors="replace")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            payload = None
        return HTTPResult(response.status, elapsed_ms, payload, text)
    finally:
        connection.close()


def require_business_success(result: HTTPResult) -> Any:
    if not 200 <= result.status < 300:
        raise RuntimeError(f"HTTP {result.status}: {result.response_text[:1000]}")
    if not isinstance(result.payload, Mapping):
        raise RuntimeError(f"Response is not a JSON object: {result.response_text[:1000]}")
    code = result.payload.get("code")
    if code not in SUCCESS_CODES:
        raise RuntimeError(f"Business error {code}: {result.payload.get('message', '')}")
    return result.payload


def _as_items(data: Any) -> list[Mapping[str, Any]]:
    if data is None:
        return []
    if isinstance(data, Mapping):
        for key in ("result", "results", "items"):
            if key in data and isinstance(data[key], (list, Mapping)):
                return _as_items(data[key])
        return [data]
    if isinstance(data, list):
        return [item for item in data if isinstance(item, Mapping)]
    return []


def extract_recognition(payload: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]], bool]:
    items = _as_items(payload.get("data", payload))
    texts: list[str] = []
    segments: list[dict[str, Any]] = []
    no_speech = False
    for item in items:
        text = item.get("text")
        if isinstance(text, str) and text:
            texts.append(text)
        no_speech = no_speech or bool(item.get("no_speech"))
        raw_segments = item.get("segments")
        if not isinstance(raw_segments, list):
            raw_segments = item.get("sentence_info")
        if isinstance(raw_segments, list):
            segments.extend(dict(segment) for segment in raw_segments if isinstance(segment, Mapping))
    return "".join(texts), segments, no_speech


def extract_embedding(payload: Mapping[str, Any]) -> list[float]:
    candidates: list[Any] = [payload.get("embedding")]
    data = payload.get("data")
    candidates.append(data)
    if isinstance(data, Mapping):
        candidates.extend([data.get("embedding"), data.get("vector")])
    elif isinstance(data, list):
        if data and all(isinstance(value, (int, float)) for value in data):
            candidates.append(data)
        for item in data:
            if isinstance(item, Mapping):
                candidates.extend([item.get("embedding"), item.get("vector")])
    for candidate in candidates:
        if isinstance(candidate, list) and candidate and all(isinstance(value, (int, float)) for value in candidate):
            vector = [float(value) for value in candidate]
            if all(math.isfinite(value) for value in vector):
                return vector
    raise ValueError("No finite embedding vector found in response")


def iter_progress(completed: int, total: int, label: str, *, every: int = 25) -> None:
    if completed == 1 or completed == total or completed % every == 0:
        print(f"[{label}] {completed}/{total}", flush=True)


def platform_manifest() -> dict[str, Any]:
    import platform
    import sys

    return {
        "created_at_utc": utc_now_iso(),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
