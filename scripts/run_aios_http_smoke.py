#!/usr/bin/env python3
"""Call the legacy AIOS recognition endpoint and verify its exact JSON contract."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from benchmark_common import (  # noqa: E402
    atomic_write_json,
    audio_duration_seconds,
    file_sha256,
    post_multipart_file,
    utc_now_iso,
)


DEFAULT_URL = "http://192.168.3.146:8088/avs/audio/v1/recognition"
TOP_LEVEL_FIELDS = {"code", "message", "data"}
DATA_FIELDS = {"key", "text", "start", "end", "sentence_info"}
SENTENCE_FIELDS = {"text", "start", "end", "spk"}


class ContractError(ValueError):
    """The HTTP response does not match the original AIOS JSON contract."""


def _require_exact_keys(value: Mapping[str, Any], expected: set[str], location: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ContractError(
            f"{location} fields differ: missing={missing or '[]'}, extra={extra or '[]'}"
        )


def _require_plain_int(value: Any, location: str) -> int:
    if type(value) is not int:
        raise ContractError(f"{location} must be an integer, got {type(value).__name__}")
    return value


def validate_legacy_aios_response(payload: Any) -> dict[str, int]:
    """Validate the exact legacy response shape and return useful counts."""

    if not isinstance(payload, Mapping):
        raise ContractError("response must be a JSON object")
    _require_exact_keys(payload, TOP_LEVEL_FIELDS, "response")

    if type(payload["code"]) is not int or payload["code"] != 200:
        raise ContractError(f"response.code must be integer 200, got {payload['code']!r}")
    if not isinstance(payload["message"], str):
        raise ContractError("response.message must be a string")

    data = payload["data"]
    if not isinstance(data, list):
        raise ContractError("response.data must be a list")
    if len(data) != 1:
        raise ContractError(
            "response.data must contain exactly one logical result for the "
            f"uploaded audio, got {len(data)}"
        )

    sentence_count = 0
    speaker_ids: set[int] = set()
    for data_index, item in enumerate(data):
        item_location = f"response.data[{data_index}]"
        if not isinstance(item, Mapping):
            raise ContractError(f"{item_location} must be an object")
        _require_exact_keys(item, DATA_FIELDS, item_location)
        if not isinstance(item["key"], str):
            raise ContractError(f"{item_location}.key must be a string")
        if not isinstance(item["text"], str):
            raise ContractError(f"{item_location}.text must be a string")
        item_start = _require_plain_int(item["start"], f"{item_location}.start")
        item_end = _require_plain_int(item["end"], f"{item_location}.end")
        if item_start < 0 or item_end < item_start:
            raise ContractError(
                f"{item_location} has invalid time range [{item_start}, {item_end}]"
            )

        sentences = item["sentence_info"]
        if not isinstance(sentences, list):
            raise ContractError(f"{item_location}.sentence_info must be a list")
        for sentence_index, sentence in enumerate(sentences):
            sentence_location = (
                f"{item_location}.sentence_info[{sentence_index}]"
            )
            if not isinstance(sentence, Mapping):
                raise ContractError(f"{sentence_location} must be an object")
            _require_exact_keys(sentence, SENTENCE_FIELDS, sentence_location)
            if not isinstance(sentence["text"], str):
                raise ContractError(f"{sentence_location}.text must be a string")
            start = _require_plain_int(sentence["start"], f"{sentence_location}.start")
            end = _require_plain_int(sentence["end"], f"{sentence_location}.end")
            speaker = _require_plain_int(sentence["spk"], f"{sentence_location}.spk")
            if start < 0 or end < start:
                raise ContractError(
                    f"{sentence_location} has invalid time range [{start}, {end}]"
                )
            sentence_count += 1
            speaker_ids.add(speaker)

    return {
        "data_items": len(data),
        "sentences": sentence_count,
        "distinct_speaker_ids": len(speaker_ids),
    }


def _default_output(audio_path: Path) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_stem = "".join(
        char if char.isalnum() or char in {"-", "_"} else "_"
        for char in audio_path.stem
    )
    return (
        Path("artifacts")
        / "aios-http-smoke"
        / f"{timestamp}_{safe_stem or 'audio'}.json"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Upload one audio file to POST /avs/audio/v1/recognition, record "
            "latency/RTF/full JSON, and enforce the exact legacy AIOS response."
        )
    )
    parser.add_argument(
        "--audio",
        required=True,
        type=Path,
        help="Audio file to upload",
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_URL,
        help=f"Full recognition endpoint (default: {DEFAULT_URL})",
    )
    parser.add_argument(
        "--hotwords",
        help="Optional comma/Chinese-punctuation separated contextual hotwords",
    )
    parser.add_argument(
        "--language",
        help="Optional language hint, for example zh-CN; omitted by default",
    )
    parser.add_argument(
        "--access-code",
        help="Optional X-Cube-Access-Code header for protected deployments",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=7200.0,
        help="Whole HTTP request timeout in seconds (default: 7200)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Result JSON path; defaults under artifacts/aios-http-smoke/",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    audio_path = args.audio.expanduser().resolve()
    if not audio_path.is_file():
        raise SystemExit(f"Audio file does not exist: {audio_path}")
    if args.timeout <= 0:
        raise SystemExit("--timeout must be greater than zero")
    if not args.url.rstrip("/").endswith("/avs/audio/v1/recognition"):
        raise SystemExit(
            "--url must be the full /avs/audio/v1/recognition endpoint"
        )

    output_path = (args.output or _default_output(audio_path)).expanduser().resolve()
    fields: dict[str, str] = {}
    if args.hotwords:
        fields["hotwords"] = args.hotwords
    if args.language:
        fields["language"] = args.language
    headers = (
        {"X-Cube-Access-Code": args.access_code} if args.access_code else None
    )

    duration: float | None = None
    duration_warning: str | None = None
    try:
        duration = audio_duration_seconds(audio_path)
    except Exception as exc:
        duration_warning = f"{type(exc).__name__}: {exc}"

    record: dict[str, Any] = {
        "schema_version": 1,
        "started_at_utc": utc_now_iso(),
        "request": {
            "method": "POST",
            "url": args.url,
            "audio_path": str(audio_path),
            "audio_bytes": audio_path.stat().st_size,
            "audio_sha256": file_sha256(audio_path),
            "form_fields": fields,
            "timeout_seconds": args.timeout,
            "access_code_sent": bool(args.access_code),
        },
        "metrics": {
            "audio_duration_seconds": duration,
            "elapsed_seconds": None,
            "rtf": None,
            "duration_warning": duration_warning,
        },
        "http_status": None,
        "contract_validation": {
            "passed": False,
            "error": None,
            "counts": None,
        },
        "response_json": None,
        "response_text": None,
        "request_error": None,
    }

    exit_code = 1
    try:
        result = post_multipart_file(
            args.url,
            audio_path,
            fields=fields,
            headers=headers,
            timeout=args.timeout,
        )
        elapsed_seconds = result.elapsed_ms / 1000.0
        record["http_status"] = result.status
        record["metrics"]["elapsed_seconds"] = elapsed_seconds
        if duration and duration > 0:
            record["metrics"]["rtf"] = elapsed_seconds / duration
        record["response_json"] = result.payload
        record["response_text"] = result.response_text

        if not 200 <= result.status < 300:
            raise ContractError(f"HTTP status must be 2xx, got {result.status}")
        counts = validate_legacy_aios_response(result.payload)
        record["contract_validation"] = {
            "passed": True,
            "error": None,
            "counts": counts,
        }
        exit_code = 0
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, ContractError):
            record["contract_validation"]["error"] = error
        else:
            record["request_error"] = error
            exit_code = 2
    finally:
        record["finished_at_utc"] = utc_now_iso()
        atomic_write_json(output_path, record)

    print(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True))
    print(f"\n记录文件：{output_path}")
    if exit_code == 0:
        metrics = record["metrics"]
        print(
            "AIOS HTTP 合同验证通过；"
            f"耗时={metrics['elapsed_seconds']:.3f}s，"
            f"RTF={metrics['rtf'] if metrics['rtf'] is not None else '不可计算'}"
        )
    elif exit_code == 1:
        print(
            f"AIOS HTTP 合同验证失败："
            f"{record['contract_validation']['error']}",
            file=sys.stderr,
        )
    else:
        print(f"HTTP 请求失败：{record['request_error']}", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
