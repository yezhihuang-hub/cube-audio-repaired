"""Verify the exact production Sherpa Qwen3-ASR and speaker-model payload."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
QWEN_METADATA = {
    "backend": "sherpa-onnx",
    "repo_id": "zengshuishui/Qwen3-ASR-onnx",
    "revision": "9c182309f7bb075f241424441add9e16c5086dfb",
    "model_subdir": "model_0.6B",
    "precision": "fp32",
    "format": "onnx-external-data",
}
QWEN_PREFIX = "sherpa-onnx-qwen3-asr-0.6B-fp32/model_0.6B"

# path: (bytes, SHA-256, ModelScope source path or None)
MODEL_CONTRACT: dict[str, tuple[int, str, str | None]] = {
    f"{QWEN_PREFIX}/conv_frontend.onnx": (
        44_148_281,
        "d22dc4423e0940e49884e903d2ea2f7e5567c14fc1aed97e4e26d6b8f208ef9e",
        "model_0.6B/conv_frontend.onnx",
    ),
    f"{QWEN_PREFIX}/encoder.onnx": (
        5_594_598,
        "710609f285ce160f55acd346648010a2daa14fa7d6703fd1d30a12a994d0d637",
        "model_0.6B/encoder.onnx",
    ),
    f"{QWEN_PREFIX}/encoder.onnx.data": (
        701_367_808,
        "3082f026bf9c18b3ce1ba5408a18014b659c6dd2ff020e5ac34d8abdb50489b2",
        "model_0.6B/encoder.onnx.data",
    ),
    f"{QWEN_PREFIX}/decoder.onnx": (
        843_211,
        "cec03c39c09177b4ab33fde06e5e12d9f225214b7a0cf82ac9823f2e954f5a68",
        "model_0.6B/decoder.onnx",
    ),
    f"{QWEN_PREFIX}/decoder.onnx.data": (
        3_006_500_864,
        "2d86c0640759029532d224922a4248e07dace21887dda8dff63ffd7b61d8eae0",
        "model_0.6B/decoder.onnx.data",
    ),
    f"{QWEN_PREFIX}/tokenizer/merges.txt": (
        1_671_853,
        "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
        "tokenizer/merges.txt",
    ),
    f"{QWEN_PREFIX}/tokenizer/tokenizer_config.json": (
        12_487,
        "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c",
        "tokenizer/tokenizer_config.json",
    ),
    f"{QWEN_PREFIX}/tokenizer/vocab.json": (
        2_776_833,
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
        "tokenizer/vocab.json",
    ),
    "sherpa-onnx-pyannote-segmentation-3-0/model.onnx": (
        5_992_913,
        "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
        None,
    ),
    "3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx": (
        116_058_710,
        "19547e85b6c14ec44b8add4e7cb9ce353c7e995d4f1c9ffd408176ac3a2d6895",
        None,
    ),
    "silero_vad.onnx": (
        643_854,
        "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
        None,
    ),
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_relative(value: Any) -> str:
    return str(value or "").replace("\\", "/")


def _manifest_entry_matches(
    entry: dict[str, Any],
    *,
    path: str,
    expected_bytes: int,
    expected_sha256: str,
    expected_source: str | None,
) -> bool:
    if _normalized_relative(entry.get("path")) != path:
        return False
    if entry.get("required") is not True:
        return False
    if entry.get("bytes") != expected_bytes:
        return False
    if str(entry.get("sha256", "")).lower() != expected_sha256:
        return False
    actual_source = entry.get("source_path")
    if expected_source is None:
        return actual_source is None
    return _normalized_relative(actual_source) == expected_source


def verify_file(
    root: Path,
    *,
    relative: str,
    expected_bytes: int,
    expected_sha256: str,
    manifest_ok: bool,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "path": relative,
        "required": True,
        "expected_bytes": expected_bytes,
        "expected_sha256": expected_sha256,
        "manifest_ok": manifest_ok,
    }
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        record["status"] = "invalid_path"
        return record
    if not manifest_ok:
        record["status"] = "manifest_mismatch"
        return record
    if not candidate.is_file():
        record["status"] = "missing"
        return record
    actual_bytes = candidate.stat().st_size
    record["bytes"] = actual_bytes
    if actual_bytes != expected_bytes:
        record["status"] = "size_mismatch"
        return record
    actual_hash = file_sha256(candidate)
    record["actual_sha256"] = actual_hash
    record["status"] = (
        "verified" if actual_hash == expected_sha256 else "hash_mismatch"
    )
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-root",
        type=Path,
        default=PROJECT_ROOT / "assets" / "models" / "extracted",
    )
    parser.add_argument("--json", action="store_true", help="emit one JSON object")
    args = parser.parse_args()
    root = args.model_root.resolve()
    manifest_path = root / "MODEL_MANIFEST.json"

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        raw_entries = manifest["files"]
        if not isinstance(raw_entries, list):
            raise TypeError("files must be a list")
        if any(not isinstance(item, dict) for item in raw_entries):
            raise TypeError("every files item must be an object")
    except Exception as exc:
        result = {
            "schema_version": 1,
            "model_root": str(root),
            "passed": False,
            "error": f"invalid manifest: {type(exc).__name__}: {exc}",
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1

    entries: dict[str, dict[str, Any]] = {}
    duplicate_paths: list[str] = []
    for item in raw_entries:
        relative = _normalized_relative(item.get("path"))
        if relative in entries:
            duplicate_paths.append(relative)
        entries[relative] = item

    metadata_ok = (
        manifest.get("schema_version") == 1
        and manifest.get("qwen3_asr") == QWEN_METADATA
    )
    exact_file_set = (
        not duplicate_paths and set(entries) == set(MODEL_CONTRACT)
    )
    entry_contract: dict[str, bool] = {}
    for relative, (
        expected_bytes,
        expected_sha256,
        expected_source,
    ) in MODEL_CONTRACT.items():
        entry = entries.get(relative)
        entry_contract[relative] = bool(
            entry
            and _manifest_entry_matches(
                entry,
                path=relative,
                expected_bytes=expected_bytes,
                expected_sha256=expected_sha256,
                expected_source=expected_source,
            )
        )
    model_contract_ok = (
        metadata_ok
        and exact_file_set
        and all(entry_contract.values())
    )

    records = [
        verify_file(
            root,
            relative=relative,
            expected_bytes=expected_bytes,
            expected_sha256=expected_sha256,
            manifest_ok=entry_contract[relative],
        )
        for relative, (
            expected_bytes,
            expected_sha256,
            _,
        ) in MODEL_CONTRACT.items()
    ]
    passed = (
        model_contract_ok
        and all(record["status"] == "verified" for record in records)
    )
    result = {
        "schema_version": 1,
        "model_root": str(root),
        "selected_chain": (
            "sherpa-qwen3-asr-0.6b-fp32+silero+pyannote+eres2net-large"
        ),
        "qwen_repo_id": QWEN_METADATA["repo_id"],
        "qwen_revision": QWEN_METADATA["revision"],
        "qwen_revision_ok": metadata_ok,
        "qwen_manifest_ok": model_contract_ok,
        "source_metadata_ok": metadata_ok,
        "exact_file_set": exact_file_set,
        "duplicate_paths": duplicate_paths,
        "payload_bytes": sum(
            int(record.get("bytes", 0))
            for record in records
            if record["status"] == "verified"
        ),
        "passed": passed,
        "files": records,
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for record in records:
            print(f"{record['status']:>16}  {record['path']}")
        print(f"source_metadata_ok  {metadata_ok}")
        print(f"exact_file_set     {exact_file_set}")
        print(f"qwen_manifest_ok  {model_contract_ok}")
        print(f"passed            {passed}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
