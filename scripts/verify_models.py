"""Verify the pinned Qwen3-ASR and Sherpa speaker-model payload.

The runtime never downloads models while serving a request.  This command
checks every manifest entry that is present, requires every entry marked
``required``, and verifies the fixed upstream Qwen repository revision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
QWEN_REPO_ID = "Qwen/Qwen3-ASR-0.6B-hf"
QWEN_REVISION = "7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c"
QWEN_REQUIRED_FILES = {
    "Qwen3-ASR-0.6B-hf/chat_template.jinja",
    "Qwen3-ASR-0.6B-hf/config.json",
    "Qwen3-ASR-0.6B-hf/generation_config.json",
    "Qwen3-ASR-0.6B-hf/model.safetensors",
    "Qwen3-ASR-0.6B-hf/processor_config.json",
    "Qwen3-ASR-0.6B-hf/tokenizer.json",
    "Qwen3-ASR-0.6B-hf/tokenizer_config.json",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_entry(root: Path, item: dict[str, Any]) -> dict[str, Any]:
    relative = str(item.get("path", "")).replace("\\", "/")
    required = bool(item.get("required", True))
    expected_hash = str(item.get("sha256", "")).lower()
    record: dict[str, Any] = {
        "path": relative,
        "required": required,
        "expected_sha256": expected_hash,
    }
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        record["status"] = "invalid_path"
        return record
    if not candidate.is_file() or candidate.stat().st_size <= 0:
        record["status"] = "missing" if required else "optional_missing"
        return record
    record["bytes"] = candidate.stat().st_size
    actual_hash = file_sha256(candidate)
    record["actual_sha256"] = actual_hash
    record["status"] = (
        "verified" if expected_hash and actual_hash == expected_hash else "hash_mismatch"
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
        entries = manifest["files"]
        if not isinstance(entries, list):
            raise TypeError("files must be a list")
    except Exception as exc:
        result = {
            "schema_version": 1,
            "model_root": str(root),
            "passed": False,
            "error": f"invalid manifest: {type(exc).__name__}: {exc}",
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1

    qwen_metadata = manifest.get("qwen3_asr")
    qwen_revision_ok = qwen_metadata == {
        "repo_id": QWEN_REPO_ID,
        "revision": QWEN_REVISION,
    }
    declared_required = {
        str(item.get("path", "")).replace("\\", "/")
        for item in entries
        if isinstance(item, dict) and bool(item.get("required", True))
    }
    qwen_manifest_ok = QWEN_REQUIRED_FILES.issubset(declared_required)
    records = [
        verify_entry(root, item)
        for item in entries
        if isinstance(item, dict)
    ]
    passed = (
        qwen_revision_ok
        and qwen_manifest_ok
        and all(
            record["status"] in {"verified", "optional_missing"}
            for record in records
        )
    )
    result = {
        "schema_version": 1,
        "model_root": str(root),
        "selected_chain": (
            "qwen3-asr-0.6b+silero+pyannote+eres2net-large"
        ),
        "qwen_repo_id": QWEN_REPO_ID,
        "qwen_revision": QWEN_REVISION,
        "qwen_revision_ok": qwen_revision_ok,
        "qwen_manifest_ok": qwen_manifest_ok,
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
        print(f"qwen_revision_ok  {qwen_revision_ok}")
        print(f"qwen_manifest_ok  {qwen_manifest_ok}")
        print(f"passed            {passed}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
