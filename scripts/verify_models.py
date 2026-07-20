"""Verify the exact full-precision model set used by cube-audio-repaired 0.4.0."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MANIFEST = {
    "bytes": 1729,
    "sha256": "81c2d7a17df33695bb4b24158c80f91a628b6a74825788b20eae8b0bcd613ec1",
}
EXPECTED_FILES = (
    (
        "sherpa-onnx-paraformer-zh-2024-03-09/model.onnx",
        822_641_426,
        "ed302fb061dcb65655b5240f5f8cd18d6d6c2f5c2b5cb63184d413d728bc1ec4",
    ),
    (
        "sherpa-onnx-paraformer-zh-2024-03-09/tokens.txt",
        75_354,
        "6c0e3b35cece259829e6cb5b8d90d13db88f61ea3a2953d11898e4b2bfd7a2e2",
    ),
    (
        "sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12/model.onnx",
        294_372_519,
        "e93593a6dbd69a07f8734ef269dbe861a379755f8d1c8354719432116f2c44bd",
    ),
    (
        "sherpa-onnx-pyannote-segmentation-3-0/model.onnx",
        5_992_913,
        "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
    ),
    (
        "3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx",
        116_058_710,
        "19547e85b6c14ec44b8add4e7cb9ce353c7e995d4f1c9ffd408176ac3a2d6895",
    ),
    (
        "silero_vad.onnx",
        643_854,
        "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
    ),
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, expected_bytes: int, expected_hash: str) -> dict[str, object]:
    record: dict[str, object] = {
        "path": str(path),
        "expected_bytes": expected_bytes,
        "expected_sha256": expected_hash,
        "status": "missing",
    }
    if not path.is_file():
        return record
    record["actual_bytes"] = path.stat().st_size
    if path.stat().st_size != expected_bytes:
        record["status"] = "size_mismatch"
        return record
    actual_hash = file_sha256(path)
    record["actual_sha256"] = actual_hash
    record["status"] = "verified" if actual_hash == expected_hash else "hash_mismatch"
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
    records = [
        verify_file(
            manifest_path,
            int(EXPECTED_MANIFEST["bytes"]),
            str(EXPECTED_MANIFEST["sha256"]),
        )
    ]
    records.extend(
        verify_file(root / relative, size, sha256)
        for relative, size, sha256 in EXPECTED_FILES
    )

    manifest_contract = False
    if records[0]["status"] == "verified":
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            declared = {
                str(item.get("path")): str(item.get("sha256", "")).lower()
                for item in manifest.get("files", [])
                if isinstance(item, dict)
            }
            manifest_contract = all(declared.get(path) == sha for path, _, sha in EXPECTED_FILES)
        except (OSError, json.JSONDecodeError, AttributeError):
            manifest_contract = False

    passed = all(record["status"] == "verified" for record in records) and manifest_contract
    result = {
        "schema_version": 1,
        "model_root": str(root),
        "selected_chain": "fp32-paraformer+punct+pyannote+eres2net-large+silero",
        "payload_bytes": sum(size for _, size, _ in EXPECTED_FILES),
        "manifest_contract": manifest_contract,
        "passed": passed,
        "files": records,
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for record in records:
            print(f"{record['status']:>13}  {record['path']}")
        print(f"manifest_contract  {manifest_contract}")
        print(f"passed             {passed}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

