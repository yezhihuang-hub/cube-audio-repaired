"""Install and verify the pinned Qwen3-ASR 0.6B runtime snapshot.

The model is intentionally not stored in Git.  This script either copies an
already downloaded snapshot or fetches the exact files from a fixed Hugging
Face commit.  Every runtime file is checked by byte count and SHA-256 before
the script succeeds.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen3-ASR-0.6B-hf"
MODEL_REVISION = "7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c"
DEFAULT_TARGET = (
    PROJECT_ROOT / "assets" / "models" / "extracted" / "Qwen3-ASR-0.6B-hf"
)
DOWNLOAD_CHUNK_BYTES = 8 * 1024 * 1024
PROGRESS_INTERVAL_BYTES = 64 * 1024 * 1024
DEFAULT_MODEL_ENDPOINT = "https://huggingface.co"

# Exact contents of the runtime snapshot at MODEL_REVISION.  README and
# .gitattributes are deliberately omitted because inference does not use them.
MODEL_FILES: dict[str, tuple[int, str]] = {
    "chat_template.jinja": (
        1_434,
        "f50e6b694fbf4a683206e37869990d68333fe95d285730f084c838a34b0d98c2",
    ),
    "config.json": (
        2_398,
        "9eecf6f1b383e343889c2e6010e632590fa57d4bc678e151c7d6a160a0dfb04a",
    ),
    "generation_config.json": (
        165,
        "9939fc9388b79bd70757f938b87381e817173d6a6158f5af6506c0b73e775c3c",
    ),
    "model.safetensors": (
        1_564_928_088,
        "d3f212dd20abecd315d830bc54ae3865e56ebfc3276484e57b771288ba27fd35",
    ),
    "processor_config.json": (
        487,
        "bc0b230081b44e629dd5b9045b78495615c1831b4b9f4cffe97bd37e82a6156a",
    ),
    "tokenizer.json": (
        11_429_653,
        "fe1fad59be22a41ee293363fcf95fdedbc7c93f3b49270b1d2e18bd1399a7a05",
    ),
    "tokenizer_config.json": (
        998,
        "945e980986de2ca7768f3326bfdbb4fbea3406f972b8ae0be233089f2b253c11",
    ),
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(DOWNLOAD_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, expected_bytes: int, expected_sha256: str) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == expected_bytes
        and file_sha256(path) == expected_sha256
    )


def verify_snapshot(root: Path, *, verbose: bool = True) -> bool:
    passed = True
    for name, (expected_bytes, expected_sha256) in MODEL_FILES.items():
        path = root / name
        valid = verify_file(path, expected_bytes, expected_sha256)
        passed = passed and valid
        if verbose:
            print(f"{'verified' if valid else 'invalid':>8}  {path}")
    if verbose:
        print(f"model_id          {MODEL_ID}")
        print(f"model_revision    {MODEL_REVISION}")
        print(f"passed            {passed}")
    return passed


def copy_snapshot(source: Path, target: Path) -> None:
    if not verify_snapshot(source):
        raise RuntimeError(f"source Qwen3-ASR snapshot is incomplete: {source}")
    target.mkdir(parents=True, exist_ok=True)
    if source.resolve() == target.resolve():
        return

    for name, (expected_bytes, expected_sha256) in MODEL_FILES.items():
        destination = target / name
        if verify_file(destination, expected_bytes, expected_sha256):
            continue
        temporary = destination.with_name(f".{destination.name}.copying")
        shutil.copy2(source / name, temporary)
        if not verify_file(temporary, expected_bytes, expected_sha256):
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"copied file failed verification: {name}")
        os.replace(temporary, destination)


def model_url(filename: str) -> str:
    encoded_name = quote(filename, safe="/")
    endpoint = os.environ.get(
        "QWEN3_ASR_ENDPOINT", DEFAULT_MODEL_ENDPOINT
    ).strip().rstrip("/")
    if not endpoint.startswith("https://"):
        raise ValueError("QWEN3_ASR_ENDPOINT must be an HTTPS URL")
    return (
        f"{endpoint}/{MODEL_ID}/resolve/"
        f"{MODEL_REVISION}/{encoded_name}?download=true"
    )


def download_file(
    filename: str,
    target: Path,
    expected_bytes: int,
    expected_sha256: str,
    *,
    force: bool,
) -> None:
    if verify_file(target, expected_bytes, expected_sha256) and not force:
        print(f"verified  {target}")
        return

    partial = target.with_name(f".{target.name}.part")
    if force:
        partial.unlink(missing_ok=True)

    for attempt in range(1, 6):
        resume_from = partial.stat().st_size if partial.is_file() else 0
        if resume_from > expected_bytes:
            partial.unlink()
            resume_from = 0

        headers = {"User-Agent": "cube-audio-qwen3-model-installer/1.0"}
        if resume_from:
            headers["Range"] = f"bytes={resume_from}-"
        request = Request(model_url(filename), headers=headers)
        try:
            with urlopen(request, timeout=120) as response:
                if not response.geturl().lower().startswith("https://"):
                    raise RuntimeError(
                        f"refusing non-HTTPS redirect while downloading {filename}"
                    )
                status = getattr(response, "status", response.getcode())
                if resume_from and status != 206:
                    partial.unlink(missing_ok=True)
                    resume_from = 0
                mode = "ab" if resume_from and status == 206 else "wb"
                downloaded = resume_from
                next_progress = downloaded + PROGRESS_INTERVAL_BYTES
                with partial.open(mode) as handle:
                    while chunk := response.read(DOWNLOAD_CHUNK_BYTES):
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if downloaded >= next_progress:
                            percent = min(100.0, downloaded * 100 / expected_bytes)
                            print(
                                f"downloading {filename}: "
                                f"{downloaded}/{expected_bytes} bytes ({percent:.1f}%)"
                            )
                            next_progress += PROGRESS_INTERVAL_BYTES
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            if attempt == 5:
                raise RuntimeError(
                    f"failed to download {filename} after {attempt} attempts: {exc}"
                ) from exc
            delay = min(30, 2**attempt)
            print(
                f"download attempt {attempt} failed for {filename}: {exc}; "
                f"retrying in {delay}s",
                file=sys.stderr,
            )
            time.sleep(delay)
            continue

        if verify_file(partial, expected_bytes, expected_sha256):
            os.replace(partial, target)
            print(f"verified  {target}")
            return
        if attempt == 5:
            raise RuntimeError(
                f"downloaded file failed size/SHA-256 verification: {filename}"
            )
        print(
            f"verification failed for {filename}; retrying download",
            file=sys.stderr,
        )
        partial.unlink(missing_ok=True)


def download_snapshot(target: Path, *, force: bool) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name, (expected_bytes, expected_sha256) in MODEL_FILES.items():
        download_file(
            name,
            target / name,
            expected_bytes,
            expected_sha256,
            force=force,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-root",
        type=Path,
        default=DEFAULT_TARGET,
        help="target Qwen3-ASR snapshot directory",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="copy and verify an existing snapshot instead of downloading",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="only verify/copy local files; never access the network",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify the target snapshot without changing it",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="redownload each known runtime file even if it already verifies",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    target = args.model_root.expanduser().resolve()

    if args.verify_only:
        return 0 if verify_snapshot(target) else 1
    if args.source_dir is not None:
        copy_snapshot(args.source_dir.expanduser().resolve(), target)
    elif args.local_files_only:
        if not verify_snapshot(target):
            raise RuntimeError(
                "Qwen3-ASR local snapshot is missing or invalid and "
                "--local-files-only forbids downloading"
            )
    else:
        download_snapshot(target, force=args.force_download)

    if not verify_snapshot(target):
        raise RuntimeError(f"Qwen3-ASR snapshot verification failed: {target}")
    print("Pinned Qwen3-ASR runtime snapshot is ready.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
