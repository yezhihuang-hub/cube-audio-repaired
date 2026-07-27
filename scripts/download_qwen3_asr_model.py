"""Install the pinned Sherpa-ONNX Qwen3-ASR 0.6B FP32 runtime.

The production model is intentionally not stored in Git.  This installer
downloads the exact eight runtime files from a fixed ModelScope repository
commit, or copies them from an already verified local source.  Every file is
checked by byte count and SHA-256 before it is atomically installed.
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
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "zengshuishui/Qwen3-ASR-onnx"
MODEL_REVISION = "9c182309f7bb075f241424441add9e16c5086dfb"
MODEL_SUBDIR = "model_0.6B"
TARGET_RELATIVE_DIR = (
    "sherpa-onnx-qwen3-asr-0.6B-fp32/model_0.6B"
)
DEFAULT_TARGET = (
    PROJECT_ROOT / "assets" / "models" / "extracted" / TARGET_RELATIVE_DIR
)
DEFAULT_MODEL_ENDPOINT = "https://modelscope.cn"
DOWNLOAD_CHUNK_BYTES = 8 * 1024 * 1024
PROGRESS_INTERVAL_BYTES = 64 * 1024 * 1024

# target-relative path: (ModelScope source path, byte count, SHA-256)
MODEL_FILES: dict[str, tuple[str, int, str]] = {
    "conv_frontend.onnx": (
        "model_0.6B/conv_frontend.onnx",
        44_148_281,
        "d22dc4423e0940e49884e903d2ea2f7e5567c14fc1aed97e4e26d6b8f208ef9e",
    ),
    "encoder.onnx": (
        "model_0.6B/encoder.onnx",
        5_594_598,
        "710609f285ce160f55acd346648010a2daa14fa7d6703fd1d30a12a994d0d637",
    ),
    "encoder.onnx.data": (
        "model_0.6B/encoder.onnx.data",
        701_367_808,
        "3082f026bf9c18b3ce1ba5408a18014b659c6dd2ff020e5ac34d8abdb50489b2",
    ),
    "decoder.onnx": (
        "model_0.6B/decoder.onnx",
        843_211,
        "cec03c39c09177b4ab33fde06e5e12d9f225214b7a0cf82ac9823f2e954f5a68",
    ),
    "decoder.onnx.data": (
        "model_0.6B/decoder.onnx.data",
        3_006_500_864,
        "2d86c0640759029532d224922a4248e07dace21887dda8dff63ffd7b61d8eae0",
    ),
    "tokenizer/merges.txt": (
        "tokenizer/merges.txt",
        1_671_853,
        "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    ),
    "tokenizer/tokenizer_config.json": (
        "tokenizer/tokenizer_config.json",
        12_487,
        "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c",
    ),
    "tokenizer/vocab.json": (
        "tokenizer/vocab.json",
        2_776_833,
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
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
    for target_name, (_, expected_bytes, expected_sha256) in MODEL_FILES.items():
        path = root / target_name
        valid = verify_file(path, expected_bytes, expected_sha256)
        passed = passed and valid
        if verbose:
            print(f"{'verified' if valid else 'invalid':>8}  {path}")
    if verbose:
        print(f"model_id          {MODEL_ID}")
        print(f"model_revision    {MODEL_REVISION}")
        print(f"passed            {passed}")
    return passed


def _safe_relative_path(value: str) -> str:
    normalized = value.replace("\\", "/").strip("/")
    path = Path(normalized)
    if (
        not normalized
        or path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ValueError(f"unsafe model path: {value!r}")
    return normalized


def model_url(source_path: str) -> str:
    safe_source = _safe_relative_path(source_path)
    endpoint = os.environ.get(
        "SHERPA_QWEN3_ASR_ENDPOINT", DEFAULT_MODEL_ENDPOINT
    ).strip().rstrip("/")
    parsed = urlsplit(endpoint)
    if (
        parsed.scheme.lower() != "https"
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "SHERPA_QWEN3_ASR_ENDPOINT must be a credential-free HTTPS URL"
        )
    encoded_source = quote(safe_source, safe="/")
    return (
        f"{endpoint}/models/{MODEL_ID}/resolve/"
        f"{MODEL_REVISION}/{encoded_source}"
    )


def _source_candidates(
    source_root: Path,
    *,
    source_name: str,
    target_name: str,
) -> tuple[Path, ...]:
    candidates = (
        source_root / source_name,
        source_root / target_name,
        source_root / MODEL_SUBDIR / target_name,
        source_root / TARGET_RELATIVE_DIR / target_name,
    )
    unique: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return tuple(unique)


def _resolve_verified_source(
    source_root: Path,
    *,
    source_name: str,
    target_name: str,
    expected_bytes: int,
    expected_sha256: str,
) -> Path:
    existing: list[Path] = []
    for candidate in _source_candidates(
        source_root,
        source_name=source_name,
        target_name=target_name,
    ):
        if candidate.is_file():
            existing.append(candidate)
            if verify_file(candidate, expected_bytes, expected_sha256):
                return candidate
    if existing:
        raise RuntimeError(
            "local source file failed size/SHA-256 verification for "
            f"{target_name}: {', '.join(str(path) for path in existing)}"
        )
    raise RuntimeError(
        f"local source is missing {target_name}; searched beneath {source_root}"
    )


def copy_snapshot(source: Path, target: Path, *, force: bool = False) -> None:
    source = source.expanduser().resolve()
    if not source.is_dir():
        raise RuntimeError(f"source model directory does not exist: {source}")

    verified_sources: dict[str, Path] = {}
    for target_name, (
        source_name,
        expected_bytes,
        expected_sha256,
    ) in MODEL_FILES.items():
        verified_sources[target_name] = _resolve_verified_source(
            source,
            source_name=source_name,
            target_name=target_name,
            expected_bytes=expected_bytes,
            expected_sha256=expected_sha256,
        )

    target.mkdir(parents=True, exist_ok=True)
    for target_name, (
        _,
        expected_bytes,
        expected_sha256,
    ) in MODEL_FILES.items():
        source_file = verified_sources[target_name]
        destination = target / target_name
        if (
            not force
            and verify_file(destination, expected_bytes, expected_sha256)
        ):
            print(f"verified  {destination}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source_file.resolve() == destination.resolve():
            print(f"verified  {destination}")
            continue
        temporary = destination.with_name(f".{destination.name}.copying")
        temporary.unlink(missing_ok=True)
        shutil.copy2(source_file, temporary)
        if not verify_file(temporary, expected_bytes, expected_sha256):
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"copied file failed verification: {target_name}")
        os.replace(temporary, destination)
        print(f"verified  {destination}")


def _validated_partial_size(
    partial: Path,
    expected_bytes: int,
    expected_sha256: str,
    target: Path,
) -> int:
    if not partial.is_file():
        return 0
    size = partial.stat().st_size
    if size == expected_bytes:
        if verify_file(partial, expected_bytes, expected_sha256):
            os.replace(partial, target)
            return expected_bytes
        partial.unlink()
        return 0
    if size > expected_bytes:
        partial.unlink()
        return 0
    return size


def download_file(
    source_name: str,
    target: Path,
    expected_bytes: int,
    expected_sha256: str,
    *,
    force: bool,
) -> None:
    if verify_file(target, expected_bytes, expected_sha256) and not force:
        print(f"verified  {target}")
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.part")
    if force:
        partial.unlink(missing_ok=True)

    for attempt in range(1, 6):
        resume_from = _validated_partial_size(
            partial,
            expected_bytes,
            expected_sha256,
            target,
        )
        if resume_from == expected_bytes:
            print(f"verified  {target}")
            return

        headers = {"User-Agent": "cube-audio-sherpa-qwen3-installer/1.0"}
        if resume_from:
            headers["Range"] = f"bytes={resume_from}-"
        request = Request(model_url(source_name), headers=headers)
        try:
            with urlopen(request, timeout=120) as response:
                final_url = response.geturl()
                if urlsplit(final_url).scheme.lower() != "https":
                    raise RuntimeError(
                        "refusing non-HTTPS redirect while downloading "
                        f"{source_name}"
                    )
                status = int(getattr(response, "status", response.getcode()))
                if resume_from and status == 206:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {resume_from}-"):
                        partial.unlink(missing_ok=True)
                        raise RuntimeError(
                            f"invalid Content-Range for {source_name}: "
                            f"{content_range!r}"
                        )
                    mode = "ab"
                elif status == 200:
                    resume_from = 0
                    mode = "wb"
                elif not resume_from and status == 206:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith("bytes 0-"):
                        partial.unlink(missing_ok=True)
                        raise RuntimeError(
                            f"invalid Content-Range for {source_name}: "
                            f"{content_range!r}"
                        )
                    mode = "wb"
                else:
                    raise RuntimeError(
                        f"unexpected HTTP {status} for {source_name}"
                    )

                downloaded = resume_from
                next_progress = downloaded + PROGRESS_INTERVAL_BYTES
                with partial.open(mode) as handle:
                    while chunk := response.read(DOWNLOAD_CHUNK_BYTES):
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if downloaded > expected_bytes:
                            raise RuntimeError(
                                f"download exceeded expected size for {source_name}"
                            )
                        if downloaded >= next_progress:
                            percent = min(
                                100.0, downloaded * 100 / expected_bytes
                            )
                            print(
                                f"downloading {source_name}: "
                                f"{downloaded}/{expected_bytes} bytes "
                                f"({percent:.1f}%)"
                            )
                            next_progress += PROGRESS_INTERVAL_BYTES
        except (
            HTTPError,
            URLError,
            TimeoutError,
            OSError,
            RuntimeError,
        ) as exc:
            if attempt == 5:
                raise RuntimeError(
                    f"failed to download {source_name} after "
                    f"{attempt} attempts: {exc}"
                ) from exc
            delay = min(30, 2**attempt)
            print(
                f"download attempt {attempt} failed for {source_name}: "
                f"{exc}; retrying in {delay}s",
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
                "downloaded file failed size/SHA-256 verification: "
                f"{source_name}"
            )
        print(
            f"verification failed for {source_name}; retrying from byte 0",
            file=sys.stderr,
        )
        partial.unlink(missing_ok=True)


def download_snapshot(target: Path, *, force: bool) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for target_name, (
        source_name,
        expected_bytes,
        expected_sha256,
    ) in MODEL_FILES.items():
        download_file(
            source_name,
            target / target_name,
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
        help="installed model_0.6B target directory",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        help=(
            "copy a verified ModelScope snapshot, installed model directory, "
            "or full assets/models/extracted tree"
        ),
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
        "--force",
        "--force-download",
        dest="force",
        action="store_true",
        help="reinstall every known file even if the target already verifies",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    target = args.model_root.expanduser().resolve()

    if args.verify_only:
        return 0 if verify_snapshot(target) else 1
    if args.source_dir is not None:
        copy_snapshot(
            args.source_dir.expanduser().resolve(),
            target,
            force=args.force,
        )
    elif args.local_files_only:
        if not verify_snapshot(target):
            raise RuntimeError(
                "Sherpa Qwen3-ASR local snapshot is missing or invalid and "
                "--local-files-only forbids downloading"
            )
    else:
        download_snapshot(target, force=args.force)

    if not verify_snapshot(target):
        raise RuntimeError(
            f"Sherpa Qwen3-ASR snapshot verification failed: {target}"
        )
    print("Pinned Sherpa Qwen3-ASR FP32 runtime snapshot is ready.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
