"""Safely extract a model Release archive on every supported platform.

The first public model ZIP was created on Windows and stores backslashes in
some central-directory member names.  Windows readers commonly normalize
those names, while Linux Info-ZIP may treat them as literal characters.  This
extractor normalizes both separators, rejects unsafe members, and leaves the
cryptographic payload validation to ``verify_models.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import stat
from zipfile import BadZipFile, ZipFile, ZipInfo


def normalized_member_parts(name: str) -> tuple[str, ...]:
    """Return safe POSIX-style member parts for either ZIP separator style."""

    if not name or "\x00" in name:
        raise ValueError("archive member has an empty or NUL-containing name")
    normalized = name.replace("\\", "/")
    if normalized.startswith("/"):
        raise ValueError(f"archive member is absolute: {name!r}")
    raw_parts = normalized.split("/")
    if any(part == ".." for part in raw_parts):
        raise ValueError(f"archive member traverses its destination: {name!r}")
    parts = tuple(part for part in raw_parts if part not in {"", "."})
    if not parts:
        raise ValueError(f"archive member has no usable path: {name!r}")
    if parts[0].endswith(":"):
        raise ValueError(f"archive member uses a drive-qualified path: {name!r}")
    return parts


def _is_symlink(info: ZipInfo) -> bool:
    unix_mode = (info.external_attr >> 16) & 0xFFFF
    return stat.S_ISLNK(unix_mode)


def extract_archive(archive: Path, destination: Path) -> list[Path]:
    """Extract ``archive`` into ``destination`` and return extracted files."""

    archive = archive.resolve(strict=True)
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    normalized_names: set[tuple[str, ...]] = set()

    try:
        with ZipFile(archive) as handle:
            members: list[tuple[ZipInfo, tuple[str, ...], bool]] = []
            for info in handle.infolist():
                original_name = getattr(info, "orig_filename", info.filename)
                parts = normalized_member_parts(original_name)
                is_directory = original_name.endswith(("/", "\\")) or info.is_dir()
                if parts in normalized_names:
                    raise ValueError(
                        f"archive has duplicate normalized member: {original_name!r}"
                    )
                normalized_names.add(parts)
                if _is_symlink(info):
                    raise ValueError(
                        f"archive contains a symbolic link: {original_name!r}"
                    )
                if info.flag_bits & 0x1:
                    raise ValueError(
                        f"archive contains an encrypted member: {original_name!r}"
                    )
                members.append((info, parts, is_directory))

            for info, parts, is_directory in members:
                target = destination.joinpath(*parts).resolve()
                try:
                    target.relative_to(destination)
                except ValueError as exc:
                    raise ValueError(
                        f"archive member escapes its destination: {info.filename!r}"
                    ) from exc
                if is_directory:
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with handle.open(info, "r") as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output, length=4 * 1024 * 1024)
                extracted.append(target)
    except BadZipFile as exc:
        raise ValueError(f"invalid ZIP archive: {archive}") from exc

    return extracted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    extracted = extract_archive(args.archive, args.destination)
    print(f"Safely extracted {len(extracted)} files into {args.destination.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
