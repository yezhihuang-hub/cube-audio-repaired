#!/usr/bin/env python3
"""Convert the complete AISHELL-1 test WebDataset mirror to benchmark layout.

The mirror keeps every utterance as ``<id>.wav`` + ``<id>.json``.  This
converter preserves those bytes, reconstructs the conventional AISHELL
transcript file, rejects duplicate/malformed members, and writes a provenance
manifest.  It never changes the reference text semantically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath


UTTERANCE_RE = re.compile(r"^BAC009S\d{4}W\d{4}$")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_member_name(name: str) -> tuple[str, str]:
    pure = PurePosixPath(name)
    if pure.is_absolute() or ".." in pure.parts or len(pure.parts) != 1:
        raise ValueError(f"Unsafe or nested WebDataset member: {name!r}")
    suffix = pure.suffix.lower()
    stem = pure.stem
    if suffix not in {".wav", ".json"} or not UTTERANCE_RE.fullmatch(stem):
        raise ValueError(f"Unexpected AISHELL member: {name!r}")
    return stem, suffix


def write_atomic_stream(source, destination: Path) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    size = 0
    try:
        with os.fdopen(fd, "wb") as target:
            while True:
                block = source.read(1024 * 1024)
                if not block:
                    break
                target.write(block)
                size += len(block)
            target.flush()
            os.fsync(target.fileno())
        os.replace(tmp_name, destination)
    except Exception:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    return size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", required=True, type=Path, help="Directory containing test_*.tar.gz")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--expected-count", type=int, default=7176)
    args = parser.parse_args()

    shard_dir = args.shards.resolve()
    output_root = args.output_root.resolve()
    shards = sorted(shard_dir.glob("test_*.tar.gz"))
    if not shards:
        raise SystemExit(f"No test_*.tar.gz shards under {shard_dir}")

    wav_dir = output_root / "data_aishell" / "wav" / "test"
    transcript_path = output_root / "data_aishell" / "transcript" / "aishell_transcript_v0.8.txt"
    wav_dir.mkdir(parents=True, exist_ok=True)
    transcript_path.parent.mkdir(parents=True, exist_ok=True)

    references: dict[str, str] = {}
    wav_ids: set[str] = set()
    wav_bytes = 0
    shard_manifest: list[dict[str, object]] = []

    for shard_index, shard in enumerate(shards, 1):
        shard_json: dict[str, str] = {}
        shard_wavs: set[str] = set()
        with tarfile.open(shard, "r:gz") as archive:
            for member in archive:
                if not member.isfile():
                    raise ValueError(f"Non-file member in {shard.name}: {member.name!r}")
                utterance_id, suffix = safe_member_name(member.name)
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"Cannot read {member.name!r} from {shard.name}")
                if suffix == ".json":
                    if utterance_id in shard_json or utterance_id in references:
                        raise ValueError(f"Duplicate JSON/reference for {utterance_id}")
                    payload = json.loads(source.read().decode("utf-8"))
                    text = payload.get("text")
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError(f"Missing reference text for {utterance_id}")
                    shard_json[utterance_id] = text.strip()
                else:
                    if utterance_id in shard_wavs or utterance_id in wav_ids:
                        raise ValueError(f"Duplicate WAV for {utterance_id}")
                    destination = wav_dir / f"{utterance_id}.wav"
                    written = write_atomic_stream(source, destination)
                    if written != member.size:
                        raise IOError(f"Short WAV write for {utterance_id}: {written} != {member.size}")
                    shard_wavs.add(utterance_id)
                    wav_bytes += written

        if set(shard_json) != shard_wavs:
            missing_wav = sorted(set(shard_json) - shard_wavs)[:5]
            missing_json = sorted(shard_wavs - set(shard_json))[:5]
            raise ValueError(
                f"Unpaired members in {shard.name}: missing_wav={missing_wav}, missing_json={missing_json}"
            )
        references.update(shard_json)
        wav_ids.update(shard_wavs)
        shard_manifest.append(
            {
                "name": shard.name,
                "bytes": shard.stat().st_size,
                "sha256": sha256(shard),
                "utterances": len(shard_wavs),
            }
        )
        print(f"[{shard_index}/{len(shards)}] {shard.name}: {len(shard_wavs)} utterances", flush=True)

    if len(references) != args.expected_count or references.keys() != wav_ids:
        raise ValueError(
            f"Expected {args.expected_count} paired utterances, got refs={len(references)} wavs={len(wav_ids)}"
        )

    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", prefix=".aishell_transcript.", suffix=".tmp",
        dir=transcript_path.parent, delete=False
    ) as handle:
        tmp_transcript = Path(handle.name)
        for utterance_id in sorted(references):
            handle.write(f"{utterance_id} {references[utterance_id]}\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_transcript, transcript_path)

    manifest = {
        "benchmark": "AISHELL-1 complete test split",
        "source": "https://huggingface.co/datasets/mispeech/xares_llm_data/tree/main/AISHELL-1/test",
        "upstream_authority": "https://www.openslr.org/33/",
        "license": "Apache-2.0",
        "utterances": len(references),
        "wav_bytes": wav_bytes,
        "transcript": str(transcript_path.relative_to(output_root)),
        "transcript_sha256": sha256(transcript_path),
        "shards": shard_manifest,
    }
    manifest_path = output_root / "PREPARE_MANIFEST.json"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", prefix=".prepare_manifest.", suffix=".tmp",
        dir=output_root, delete=False
    ) as handle:
        tmp_manifest = Path(handle.name)
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_manifest, manifest_path)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
