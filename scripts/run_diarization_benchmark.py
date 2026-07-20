#!/usr/bin/env python3
"""Run AliMeeting-style RTTM diarization evaluation through the HTTP API.

The script selects the far-field recording when multiple files share an id and
extracts channel 1 before upload. It writes the raw HTTP records, system RTTM,
per-meeting JSONL/CSV, and an aggregate summary. Request failures produce an
empty hypothesis and therefore full missed speech rather than being skipped.

The built-in scorer is a 10 ms frame approximation with a 0.25 s collar,
overlap included, and global Hungarian speaker mapping. For publication, keep
these artifacts and additionally run the official AliMeeting scoring recipe.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from benchmark_common import (  # noqa: E402
    atomic_write_csv,
    atomic_write_json,
    atomic_write_jsonl,
    audio_duration_seconds,
    extract_recognition,
    file_sha256,
    iter_progress,
    platform_manifest,
    post_multipart_file,
    require_business_success,
    stable_hash_key,
    utc_now_iso,
)
from diarization_metrics import RTTMSegment, load_rttm_path, score_recording, write_rttm  # noqa: E402


class RecordingResolver:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self._index: dict[str, list[Path]] = {}
        for extension in ("*.wav", "*.flac"):
            for path in self.root.rglob(extension):
                self._index.setdefault(path.stem, []).append(path.resolve())

    def resolve(self, recording_id: str) -> Path:
        matches = self._index.get(recording_id, [])
        if not matches:
            raise FileNotFoundError(f"No audio found for RTTM recording {recording_id!r}")
        # AliMeeting trees identify far-field data in parent directory names.
        far = [path for path in matches if any("far" in part.lower() for part in path.parts)]
        candidates = far or matches
        if len(candidates) != 1:
            raise ValueError(f"Cannot uniquely select far-field audio for {recording_id}: {candidates}")
        return candidates[0]


def extract_first_channel(source: Path, destination: Path) -> Path:
    """Stream WAV channel 1 without FFmpeg; return source when already mono.

    Python 3.11's :mod:`wave` cannot open WAVE_FORMAT_EXTENSIBLE (format tag
    65534), which is the container used by AliMeeting's official 8-channel
    far-field WAV files.  Keep the dependency-free PCM fast path, then fall
    back to the project's libsndfile-backed ``soundfile`` dependency for WAVEX.
    Both paths write a small mono PCM16 upload rather than materializing the
    entire multi-channel meeting in memory.
    """

    try:
        with wave.open(str(source), "rb") as reader:
            channels = reader.getnchannels()
            if channels == 1:
                return source
            sample_width = reader.getsampwidth()
            if sample_width not in {1, 2, 3, 4}:
                raise ValueError(f"Unsupported WAV sample width {sample_width} for {source}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(destination), "wb") as writer:
                writer.setnchannels(1)
                writer.setsampwidth(sample_width)
                writer.setframerate(reader.getframerate())
                while frames := reader.readframes(4096):
                    frame_width = channels * sample_width
                    output = bytearray((len(frames) // frame_width) * sample_width)
                    out_offset = 0
                    for offset in range(0, len(frames) - frame_width + 1, frame_width):
                        output[out_offset : out_offset + sample_width] = frames[
                            offset : offset + sample_width
                        ]
                        out_offset += sample_width
                    writer.writeframesraw(output)
            return destination
    except (wave.Error, EOFError):
        import soundfile as sf  # type: ignore

        with sf.SoundFile(str(source), "r") as reader:
            if reader.channels == 1:
                return source
            destination.parent.mkdir(parents=True, exist_ok=True)
            with sf.SoundFile(
                str(destination),
                "w",
                samplerate=reader.samplerate,
                channels=1,
                format="WAV",
                subtype="PCM_16",
            ) as writer:
                for block in reader.blocks(
                    blocksize=4096,
                    dtype="float32",
                    always_2d=True,
                ):
                    writer.write(block[:, :1])
        return destination


def convert_http_segments(
    recording_id: str,
    raw_segments: list[dict[str, Any]],
    *,
    duration: float,
    unit: str,
) -> list[RTTMSegment]:
    parsed: list[tuple[float, float, str]] = []
    for segment in raw_segments:
        start = segment.get("start")
        end = segment.get("end")
        speaker = segment.get("speaker", segment.get("spk"))
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)) or speaker is None:
            continue
        if end <= start:
            continue
        parsed.append((float(start), float(end), str(speaker)))
    selected_unit = unit
    if selected_unit == "auto" and parsed:
        selected_unit = "ms" if max(end for _, end, _ in parsed) > duration * 2 else "seconds"
    divisor = 1000.0 if selected_unit == "ms" else 1.0
    result: list[RTTMSegment] = []
    for start, end, speaker in parsed:
        start /= divisor
        end /= divisor
        start = max(0.0, min(duration, start))
        end = max(0.0, min(duration, end))
        if end > start:
            result.append(RTTMSegment(recording_id, start, end - start, speaker))
    return result


def process_recording(
    recording_id: str,
    source: Path,
    *,
    url: str,
    timeout: float,
    time_unit: str,
    temporary_root: Path,
) -> tuple[dict[str, Any], list[RTTMSegment]]:
    upload_path = source
    error: str | None = None
    payload: Any = None
    latency_ms = 0.0
    http_status: int | None = None
    duration = 0.0
    segments: list[RTTMSegment] = []
    try:
        if source.suffix.lower() != ".wav":
            # FLAC channel extraction requires FFmpeg; the service still receives
            # the original file and must normalize it. Official AliMeeting is WAV.
            upload_path = source
        else:
            upload_path = extract_first_channel(source, temporary_root / f"{recording_id}.ch1.wav")
        duration = audio_duration_seconds(upload_path)
        result = post_multipart_file(
            url,
            upload_path,
            fields={"language": "zh-CN", "diarize": "true"},
            timeout=timeout,
        )
        latency_ms = result.elapsed_ms
        http_status = result.status
        payload = result.payload if result.payload is not None else result.response_text
        response = require_business_success(result)
        _, raw_segments, _ = extract_recognition(response)
        segments = convert_http_segments(
            recording_id,
            raw_segments,
            duration=duration,
            unit=time_unit,
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        segments = []
        if duration <= 0:
            try:
                duration = audio_duration_seconds(source)
            except Exception:
                pass
    finally:
        if upload_path != source and upload_path.exists():
            upload_path.unlink()
    record = {
        "recording_id": recording_id,
        "audio_path": str(source),
        "audio_seconds": duration,
        "latency_ms": latency_ms,
        "rtf": latency_ms / 1000 / duration if duration else None,
        "http_status": http_status,
        "system_segments": len(segments),
        "error": error,
        "response": payload,
    }
    return record, segments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--reference-rttm", required=True, type=Path)
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8088/avs/audio/v1/recognition",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--collar", type=float, default=0.25)
    parser.add_argument("--frame-step", type=float, default=0.01)
    parser.add_argument("--segment-time-unit", choices=("auto", "ms", "seconds"), default="auto")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.limit < 0 or args.workers < 1:
        raise SystemExit("--limit must be >= 0 and --workers must be >= 1")
    root = args.dataset_root.resolve()
    reference_path = args.reference_rttm.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    reference = load_rttm_path(reference_path)
    reference_by_id: dict[str, list[RTTMSegment]] = {}
    for segment in reference:
        reference_by_id.setdefault(segment.recording_id, []).append(segment)
    all_ids = sorted(reference_by_id, key=stable_hash_key)
    selected_ids = all_ids[: args.limit] if args.limit else all_ids
    resolver = RecordingResolver(root)
    audio_by_id: dict[str, Path] = {}
    resolution_errors: dict[str, str] = {}
    for recording_id in selected_ids:
        try:
            audio_by_id[recording_id] = resolver.resolve(recording_id)
        except Exception as exc:
            resolution_errors[recording_id] = f"{type(exc).__name__}: {exc}"

    http_records: dict[str, dict[str, Any]] = {}
    system_by_id: dict[str, list[RTTMSegment]] = {recording_id: [] for recording_id in selected_ids}
    with tempfile.TemporaryDirectory(prefix="cube-audio-dia-", dir=output_dir) as temporary:
        temporary_root = Path(temporary)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    process_recording,
                    recording_id,
                    audio_by_id[recording_id],
                    url=args.url,
                    timeout=args.timeout,
                    time_unit=args.segment_time_unit,
                    temporary_root=temporary_root,
                ): recording_id
                for recording_id in selected_ids
                if recording_id in audio_by_id
            }
            completed = 0
            for future in concurrent.futures.as_completed(futures):
                recording_id = futures[future]
                record, segments = future.result()
                http_records[recording_id] = record
                system_by_id[recording_id] = segments
                completed += 1
                iter_progress(completed, len(futures), "Diarization")

    for recording_id, error in resolution_errors.items():
        http_records[recording_id] = {
            "recording_id": recording_id,
            "audio_path": None,
            "audio_seconds": 0.0,
            "latency_ms": 0.0,
            "rtf": None,
            "http_status": None,
            "system_segments": 0,
            "error": error,
            "response": None,
        }

    all_system_segments = [segment for recording_id in selected_ids for segment in system_by_id[recording_id]]
    write_rttm(output_dir / "system.rttm", all_system_segments)
    meeting_scores: list[dict[str, Any]] = []
    for recording_id in selected_ids:
        record = http_records[recording_id]
        duration = float(record.get("audio_seconds") or 0.0)
        if duration <= 0:
            duration = max(segment.end for segment in reference_by_id[recording_id])
        score = score_recording(
            reference_by_id[recording_id],
            system_by_id[recording_id],
            duration=duration,
            collar=args.collar,
            frame_step=args.frame_step,
        )
        score["request_error"] = record.get("error")
        meeting_scores.append(score)

    denominator = sum(float(score["reference_speaker_seconds"]) for score in meeting_scores)
    miss = sum(float(score["miss_seconds"]) for score in meeting_scores)
    false_alarm = sum(float(score["false_alarm_seconds"]) for score in meeting_scores)
    confusion = sum(float(score["confusion_seconds"]) for score in meeting_scores)
    valid_jers = [float(score["jer"]) for score in meeting_scores if score["jer"] is not None]
    failures = [record for record in http_records.values() if record.get("error")]
    summary = {
        "benchmark": "AliMeeting-style diarization Eval",
        "created_at_utc": utc_now_iso(),
        "dataset_root": str(root),
        "reference_rttm": str(reference_path),
        "reference_hashes": {
            str(path.resolve()): file_sha256(path)
            for path in (
                [reference_path]
                if reference_path.is_file()
                else sorted(reference_path.rglob("*.rttm"))
            )
        },
        "endpoint": args.url,
        "available_recordings": len(all_ids),
        "selected_recordings": len(selected_ids),
        "failures": len(failures),
        "failure_policy": "empty system RTTM; reference speech counted as misses",
        "collar_seconds": args.collar,
        "frame_step_seconds": args.frame_step,
        "overlap_included": True,
        "reference_speaker_seconds": denominator,
        "miss_seconds": miss,
        "false_alarm_seconds": false_alarm,
        "confusion_seconds": confusion,
        "miss_rate": miss / denominator if denominator else None,
        "false_alarm_rate": false_alarm / denominator if denominator else None,
        "confusion_rate": confusion / denominator if denominator else None,
        "der": (miss + false_alarm + confusion) / denominator if denominator else None,
        "jer_macro": sum(valid_jers) / len(valid_jers) if valid_jers else None,
        "mean_speaker_count_abs_error": (
            sum(int(score["speaker_count_abs_error"]) for score in meeting_scores) / len(meeting_scores)
            if meeting_scores
            else None
        ),
        "scorer_note": "10 ms frame approximation; additionally run official AliMeeting recipe for publication",
        "environment": platform_manifest(),
    }
    ordered_http = [http_records[recording_id] for recording_id in selected_ids]
    atomic_write_jsonl(output_dir / "diarization_http.jsonl", ordered_http)
    atomic_write_jsonl(output_dir / "diarization_failures.jsonl", failures)
    atomic_write_jsonl(output_dir / "diarization_per_meeting.jsonl", meeting_scores)
    atomic_write_csv(
        output_dir / "diarization_per_meeting.csv",
        meeting_scores,
        [
            "recording_id",
            "duration_seconds",
            "reference_speakers",
            "system_speakers",
            "speaker_count_abs_error",
            "miss_seconds",
            "false_alarm_seconds",
            "confusion_seconds",
            "der",
            "jer",
            "request_error",
        ],
    )
    atomic_write_json(output_dir / "diarization_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
