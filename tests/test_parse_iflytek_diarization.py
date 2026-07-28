from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "parse_iflytek_diarization.py"
)
SPEC = importlib.util.spec_from_file_location("parse_iflytek_diarization", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_parse_export_preserves_speaker_markers_and_infers_ends() -> None:
    result = MODULE.parse_export(
        "标题\n说话人1 00:01\n第一段\n\n第二行\n说话人2 01:03\n回答\n",
        final_end_seconds=70.5,
    )

    assert result["speaker_count"] == 2
    assert result["segment_count"] == 2
    assert result["segments_per_speaker"] == {
        "speaker_1": 1,
        "speaker_2": 1,
    }
    assert result["segments"][0] == {
        "speaker": "speaker_1",
        "source_label": "说话人1",
        "start_seconds": 1.0,
        "source_timestamp": "00:01",
        "text": "第一段\n\n第二行",
        "end_seconds": 63.0,
    }
    assert result["segments"][1]["end_seconds"] == 70.5


def test_timestamp_seconds_supports_hour_and_minute_forms() -> None:
    assert MODULE.timestamp_seconds("03:17") == 197.0
    assert MODULE.timestamp_seconds("01:03:17") == 3797.0
