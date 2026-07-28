from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "compare_iflytek_diarization.py"
)
SPEC = importlib.util.spec_from_file_location("compare_iflytek_diarization", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_compare_is_invariant_to_system_label_names() -> None:
    reference = [
        {"speaker": "speaker_1", "start_seconds": 0.0, "end_seconds": 2.0},
        {"speaker": "speaker_2", "start_seconds": 2.0, "end_seconds": 4.0},
    ]
    system = [
        {"speaker": "99", "start_seconds": 0.0, "end_seconds": 2.0},
        {"speaker": "7", "start_seconds": 2.0, "end_seconds": 4.0},
    ]

    result = MODULE.compare(reference, system)

    assert result["duration_weighted_speaker_agreement"] == 1.0
    assert result["optimal_label_mapping"] == {
        "7": "speaker_2",
        "99": "speaker_1",
    }


def test_extract_system_segments_accepts_legacy_sentence_info() -> None:
    segments = MODULE.extract_system_segments(
        {
            "code": 200,
            "data": [
                {
                    "sentence_info": [
                        {"start": 1000, "end": 2500, "spk": 3, "text": "测试"}
                    ]
                }
            ],
        }
    )

    assert segments == [
        {
            "speaker": "3",
            "start_seconds": 1.0,
            "end_seconds": 2.5,
            "text": "测试",
        }
    ]
