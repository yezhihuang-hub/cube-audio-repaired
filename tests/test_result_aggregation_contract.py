from __future__ import annotations

import unittest

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

from audio.service.result_aggregation import (
    aggregate_recognition_result,
    deduplicate_segments,
    merge_adjacent_segments,
    relabel_speakers_by_first_appearance,
    smooth_short_speaker_turns,
    split_long_segments,
)


class ResultAggregationContractTests(unittest.TestCase):
    def test_long_audio_is_one_document_and_overlap_duplicate_is_removed(self) -> None:
        result = aggregate_recognition_result(
            key="long-audio",
            duration_ms=10_000,
            segments=[
                {"start": 0, "end": 2_000, "spk": "0", "text": "你好"},
                {"start": 1_000, "end": 2_500, "spk": "0", "text": "你好"},
                {"start": 2_500, "end": 4_000, "spk": "0", "text": "世界"},
            ],
        )
        self.assertEqual(result["key"], "long-audio")
        self.assertEqual(result["start"], 0)
        self.assertEqual(result["end"], 10_000)
        self.assertEqual(result["text"], "你好世界")
        self.assertEqual(len(result["segments"]), 2)
        self.assertEqual(result["segments"][0]["start"], 0)
        self.assertEqual(result["segments"][0]["end"], 2_500)

    def test_true_overlapping_speakers_are_preserved(self) -> None:
        segments = deduplicate_segments(
            [
                {"start": 0, "end": 1_000, "spk": "0", "text": "同时"},
                {"start": 100, "end": 900, "spk": "1", "text": "同时"},
            ]
        )
        self.assertEqual(len(segments), 2)

    def test_failed_segment_is_explicit_partial_not_silent_success(self) -> None:
        result = aggregate_recognition_result(
            key="partial",
            duration_ms=5_000,
            segments=[
                {"start": 0, "end": 2_000, "spk": 0, "text": "成功"},
                {
                    "start": 2_000,
                    "end": 4_000,
                    "spk": 0,
                    "text": "",
                    "status": "error",
                    "error": "fake failure",
                },
            ],
        )
        self.assertTrue(result["partial"])
        self.assertEqual(result["text"], "成功")
        self.assertEqual(result["segments"][1]["status"], "error")
        self.assertEqual(result["segments"][1]["error"], "fake failure")

    def test_no_speech_shape_is_successful_empty_document(self) -> None:
        result = aggregate_recognition_result(
            key="silence",
            duration_ms=1_000,
            segments=[],
            warnings=["NO_SPEECH"],
        )
        self.assertTrue(result["no_speech"])
        self.assertEqual(result["text"], "")
        self.assertEqual(result["segments"], [])
        self.assertFalse(result["partial"])

    def test_boundaries_are_clipped_to_real_duration(self) -> None:
        result = aggregate_recognition_result(
            key="bounds",
            duration_ms=1_000,
            segments=[{"start": -100, "end": 2_000, "spk": 0, "text": "x"}],
        )
        self.assertEqual(result["segments"][0]["start"], 0)
        self.assertEqual(result["segments"][0]["end"], 1_000)

    def test_merge_requires_same_speaker_by_default(self) -> None:
        segments = [
            {"start": 0, "end": 1_000, "spk": 0, "text": "A"},
            {"start": 1_100, "end": 2_000, "spk": 1, "text": "B"},
        ]
        self.assertEqual(len(merge_adjacent_segments(segments, max_gap_ms=200)), 2)
        self.assertEqual(
            len(merge_adjacent_segments(segments, max_gap_ms=200, require_same_speaker=False)),
            1,
        )

    def test_merge_can_bound_product_paragraph_duration(self) -> None:
        segments = [
            {"start": 0, "end": 20_000, "spk": 0, "text": "A"},
            {"start": 20_100, "end": 40_000, "spk": 0, "text": "B"},
            {"start": 40_100, "end": 60_000, "spk": 0, "text": "C"},
        ]
        merged = merge_adjacent_segments(
            segments,
            max_gap_ms=200,
            max_duration_ms=45_000,
        )
        self.assertEqual(
            [(item["start"], item["end"], item["text"]) for item in merged],
            [(0, 40_000, "A B"), (40_100, 60_000, "C")],
        )

    def test_short_aba_label_flicker_is_smoothed_without_erasing_overlap(self) -> None:
        segments = [
            {"start": 0, "end": 1_000, "spk": "8"},
            {"start": 1_100, "end": 1_500, "spk": "99"},
            {"start": 1_600, "end": 2_500, "spk": "8"},
            {"start": 2_000, "end": 2_400, "spk": "77"},
            {"start": 2_500, "end": 3_000, "spk": "8"},
        ]
        smoothed = smooth_short_speaker_turns(
            segments,
            max_duration_ms=700,
            max_gap_ms=200,
        )
        self.assertEqual(smoothed[1]["spk"], "8")
        self.assertEqual(
            smoothed[3]["spk"],
            "77",
            "overlapping speech must not be reassigned",
        )

    def test_speaker_labels_are_contiguous_in_first_appearance_order(self) -> None:
        relabeled = relabel_speakers_by_first_appearance(
            [
                {"start": 0, "end": 1, "spk": "23"},
                {"start": 1, "end": 2, "spk": "5"},
                {"start": 2, "end": 3, "spk": "23"},
            ]
        )
        self.assertEqual([item["spk"] for item in relabeled], ["0", "1", "0"])

    def test_split_long_segments_has_no_overlap_or_gap(self) -> None:
        parts = split_long_segments(
            [{"start": 0, "end": 65_000, "spk": 0}],
            max_duration_ms=28_000,
        )
        self.assertEqual([(part["start"], part["end"]) for part in parts], [
            (0, 28_000),
            (28_000, 56_000),
            (56_000, 65_000),
        ])


if __name__ == "__main__":
    unittest.main()

