from __future__ import annotations

import unittest

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

from diarization_metrics import RTTMSegment, score_recording


def segment(start: float, end: float, speaker: str, recording: str = "meeting") -> RTTMSegment:
    return RTTMSegment(recording, start, end - start, speaker)


class DiarizationMetricTests(unittest.TestCase):
    def test_perfect_mapping_ignores_anonymous_label_names(self) -> None:
        reference = [segment(0, 1, "Alice"), segment(1, 2, "Bob")]
        system = [segment(0, 1, "speaker_9"), segment(1, 2, "speaker_3")]
        score = score_recording(reference, system, duration=2, collar=0, frame_step=0.01)
        self.assertAlmostEqual(score["der"], 0.0)
        self.assertAlmostEqual(score["jer"], 0.0)

    def test_empty_failed_hypothesis_counts_full_miss(self) -> None:
        reference = [segment(0, 2, "Alice")]
        score = score_recording(reference, [], duration=2, collar=0, frame_step=0.01)
        self.assertAlmostEqual(score["miss_rate"], 1.0)
        self.assertAlmostEqual(score["der"], 1.0)
        self.assertAlmostEqual(score["jer"], 1.0)

    def test_oversegmentation_causes_confusion_and_count_error(self) -> None:
        reference = [segment(0, 1, "Alice")]
        system = [segment(0, 0.5, "x"), segment(0.5, 1, "y")]
        score = score_recording(reference, system, duration=1, collar=0, frame_step=0.01)
        self.assertEqual(score["speaker_count_abs_error"], 1)
        self.assertAlmostEqual(score["confusion_rate"], 0.5)
        self.assertAlmostEqual(score["der"], 0.5)

    def test_false_alarm_outside_reference_speech(self) -> None:
        reference = [segment(0, 1, "Alice")]
        system = [segment(0, 2, "x")]
        score = score_recording(reference, system, duration=2, collar=0, frame_step=0.01)
        self.assertAlmostEqual(score["false_alarm_rate"], 1.0)
        self.assertAlmostEqual(score["der"], 1.0)

    def test_overlap_is_included(self) -> None:
        reference = [segment(0, 2, "Alice"), segment(1, 2, "Bob")]
        system = [segment(0, 2, "x"), segment(1, 2, "y")]
        score = score_recording(reference, system, duration=2, collar=0, frame_step=0.01)
        self.assertAlmostEqual(score["der"], 0.0)


if __name__ == "__main__":
    unittest.main()

