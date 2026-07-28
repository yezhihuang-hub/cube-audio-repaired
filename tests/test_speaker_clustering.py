from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

from audio.service.speaker_clustering import (
    compress_labeled_windows,
    speaker_windows,
    spectral_cluster_labels,
)


class SpeakerWindowTests(unittest.TestCase):
    def test_windows_follow_three_d_speaker_duration_and_step(self) -> None:
        self.assertEqual(
            speaker_windows([(0.0, 3.0)]),
            [(0.0, 1.5), (0.75, 2.25), (1.5, 3.0)],
        )

    def test_short_invalid_ranges_are_skipped(self) -> None:
        self.assertEqual(
            speaker_windows([(2.0, 1.0), (3.0, 3.4), (4.0, 4.6)]),
            [(4.0, 4.6)],
        )


class SpectralClusterAdapterTests(unittest.TestCase):
    def test_two_well_separated_speakers_are_stable(self) -> None:
        first = np.tile([1.0, 0.0, 0.0], (12, 1))
        second = np.tile([0.0, 1.0, 0.0], (12, 1))
        matrix = np.concatenate([first, second]).astype(np.float32)

        labels_a = spectral_cluster_labels(
            matrix,
            minimum_cluster_size=0,
            merge_cosine=0.99,
        )
        labels_b = spectral_cluster_labels(
            matrix,
            minimum_cluster_size=0,
            merge_cosine=0.99,
        )

        self.assertEqual(labels_a, labels_b)
        self.assertEqual(len(set(labels_a)), 2)
        self.assertEqual(len(set(labels_a[:12])), 1)
        self.assertEqual(len(set(labels_a[12:])), 1)
        self.assertNotEqual(labels_a[0], labels_a[-1])

    def test_single_embedding_is_a_single_speaker(self) -> None:
        self.assertEqual(
            spectral_cluster_labels(np.asarray([[1.0, 0.0]])),
            [0],
        )

    def test_unknown_count_uses_generic_api_bound_not_six(self) -> None:
        # This is a contract test for the removed project-specific six-speaker
        # cap.  Exact spectral quality is covered by public RTTM evaluation.
        matrix = np.eye(8, dtype=np.float32)
        with patch(
            "audio.service.speaker_clustering.SpectralClusterer"
        ) as clusterer_type:
            clusterer_type.return_value.predict.return_value = np.arange(8)
            labels = spectral_cluster_labels(
                matrix,
                max_speakers=20,
                minimum_cluster_size=0,
                merge_cosine=1.0,
            )
        self.assertEqual(len(set(labels)), 8)
        self.assertEqual(clusterer_type.call_args.kwargs["max_clusters"], 7)


class WindowCompressionTests(unittest.TestCase):
    def test_same_label_overlap_is_merged_and_change_uses_midpoint(self) -> None:
        self.assertEqual(
            compress_labeled_windows(
                [(0.0, 1.5), (0.75, 2.25), (1.5, 3.0)],
                [0, 0, 1],
            ),
            [
                {"start": 0, "end": 1875, "spk": "0"},
                {"start": 1875, "end": 3000, "spk": "1"},
            ],
        )

    def test_speech_gap_is_not_filled(self) -> None:
        self.assertEqual(
            compress_labeled_windows(
                [(0.0, 1.0), (3.0, 4.0)],
                [0, 0],
            ),
            [
                {"start": 0, "end": 1000, "spk": "0"},
                {"start": 3000, "end": 4000, "spk": "0"},
            ],
        )


if __name__ == "__main__":
    unittest.main()
