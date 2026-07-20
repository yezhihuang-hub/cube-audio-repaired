from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

from benchmark_common import (
    HTTPResult,
    establish_run_manifest,
    cosine_similarity,
    decide_same_speaker,
    edit_counts,
    extract_embedding,
    extract_recognition,
    normalize_asr_text,
    require_business_success,
    verification_metrics,
)


class ASRMetricTests(unittest.TestCase):
    def test_fixed_normalization_protocol(self) -> None:
        self.assertEqual(normalize_asr_text("ＡＢＣ，中国！ １２3\tX"), "abc中国123x")
        # No semantic/traditional conversion is allowed.
        self.assertEqual(normalize_asr_text("裏/里"), "裏里")

    def test_edit_operation_counts(self) -> None:
        self.assertEqual(edit_counts("abc", "adc").substitutions, 1)
        self.assertEqual(edit_counts("abc", "ac").deletions, 1)
        self.assertEqual(edit_counts("abc", "abdc").insertions, 1)

    def test_failed_utterance_is_full_deletion(self) -> None:
        counts = edit_counts("公开测试不可跳过", "")
        self.assertEqual(counts.deletions, len("公开测试不可跳过"))
        self.assertEqual(counts.errors, counts.reference_length)
        self.assertEqual(counts.rate, 1.0)

    def test_micro_cer_uses_total_reference_characters(self) -> None:
        short = edit_counts("a", "")
        long = edit_counts("bcdefghij", "bcdefghij")
        micro_cer = (short.errors + long.errors) / (
            short.reference_length + long.reference_length
        )
        macro_cer = (short.rate + long.rate) / 2
        self.assertAlmostEqual(micro_cer, 0.1)
        self.assertAlmostEqual(macro_cer, 0.5)
        self.assertNotEqual(micro_cer, macro_cer)


class SpeakerMetricTests(unittest.TestCase):
    def test_cosine_and_threshold_are_inclusive(self) -> None:
        self.assertAlmostEqual(cosine_similarity([1, 0], [3, 0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 4]), 0.0)
        self.assertAlmostEqual(cosine_similarity([1, 0], [-2, 0]), -1.0)
        self.assertTrue(decide_same_speaker(0.5, 0.5))
        self.assertFalse(decide_same_speaker(0.499, 0.5))

    def test_cosine_rejects_bad_vectors(self) -> None:
        with self.assertRaises(ValueError):
            cosine_similarity([], [])
        with self.assertRaises(ValueError):
            cosine_similarity([0, 0], [1, 0])
        with self.assertRaises(ValueError):
            cosine_similarity([1], [1, 2])

    def test_perfect_verification_metrics(self) -> None:
        metrics = verification_metrics(
            [True, True, False, False],
            [0.9, 0.8, 0.2, 0.1],
        )
        self.assertEqual(metrics.eer, 0.0)
        self.assertEqual(metrics.min_dcf, 0.0)
        self.assertEqual(metrics.min_dcf_normalized, 0.0)

    def test_eer_interpolation_and_normalized_min_dcf(self) -> None:
        metrics = verification_metrics(
            [True, True, False, False],
            [0.9, 0.4, 0.6, 0.1],
            p_target=0.01,
        )
        self.assertAlmostEqual(metrics.eer, 0.5)
        # Matches 3D-Speaker's official compute_pmiss_pfa_rbst +
        # compute_eer + compute_c_norm convention at Ptarget=0.01.
        self.assertAlmostEqual(metrics.min_dcf, 0.005)
        self.assertAlmostEqual(metrics.min_dcf_normalized, 0.5)

    def test_tied_scores_are_evaluated_as_one_threshold_group(self) -> None:
        metrics = verification_metrics(
            [True, False, True, False],
            [0.5, 0.5, 0.0, 0.0],
            p_target=0.01,
        )
        self.assertAlmostEqual(metrics.eer, 0.5)
        self.assertAlmostEqual(metrics.min_dcf_normalized, 1.0)


class RunManifestTests(unittest.TestCase):
    def test_resume_requires_exact_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "run_manifest.json"
            fingerprint = {
                "endpoint": "http://127.0.0.1:9999/example",
                "model_sha256": "a" * 64,
                "service_version": "test-v1",
                "preprocessing_description": "16 kHz mono float32",
                "transcript_sha256": "b" * 64,
            }
            created = establish_run_manifest(path, fingerprint, resume=False)
            resumed = establish_run_manifest(path, fingerprint, resume=True)
            self.assertEqual(created["fingerprint_sha256"], resumed["fingerprint_sha256"])

            changed = dict(fingerprint, service_version="test-v2")
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                establish_run_manifest(path, changed, resume=True)

    def test_legacy_cache_without_manifest_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            legacy = root / "records.jsonl"
            legacy.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "legacy output"):
                establish_run_manifest(
                    root / "run_manifest.json",
                    {"endpoint": "http://127.0.0.1:9999/example"},
                    resume=True,
                    protected_artifacts=(legacy,),
                )


class HTTPResponseAdapterTests(unittest.TestCase):
    def test_old_chunk_list_is_still_readable_for_baseline_comparison(self) -> None:
        payload = {
            "code": 200,
            "data": [
                {"text": "前", "sentence_info": [{"start": 0, "end": 10, "spk": 0}]},
                {"text": "后", "sentence_info": [{"start": 10, "end": 20, "spk": 0}]},
            ],
        }
        text, segments, no_speech = extract_recognition(payload)
        self.assertEqual(text, "前后")
        self.assertEqual(len(segments), 2)
        self.assertFalse(no_speech)

    def test_new_single_document_shape(self) -> None:
        payload = {
            "code": 200,
            "data": [{"text": "完整", "segments": [], "no_speech": False}],
        }
        text, segments, no_speech = extract_recognition(payload)
        self.assertEqual((text, segments, no_speech), ("完整", [], False))

    def test_business_error_is_not_treated_as_success(self) -> None:
        result = HTTPResult(200, 1.0, {"code": 50060, "message": "failed"}, "")
        with self.assertRaises(RuntimeError):
            require_business_success(result)
        missing_code = HTTPResult(200, 1.0, {"data": []}, "")
        with self.assertRaises(RuntimeError):
            require_business_success(missing_code)

    def test_embedding_response_variants(self) -> None:
        self.assertEqual(extract_embedding({"data": {"embedding": [0, 1]}}), [0.0, 1.0])
        self.assertEqual(extract_embedding({"data": [0.5, -0.5]}), [0.5, -0.5])


if __name__ == "__main__":
    unittest.main()
