from __future__ import annotations

import tempfile
import sys
import types
import unittest
from pathlib import Path

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

try:
    import fastapi  # noqa: F401
except ImportError:
    fastapi_stub = types.ModuleType("fastapi")
    fastapi_stub.UploadFile = type("UploadFile", (), {})
    sys.modules["fastapi"] = fastapi_stub

# Store/scoring tests do not call model inference.  Allow this pure contract to
# run before the application dependency set is installed, while packaging and
# HTTP tests remain responsible for real integration imports.
try:
    from audio.service.asr.sherpa_onnx_model_service import sherpa_onnx_model_service  # noqa: F401
except Exception:
    model_stub = types.ModuleType("audio.service.asr.sherpa_onnx_model_service")
    model_stub.sherpa_onnx_model_service = None
    sys.modules["audio.service.asr.sherpa_onnx_model_service"] = model_stub

try:
    from audio.service.asr_service import normalized_upload  # noqa: F401
except Exception:
    service_stub = types.ModuleType("audio.service.asr_service")
    service_stub.normalized_upload = None
    sys.modules["audio.service.asr_service"] = service_stub

try:
    from audio.service.voiceprint_service import (
        VoiceprintService,
        VoiceprintStoreError,
        cosine_similarity,
        normalize_embedding,
    )

    VOICEPRINT_AVAILABLE = True
    VOICEPRINT_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - dependency installation stage
    VOICEPRINT_AVAILABLE = False
    VOICEPRINT_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


@unittest.skipUnless(VOICEPRINT_AVAILABLE, f"voiceprint dependencies unavailable: {VOICEPRINT_IMPORT_ERROR}")
class VoiceprintContractTests(unittest.TestCase):
    def test_score_and_threshold_semantics(self) -> None:
        self.assertAlmostEqual(cosine_similarity([1, 0], [2, 0]), 1.0)
        with tempfile.TemporaryDirectory() as temporary:
            service = VoiceprintService(Path(temporary) / "voiceprints.json")
            service.enroll("alice", [1, 0])
            accepted = service.verify("alice", [0.6, 0.8], threshold=0.6)
            self.assertAlmostEqual(accepted["score"], 0.6)
            self.assertTrue(accepted["verified"], "threshold must be inclusive")
            rejected = service.verify("alice", [0, 1], threshold=0.6)
            self.assertFalse(rejected["verified"])
            self.assertEqual(accepted["threshold_source"], "request")

    def test_default_threshold_is_never_claimed_as_calibrated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            service = VoiceprintService(Path(temporary) / "voiceprints.json")
            service.enroll("alice", [1, 0])
            result = service.verify("alice", [1, 0])
            self.assertEqual(result["threshold_source"], "deployment_default_unvalidated")

    def test_enroll_updates_centroid_and_identify_ranks_scores(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            service = VoiceprintService(Path(temporary) / "voiceprints.json")
            first = service.enroll("alice", [1, 0])
            second = service.enroll("alice", [0.8, 0.2])
            service.enroll("bob", [0, 1])
            self.assertEqual(first["sample_count"], 1)
            self.assertEqual(second["sample_count"], 2)
            result = service.identify([1, 0], top_k=2, threshold=0.5)
            self.assertTrue(result["accepted"])
            self.assertEqual(result["identified_speaker_id"], "alice")
            self.assertGreater(result["matches"][0]["score"], result["matches"][1]["score"])

    def test_bad_embeddings_and_thresholds_are_rejected(self) -> None:
        with self.assertRaises(VoiceprintStoreError):
            normalize_embedding([])
        with tempfile.TemporaryDirectory() as temporary:
            service = VoiceprintService(Path(temporary) / "voiceprints.json")
            service.enroll("alice", [1, 0])
            with self.assertRaises(VoiceprintStoreError):
                service.verify("alice", [1, 0], threshold=1.1)
            with self.assertRaises(VoiceprintStoreError):
                service.verify("alice", [1, 0, 0], threshold=0.5)


if __name__ == "__main__":
    unittest.main()
