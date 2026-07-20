from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
import tempfile
from unittest.mock import AsyncMock, MagicMock

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

from audio.api import identified_asr_api
from audio.core.result import R
from audio.service.audio_normalizer import AudioMetadata, NormalizedAudio
from audio.service.asr_service import PreparedUpload
from audio.service import identified_recognition_service as service


def _prepared(directory: Path) -> PreparedUpload:
    sample_rate = 16_000
    samples = np.full(sample_rate * 3, 0.05, dtype=np.float32)
    normalized_path = directory / "normalized.wav"
    source_path = directory / "source.wav"
    sf.write(normalized_path, samples, sample_rate, subtype="PCM_16")
    source_path.write_bytes(normalized_path.read_bytes())
    metadata = AudioMetadata(
        sample_rate=sample_rate,
        channels=1,
        frames=len(samples),
        duration_seconds=3.0,
        format="WAV",
        subtype="PCM_16",
        decoder="test",
        peak=0.05,
        rms=0.05,
        source_sample_rate=sample_rate,
        source_channels=1,
        source_format="WAV",
        source_subtype="PCM_16",
    )
    return PreparedUpload(
        request_id="request-1",
        original_filename="meeting.wav",
        source_path=str(source_path),
        normalized=NormalizedAudio(
            path=str(normalized_path),
            samples=samples,
            sample_rate=sample_rate,
            metadata=metadata,
        ),
    )


def test_combines_all_speaker_intervals_and_labels_known_and_unknown(monkeypatch) -> None:
    with tempfile.TemporaryDirectory() as temporary:
        prepared = _prepared(Path(temporary))

        @asynccontextmanager
        async def fake_normalized_upload(_file):
            yield prepared

        worker_result = {
            "key": "meeting_request-1",
            "text": "今天好可以开始短句",
            "start": 0,
            "end": 3000,
            "segments": [
                {"start": 0, "end": 600, "spk": "B", "text": "今天好", "status": "ok"},
                {"start": 600, "end": 1100, "spk": "A", "text": "可以", "status": "ok"},
                {"start": 1100, "end": 1800, "spk": "B", "text": "开始", "status": "ok"},
                {"start": 1800, "end": 2000, "spk": "C", "text": "短句", "status": "ok"},
            ],
            "sentence_info": [],
            "warnings": [],
            "model_metadata": {"asr": "mock"},
        }
        observed_frames: list[int] = []

        def fake_extract(path: str, *, timeout=None):
            observed_frames.append(sf.info(path).frames)
            return {"embedding": [1.0, 0.0], "model_metadata": {"speaker": "mock"}}

        identify = MagicMock(
            side_effect=[
                {
                    "identified_speaker_id": "张三",
                    "accepted": True,
                    "threshold": 0.6,
                    "threshold_source": "request",
                    "matches": [{"speaker_id": "张三", "score": 0.91}],
                },
                {
                    "identified_speaker_id": None,
                    "accepted": False,
                    "threshold": 0.6,
                    "threshold_source": "request",
                    "matches": [{"speaker_id": "张三", "score": 0.2}],
                },
            ]
        )
        monkeypatch.setattr(service, "normalized_upload", fake_normalized_upload)
        monkeypatch.setattr(service.sherpa_onnx_model_service, "start", MagicMock())
        monkeypatch.setattr(
            service.sherpa_onnx_model_service,
            "generate",
            MagicMock(return_value=[worker_result]),
        )
        monkeypatch.setattr(
            service.sherpa_onnx_model_service, "extract_embedding", fake_extract
        )
        monkeypatch.setattr(service.voiceprint_service, "identify", identify)

        upload = UploadFile(filename="meeting.wav", file=BytesIO(b"unused"))
        response = asyncio.run(
            service.recognize_identified_audio(
                upload,
                "zh-CN",
                num_speakers=3,
                identity_threshold=0.6,
            )
        )

    result = response.data[0]
    identities = {item["original_spk"]: item for item in result["speaker_identities"]}
    assert identities["B"]["speaker_label"] == "张三"
    assert identities["B"]["identity_status"] == "enrolled"
    assert identities["A"]["speaker_label"] == "陌生人1"
    assert identities["A"]["reason"] == "below_identity_threshold"
    assert identities["C"]["speaker_label"] == "陌生人2"
    assert identities["C"]["reason"] == "insufficient_speaker_audio"
    assert observed_frames == [20_800, 8_000]
    assert identify.call_count == 2, "the short speaker must not invoke embedding/lookup"
    assert [item["speaker_label"] for item in result["segments"]] == [
        "张三",
        "陌生人1",
        "张三",
        "陌生人2",
    ]
    assert result["display_segments"] == result["segments"]
    assert result["transcript_lines"][0] == "[00:00.000–00:00.600] 张三：今天好"
    assert result["request_id"] == "request-1"
    assert result["model_metadata"]["diarization_requested"] is True
    assert result["model_metadata"]["speaker_identity_requested"] is True


def test_rejects_invalid_identity_threshold_before_starting_model(monkeypatch) -> None:
    start = MagicMock()
    monkeypatch.setattr(service.sherpa_onnx_model_service, "start", start)
    upload = UploadFile(filename="meeting.wav", file=BytesIO(b"unused"))
    try:
        asyncio.run(
            service.recognize_identified_audio(upload, identity_threshold=float("nan"))
        )
    except HTTPException as exc:
        assert exc.status_code == 422
        assert "identity_threshold" in str(exc.detail)
    else:  # pragma: no cover - assertion clarity
        raise AssertionError("NaN identity threshold should be rejected")
    start.assert_not_called()


def test_http_endpoint_forwards_multipart_product_options(monkeypatch) -> None:
    recognize = AsyncMock(return_value=R.ok([{"request_id": "api-test"}]))
    monkeypatch.setattr(identified_asr_api, "recognize_identified_audio", recognize)
    app = FastAPI()
    app.include_router(identified_asr_api.router)

    with TestClient(app) as client:
        response = client.post(
            "/avs/audio/v1/recognition/identified",
            files={"file": ("meeting.wav", b"RIFFtest", "audio/wav")},
            data={
                "language": "zh-CN",
                "num_speakers": "2",
                "identity_threshold": "0.65",
            },
        )

    assert response.status_code == 200
    assert response.json()["data"][0]["request_id"] == "api-test"
    args, kwargs = recognize.await_args
    assert args[1] == "zh-CN"
    assert kwargs == {"num_speakers": 2, "identity_threshold": 0.65}


def test_speaker_embedding_failure_does_not_discard_file_transcript(monkeypatch) -> None:
    with tempfile.TemporaryDirectory() as temporary:
        prepared = _prepared(Path(temporary))

        @asynccontextmanager
        async def fake_normalized_upload(_file):
            yield prepared

        worker_result = {
            "key": "meeting_request-1",
            "text": "识别仍然保留",
            "start": 0,
            "end": 1000,
            "segments": [
                {
                    "start": 0,
                    "end": 1000,
                    "spk": "0",
                    "text": "识别仍然保留",
                    "status": "ok",
                }
            ],
            "sentence_info": [],
            "warnings": [],
            "model_metadata": {},
        }
        monkeypatch.setattr(service, "normalized_upload", fake_normalized_upload)
        monkeypatch.setattr(service.sherpa_onnx_model_service, "start", MagicMock())
        monkeypatch.setattr(
            service.sherpa_onnx_model_service,
            "generate",
            MagicMock(return_value=[worker_result]),
        )
        monkeypatch.setattr(
            service.sherpa_onnx_model_service,
            "extract_embedding",
            MagicMock(side_effect=RuntimeError("unusable speaker track")),
        )

        response = asyncio.run(
            service.recognize_identified_audio(
                UploadFile(filename="meeting.wav", file=BytesIO(b"unused"))
            )
        )

    result = response.data[0]
    assert result["text"] == "识别仍然保留"
    assert result["segments"][0]["speaker_label"] == "陌生人1"
    assert result["speaker_identities"][0]["reason"] == "speaker_identity_failed"
