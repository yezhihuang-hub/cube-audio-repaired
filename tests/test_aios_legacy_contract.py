from __future__ import annotations

import re
from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

from audio.api import asr_api
from audio.core.result import R
from audio.service import asr_service


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(asr_api.router)
    return TestClient(app)


def test_openapi_keeps_original_aios_parameters_and_optional_extensions() -> None:
    with _client() as client:
        operation = client.get("/openapi.json").json()["paths"][
            "/avs/audio/v1/recognition"
        ]["post"]

    request_schema = operation["requestBody"]["content"]["multipart/form-data"][
        "schema"
    ]
    assert "$ref" in request_schema

    schema_name = request_schema["$ref"].rsplit("/", 1)[-1]
    with _client() as client:
        document = client.get("/openapi.json").json()
    body_schema = document["components"]["schemas"][schema_name]

    properties = body_schema["properties"]
    assert {"file", "hotwords", "language"} <= properties.keys()
    assert body_schema["required"] == ["file"]
    assert properties["language"]["default"] == "zh-CN"
    assert properties["diarize"]["default"] is True
    assert properties["allow_partial"]["default"] is False
    assert "num_speakers" in properties


def test_recognition_filters_internal_fields_to_exact_legacy_json(
    monkeypatch,
) -> None:
    monkeypatch.setattr(asr_api.time, "time", lambda: 1785168000.75)
    recognize = AsyncMock(
        return_value=R.ok(
            [
                {
                    "key": "meeting",
                    "request_id": "request-private",
                    "text": "今天开会。好的。",
                    "start": 0,
                    "end": 3200,
                    "timestamp": [[0, 2000], [2100, 3200]],
                    "sentence_info": [
                        {
                            "text": "今天开会。",
                            "start": 0,
                            "end": 2000,
                            "spk": "0",
                            "status": "ok",
                            "error": None,
                            "speaker_embedding": [0.1, 0.2],
                        },
                        {
                            "text": "好的。",
                            "start": 2100,
                            "end": 3200,
                            "spk": 1,
                            "status": "ok",
                        },
                    ],
                    "segments": [{"text": "must not leak"}],
                    "partial": False,
                    "warnings": [],
                    "no_speech": False,
                    "audio_metadata": {"sample_rate": 16000},
                    "model_metadata": {"provider": "qwen3-asr"},
                }
            ]
        )
    )
    monkeypatch.setattr(asr_service, "recognize_audio", recognize)

    with _client() as client:
        response = client.post(
            "/avs/audio/v1/recognition",
            files={"file": ("meeting.wav", b"RIFFtest", "audio/wav")},
            data={
                "hotwords": "AIOS,摩尔线程",
                "language": "zh-CN",
                "diarize": "true",
                "num_speakers": "2",
                "allow_partial": "false",
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "code": 200,
        "message": "",
        "data": [
            {
                "key": "temp_1785168000_meeting",
                "text": "今天开会。好的。",
                "start": 0,
                "end": 3200,
                "sentence_info": [
                    {
                        "text": "今天开会。",
                        "start": 0,
                        "end": 2000,
                        "spk": 0,
                    },
                    {
                        "text": "好的。",
                        "start": 2100,
                        "end": 3200,
                        "spk": 1,
                    },
                ],
            }
        ],
    }
    assert re.fullmatch(
        r"temp_[0-9]{10}_[0-9A-Za-z._\-\u4e00-\u9fff]+",
        response.json()["data"][0]["key"],
    )
    assert recognize.return_value.data[0]["key"] == "meeting"
    assert recognize.return_value.data[0]["request_id"] == "request-private"
    args, kwargs = recognize.await_args
    assert args[1:3] == ("AIOS,摩尔线程", "zh-CN")
    assert kwargs == {
        "diarize": True,
        "num_speakers": 2,
        "allow_partial": False,
    }


def test_legacy_key_uses_safe_path_free_basename_without_extension() -> None:
    key = asr_api._legacy_response_key(
        r"..\private/folder/meeting notes?.final.wav",
        epoch_seconds=1785168001,
    )

    assert key == "temp_1785168001_meeting_notes_.final"
    assert re.fullmatch(
        r"temp_[0-9]{10}_[0-9A-Za-z._\-\u4e00-\u9fff]+",
        key,
    )
    assert "/" not in key
    assert "\\" not in key
    assert not key.endswith(".wav")


def test_original_three_parameter_request_uses_extension_defaults(monkeypatch) -> None:
    recognize = AsyncMock(
        return_value=R.ok(
            [
                {
                    "key": "legacy",
                    "text": "",
                    "start": 0,
                    "end": 0,
                    "sentence_info": [],
                }
            ]
        )
    )
    monkeypatch.setattr(asr_service, "recognize_audio", recognize)

    with _client() as client:
        response = client.post(
            "/avs/audio/v1/recognition",
            files={"file": ("legacy.wav", b"RIFFtest", "audio/wav")},
            data={"hotwords": "", "language": "zh-CN"},
        )

    assert response.status_code == 200
    _, kwargs = recognize.await_args
    assert kwargs == {
        "diarize": True,
        "num_speakers": None,
        "allow_partial": False,
    }
