from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import httpx

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

import run_product_acceptance


def test_product_acceptance_forwards_access_code_without_recording_secret(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"acceptance fixture")
    output_dir = tmp_path / "output"
    access_code = "server-secret"
    speaker_id = "acceptance-speaker"

    client = mock.MagicMock()
    client.__enter__.return_value = client
    client.__exit__.return_value = None
    client.get.return_value = httpx.Response(
        200,
        json={"status": "ready"},
        request=httpx.Request("GET", "http://127.0.0.1:8088/avs/health"),
    )
    api_results = [
        {
            "code": 200,
            "data": {
                "enrollment": {"speaker_id": speaker_id, "dimension": 2},
                "extraction": {
                    "embedding": [1.0, 0.0],
                    "dimension": 2,
                    "model_metadata": {
                        "speaker_embedding_model_file": "speaker.onnx"
                    },
                },
            },
        },
        {
            "code": 200,
            "data": {
                "accepted": True,
                "identified_speaker_id": speaker_id,
                "extraction": {
                    "embedding": [1.0, 0.0],
                    "dimension": 2,
                    "model_metadata": {
                        "speaker_embedding_model_sha256": "a" * 64
                    },
                },
            },
        },
        {"code": 200, "data": [{"text": "test transcript"}]},
        {
            "code": 200,
            "data": [
                {"display_segments": [{"speaker_label": speaker_id}]}
            ],
        },
    ]
    realtime_events = [
        {"type": "ready"},
        {
            "type": "segment",
            "speaker_label": speaker_id,
            "identity": {"embedding": [1.0, 0.0], "dimension": 2},
        },
        {"type": "session_summary"},
    ]

    with (
        mock.patch.object(
            run_product_acceptance.httpx,
            "Client",
            return_value=client,
        ) as client_factory,
        mock.patch.object(run_product_acceptance, "_post_audio", side_effect=api_results),
        mock.patch.object(
            run_product_acceptance,
            "_run_realtime",
            new=mock.AsyncMock(return_value=realtime_events),
        ) as realtime,
    ):
        result = run_product_acceptance.run(
            "http://127.0.0.1:8088",
            audio,
            speaker_id,
            output_dir,
            access_code,
        )

    assert result["passed"] is True
    assert result["access_code_supplied"] is True
    assert result["enrollment"]["data"]["extraction"]["embedding"] == [1.0, 0.0]
    assert result["identify"]["data"]["extraction"]["embedding"] == [1.0, 0.0]
    assert result["realtime_events"][1]["identity"]["embedding"] == [1.0, 0.0]
    client_factory.assert_called_once_with(
        timeout=180,
        trust_env=False,
        headers={"X-Cube-Access-Code": access_code},
    )
    realtime.assert_awaited_once_with(
        "ws://127.0.0.1:8088/avs/audio/v1/realtime",
        audio,
        access_code,
    )
    artifact_text = (output_dir / "product_acceptance.json").read_text(
        encoding="utf-8"
    )
    assert access_code not in artifact_text
    artifact = json.loads(artifact_text)
    assert artifact["access_code_supplied"] is True
    assert "embedding" not in artifact["enrollment"]["data"]["extraction"]
    assert artifact["enrollment"]["data"]["extraction"]["dimension"] == 2
    assert artifact["enrollment"]["data"]["extraction"]["model_metadata"] == {
        "speaker_embedding_model_file": "speaker.onnx"
    }
    assert "embedding" not in artifact["identify"]["data"]["extraction"]
    assert artifact["identify"]["data"]["extraction"]["dimension"] == 2
    assert artifact["identify"]["data"]["extraction"]["model_metadata"] == {
        "speaker_embedding_model_sha256": "a" * 64
    }
    assert "embedding" not in artifact["realtime_events"][1]["identity"]
    assert artifact["realtime_events"][1]["identity"]["dimension"] == 2

    persisted_events = [
        json.loads(line)
        for line in (output_dir / "realtime_events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert "embedding" not in persisted_events[1]["identity"]
    assert persisted_events[1]["identity"]["dimension"] == 2
