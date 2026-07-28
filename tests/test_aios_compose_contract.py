from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMPOSE = PROJECT_ROOT / "compose.aios.yml"


def test_aios_compose_preserves_host_and_internal_service_contracts() -> None:
    text = COMPOSE.read_text(encoding="utf-8")

    assert "image: cube-audio-sherpa-qwen3:0.6b-fp32" in text
    assert 'container_name: "${CUBE_AUDIO_CONTAINER_NAME:-cube-audio}"' in text
    assert (
        '"${CUBE_AUDIO_BIND_IP:-0.0.0.0}:'
        '${CUBE_AUDIO_HOST_PORT:-8088}:8088"'
    ) in text
    assert 'name: "${CUBE_AUDIO_NETWORK:-cube-network}"' in text
    assert "external: true" in text
    assert "CUBE_LAN_ACCESS_CODE: \"\"" in text
    assert 'CUBE_ALLOW_INSECURE_LAN: "true"' in text
    assert "QWEN3_ASR_BACKEND: sherpa-onnx" in text
    assert (
        "SHERPA_QWEN3_ASR_MODEL_PATH: "
        "/opt/cube-audio/models/"
        "sherpa-onnx-qwen3-asr-0.6B-fp32/model_0.6B"
    ) in text
    assert "SHERPA_QWEN3_ENCODER_FILE: encoder.onnx" in text
    assert "SHERPA_QWEN3_DECODER_FILE: decoder.onnx" in text
    environment_lines = {line.strip() for line in text.splitlines()}
    assert not any(
        line.startswith("QWEN3_ASR_MODEL_PATH:")
        for line in environment_lines
    )
    assert not any(
        line.startswith("QWEN3_ASR_DEVICE:") for line in environment_lines
    )
    assert not any(
        line.startswith("QWEN3_ASR_DTYPE:") for line in environment_lines
    )
    assert "QWEN3_ASR_BATCH_SIZE: 1" in text
    assert "DIARIZATION_SPECTRAL_MAX_SPEAKERS" in text
    assert "DIARIZATION_SPECTRAL_MERGE_COSINE" in text
    assert "DIARIZATION_PARAGRAPH_MERGE_GAP_MS" in text
    assert ":/opt/cube-audio/models:ro\"" in text
    assert "/avs/ready" in text
