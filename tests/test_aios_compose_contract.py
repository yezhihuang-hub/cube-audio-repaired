from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMPOSE = PROJECT_ROOT / "compose.aios.yml"


def test_aios_compose_preserves_host_and_internal_service_contracts() -> None:
    text = COMPOSE.read_text(encoding="utf-8")

    assert "image: cube-audio-qwen3:0.6b" in text
    assert 'container_name: "${CUBE_AUDIO_CONTAINER_NAME:-cube-audio}"' in text
    assert (
        '"${CUBE_AUDIO_BIND_IP:-0.0.0.0}:'
        '${CUBE_AUDIO_HOST_PORT:-8088}:8088"'
    ) in text
    assert 'name: "${CUBE_AUDIO_NETWORK:-cube-network}"' in text
    assert "external: true" in text
    assert "CUBE_LAN_ACCESS_CODE: \"\"" in text
    assert 'CUBE_ALLOW_INSECURE_LAN: "true"' in text
    assert "QWEN3_ASR_DEVICE: cpu" in text
    assert "QWEN3_ASR_DTYPE: float32" in text
    assert "QWEN3_ASR_BATCH_SIZE: 1" in text
    assert ":/opt/cube-audio/models:ro\"" in text
    assert "/avs/ready" in text
