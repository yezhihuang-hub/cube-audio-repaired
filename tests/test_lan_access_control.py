from __future__ import annotations

import json
from pathlib import Path
import re

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
import uvicorn

import main as application_main
from audio.api import realtime_api
from audio.service.access_control import (
    ACCESS_CODE_ENV,
    ACCESS_CODE_HEADER,
    ACCESS_DENIED_MESSAGE,
    LanAccessControlMiddleware,
    is_access_code_valid,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _http_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(LanAccessControlMiddleware)

    @app.get("/")
    def home() -> dict[str, bool]:
        return {"public": True}

    @app.get("/product-assets/app.js")
    def asset() -> dict[str, bool]:
        return {"public": True}

    @app.get("/avs/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


def test_http_access_code_is_disabled_when_environment_is_blank(monkeypatch):
    monkeypatch.setenv(ACCESS_CODE_ENV, "   ")
    with TestClient(_http_app()) as client:
        response = client.get("/avs/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_http_avs_requires_exact_access_code_and_uses_product_error(monkeypatch):
    monkeypatch.setenv(ACCESS_CODE_ENV, "lan-secret")
    with TestClient(_http_app()) as client:
        missing = client.get("/avs/health")
        wrong = client.get(
            "/avs/health", headers={ACCESS_CODE_HEADER: "wrong-secret"}
        )
        accepted = client.get(
            "/avs/health", headers={ACCESS_CODE_HEADER: "lan-secret"}
        )

    expected_error = {
        "code": 401,
        "message": ACCESS_DENIED_MESSAGE,
        "data": None,
    }
    assert missing.status_code == 401
    assert missing.json() == expected_error
    assert wrong.status_code == 401
    assert wrong.json() == expected_error
    assert "lan-secret" not in wrong.text
    assert accepted.status_code == 200


def test_public_product_and_documentation_paths_remain_accessible(monkeypatch):
    monkeypatch.setenv(ACCESS_CODE_ENV, "lan-secret")
    with TestClient(_http_app()) as client:
        assert client.get("/").status_code == 200
        assert client.get("/product-assets/app.js").status_code == 200
        assert client.get("/docs").status_code == 200
        assert client.get("/openapi.json").status_code == 200


def test_http_configuration_is_read_dynamically(monkeypatch):
    monkeypatch.delenv(ACCESS_CODE_ENV, raising=False)
    with TestClient(_http_app()) as client:
        assert client.get("/avs/health").status_code == 200
        monkeypatch.setenv(ACCESS_CODE_ENV, "enabled-now")
        assert client.get("/avs/health").status_code == 401
        assert (
            client.get(
                "/avs/health", headers={ACCESS_CODE_HEADER: "enabled-now"}
            ).status_code
            == 200
        )


def test_constant_time_comparison_accepts_unicode_configuration(monkeypatch):
    monkeypatch.setenv(ACCESS_CODE_ENV, "内网-访问码")

    assert is_access_code_valid("内网-访问码") is True
    assert is_access_code_valid("错误") is False


def test_standalone_main_defaults_to_loopback_without_access_code(monkeypatch):
    calls = []
    monkeypatch.delenv("APP_HOST", raising=False)
    monkeypatch.delenv(ACCESS_CODE_ENV, raising=False)
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: calls.append((args, kwargs)))

    application_main.main()

    assert len(calls) == 1
    assert calls[0][1]["host"] == "127.0.0.1"


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.20", "audio.local"])
def test_standalone_main_rejects_non_loopback_without_access_code(
    monkeypatch, host
):
    monkeypatch.setenv("APP_HOST", host)
    monkeypatch.delenv(ACCESS_CODE_ENV, raising=False)
    monkeypatch.setattr(
        uvicorn,
        "run",
        lambda *args, **kwargs: pytest.fail("uvicorn must not start without a code"),
    )

    with pytest.raises(RuntimeError, match="Refusing to bind APP_HOST"):
        application_main.main()


def test_standalone_main_allows_non_loopback_with_access_code(monkeypatch):
    calls = []
    monkeypatch.setenv("APP_HOST", "0.0.0.0")
    monkeypatch.setenv(ACCESS_CODE_ENV, "strong-runtime-code")
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: calls.append((args, kwargs)))

    application_main.main()

    assert len(calls) == 1
    assert calls[0][1]["host"] == "0.0.0.0"


def test_docker_non_loopback_requires_code_or_explicit_trusted_lan_opt_in():
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert 'APP_HOST=0.0.0.0' in dockerfile
    assert '${CUBE_LAN_ACCESS_CODE:-}' in dockerfile
    assert '${CUBE_ALLOW_INSECURE_LAN:-false}' in dockerfile
    assert 'CUBE_ALLOW_INSECURE_LAN=false' in dockerfile
    assert 'Refusing no-code non-loopback startup' in dockerfile
    assert 'exit 64' in dockerfile
    assert "'X-Cube-Access-Code': os.environ.get('CUBE_LAN_ACCESS_CODE', '')" in dockerfile
    assert "/avs/ready" in dockerfile
    assert "/avs/health" not in dockerfile
    assert not re.search(r"(?m)^\s*ENV\s+CUBE_LAN_ACCESS_CODE\s*=", dockerfile)


def test_vpn_compose_disables_code_only_behind_host_loopback():
    compose = (
        PROJECT_ROOT / "docs" / "handoff" / "docker-compose.vpn.example.yml"
    ).read_text(encoding="utf-8")

    assert "network_mode: host" in compose
    assert "APP_HOST: 127.0.0.1" in compose
    assert 'CUBE_LAN_ACCESS_CODE: ""' in compose
    assert "/avs/ready" in compose
    assert "ports:" not in compose
    assert "APP_HOST: 0.0.0.0" not in compose
    assert "X-Cube-Access-Code" not in compose
    assert "cap_drop:" in compose and "- ALL" in compose
    assert "no-new-privileges:true" in compose
    assert "assets/models/extracted:/opt/cube-audio/models:ro" in compose
    assert "deploy-artifacts:/opt/cube-audio/artifacts" in compose
    assert "privileged:" not in compose


class _FakeSession:
    created = 0

    def __init__(self, send, *, config):
        type(self).created += 1
        self.send = send

    async def start(self):
        await self.send({"type": "ready", "sample_rate": 16000})

    async def feed_pcm16(self, payload):
        pass

    async def stop(self, *, emit_summary=True, flush=True):
        if emit_summary:
            await self.send({"type": "session_summary"})


@pytest.mark.parametrize("candidate", [None, "wrong-secret"])
def test_websocket_rejects_missing_or_wrong_first_frame_code(
    monkeypatch, candidate
):
    monkeypatch.setenv(ACCESS_CODE_ENV, "lan-secret")
    monkeypatch.setattr(realtime_api, "RealtimeSession", _FakeSession)
    _FakeSession.created = 0
    app = FastAPI()
    app.include_router(realtime_api.router)

    start = {"type": "start", "sample_rate": 16000}
    if candidate is not None:
        start["access_code"] = candidate

    with TestClient(app) as client:
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect("/avs/audio/v1/realtime") as socket:
                socket.send_text(json.dumps(start))
                socket.receive_json()

    assert exc_info.value.code == 1008
    assert _FakeSession.created == 0
    assert "lan-secret" not in str(exc_info.value)


def test_websocket_accepts_correct_first_frame_code(monkeypatch):
    monkeypatch.setenv(ACCESS_CODE_ENV, "lan-secret")
    monkeypatch.setattr(realtime_api, "RealtimeSession", _FakeSession)
    _FakeSession.created = 0
    app = FastAPI()
    app.include_router(realtime_api.router)

    with TestClient(app) as client:
        with client.websocket_connect("/avs/audio/v1/realtime") as socket:
            socket.send_text(
                json.dumps(
                    {
                        "type": "start",
                        "sample_rate": 16000,
                        "access_code": "lan-secret",
                    }
                )
            )
            assert socket.receive_json()["type"] == "ready"
            socket.send_text(json.dumps({"type": "stop"}))
            assert socket.receive_json()["type"] == "session_summary"

    assert _FakeSession.created == 1
