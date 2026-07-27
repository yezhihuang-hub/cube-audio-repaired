from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "download_qwen3_asr_model.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("download_qwen3_asr_model", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_model_url_uses_the_official_endpoint_by_default(monkeypatch):
    module = _load_module()
    monkeypatch.delenv("QWEN3_ASR_ENDPOINT", raising=False)

    assert module.model_url("config.json") == (
        "https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf/resolve/"
        "7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c/config.json?download=true"
    )


def test_model_url_accepts_a_verified_https_mirror(monkeypatch):
    module = _load_module()
    monkeypatch.setenv("QWEN3_ASR_ENDPOINT", "https://hf-mirror.com/")

    assert module.model_url("config.json").startswith(
        "https://hf-mirror.com/Qwen/Qwen3-ASR-0.6B-hf/resolve/"
    )


def test_model_url_rejects_an_insecure_mirror(monkeypatch):
    module = _load_module()
    monkeypatch.setenv("QWEN3_ASR_ENDPOINT", "http://example.invalid")

    with pytest.raises(ValueError, match="must be an HTTPS URL"):
        module.model_url("config.json")
