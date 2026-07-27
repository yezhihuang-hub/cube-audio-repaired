from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "download_qwen3_asr_model.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "download_qwen3_asr_model", SCRIPT
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _small_contract() -> tuple[
    dict[str, tuple[str, int, str]],
    dict[str, bytes],
]:
    contents = {
        "conv_frontend.onnx": b"frontend",
        "tokenizer/vocab.json": b'{"hello": 1}',
    }
    contract = {
        "conv_frontend.onnx": (
            "model_0.6B/conv_frontend.onnx",
            len(contents["conv_frontend.onnx"]),
            _digest(contents["conv_frontend.onnx"]),
        ),
        "tokenizer/vocab.json": (
            "tokenizer/vocab.json",
            len(contents["tokenizer/vocab.json"]),
            _digest(contents["tokenizer/vocab.json"]),
        ),
    }
    return contract, contents


def test_model_url_pins_modelscope_repository_and_revision(monkeypatch):
    module = _load_module()
    monkeypatch.delenv("SHERPA_QWEN3_ASR_ENDPOINT", raising=False)

    assert module.model_url("model_0.6B/decoder.onnx.data") == (
        "https://modelscope.cn/models/zengshuishui/Qwen3-ASR-onnx/"
        "resolve/9c182309f7bb075f241424441add9e16c5086dfb/"
        "model_0.6B/decoder.onnx.data"
    )


def test_model_url_accepts_only_credential_free_https(monkeypatch):
    module = _load_module()
    monkeypatch.setenv(
        "SHERPA_QWEN3_ASR_ENDPOINT", "https://model-mirror.example/"
    )
    assert module.model_url("tokenizer/vocab.json").startswith(
        "https://model-mirror.example/models/"
    )

    for endpoint in (
        "http://example.invalid",
        "https://user:secret@example.invalid",
        "https://example.invalid?token=secret",
    ):
        monkeypatch.setenv("SHERPA_QWEN3_ASR_ENDPOINT", endpoint)
        with pytest.raises(ValueError, match="credential-free HTTPS URL"):
            module.model_url("tokenizer/vocab.json")


def test_copy_snapshot_accepts_modelscope_source_layout(
    tmp_path: Path, monkeypatch
):
    module = _load_module()
    contract, contents = _small_contract()
    monkeypatch.setattr(module, "MODEL_FILES", contract)
    source = tmp_path / "modelscope"
    target = tmp_path / "installed"

    for target_name, (source_name, _, _) in contract.items():
        path = source / source_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents[target_name])

    module.copy_snapshot(source, target)

    for target_name, expected in contents.items():
        assert (target / target_name).read_bytes() == expected
    assert not list(target.rglob("*.copying"))


def test_copy_snapshot_accepts_already_nested_installed_layout(
    tmp_path: Path, monkeypatch
):
    module = _load_module()
    contract, contents = _small_contract()
    monkeypatch.setattr(module, "MODEL_FILES", contract)
    source = tmp_path / "model_0.6B"
    target = tmp_path / "restored"

    for target_name, expected in contents.items():
        path = source / target_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(expected)

    module.copy_snapshot(source, target)

    assert module.verify_snapshot(target, verbose=False)


def test_copy_snapshot_rejects_corrupt_source_before_mutating_target(
    tmp_path: Path, monkeypatch
):
    module = _load_module()
    contract, contents = _small_contract()
    monkeypatch.setattr(module, "MODEL_FILES", contract)
    source = tmp_path / "source"
    target = tmp_path / "target"

    for target_name, (source_name, _, _) in contract.items():
        path = source / source_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents[target_name])
    (source / "model_0.6B/conv_frontend.onnx").write_bytes(b"tampered")

    with pytest.raises(RuntimeError, match="failed size/SHA-256"):
        module.copy_snapshot(source, target)

    assert not target.exists()


def test_download_resumes_part_and_atomically_installs(
    tmp_path: Path, monkeypatch
):
    module = _load_module()
    expected = b"abcdef"
    target = tmp_path / "decoder.onnx.data"
    partial = tmp_path / ".decoder.onnx.data.part"
    partial.write_bytes(expected[:3])
    requests = []

    class FakeResponse:
        status = 206
        headers = {"Content-Range": "bytes 3-5/6"}

        def __init__(self):
            self._chunks = [expected[3:], b""]

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def geturl(self):
            return "https://cdn.example/model"

        def getcode(self):
            return self.status

        def read(self, _size):
            return self._chunks.pop(0)

    def fake_urlopen(request, timeout):
        assert timeout == 120
        requests.append(request)
        return FakeResponse()

    monkeypatch.setattr(module, "urlopen", fake_urlopen)
    monkeypatch.setattr(module, "model_url", lambda _name: "https://source/model")
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)

    module.download_file(
        "model_0.6B/decoder.onnx.data",
        target,
        len(expected),
        _digest(expected),
        force=False,
    )

    assert target.read_bytes() == expected
    assert not partial.exists()
    assert requests[0].get_header("Range") == "bytes=3-"
