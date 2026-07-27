from __future__ import annotations

import importlib.util
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "assets" / "models" / "extracted"
SHERPA_MODEL_RELATIVE = (
    "sherpa-onnx-qwen3-asr-0.6B-fp32/model_0.6B"
)


def _load_script(name: str):
    path = PROJECT_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_downloader_manifest_and_verifier_share_exact_sherpa_contract() -> None:
    downloader = _load_script("download_qwen3_asr_model.py")
    verifier = _load_script("verify_models.py")
    manifest = json.loads(
        (MODEL_ROOT / "MODEL_MANIFEST.json").read_text(encoding="utf-8")
    )
    entries = {item["path"]: item for item in manifest["files"]}

    assert downloader.MODEL_REVISION == verifier.QWEN_METADATA["revision"]
    assert downloader.MODEL_ID == verifier.QWEN_METADATA["repo_id"]
    assert set(entries) == set(verifier.MODEL_CONTRACT)
    assert len(entries) == 11

    for target_name, (
        source_name,
        expected_bytes,
        expected_sha256,
    ) in downloader.MODEL_FILES.items():
        relative = f"{SHERPA_MODEL_RELATIVE}/{target_name}"
        entry = entries[relative]
        assert entry == {
            "path": relative,
            "source_path": source_name,
            "bytes": expected_bytes,
            "sha256": expected_sha256,
            "required": True,
        }
        assert verifier.MODEL_CONTRACT[relative] == (
            expected_bytes,
            expected_sha256,
            source_name,
        )


def test_setup_scripts_install_sherpa_and_offer_offline_sources() -> None:
    powershell = (PROJECT_ROOT / "setup-models.ps1").read_text(
        encoding="utf-8"
    )
    shell = (PROJECT_ROOT / "setup-models.sh").read_text(encoding="utf-8")

    assert "sherpa-onnx-qwen3-asr-0.6B-fp32\\model_0.6B" in powershell
    assert "SherpaSourceDir" in powershell
    assert "SourceModelRoot" in powershell
    assert "--local-files-only" in powershell
    assert "--force" in powershell
    assert "Qwen3-ASR-0.6B-hf" not in powershell

    assert (
        "$TARGET/sherpa-onnx-qwen3-asr-0.6B-fp32/model_0.6B" in shell
    )
    assert "SHERPA_QWEN3_ASR_SOURCE_DIR" in shell
    assert "MODEL_SOURCE_ROOT" in shell
    assert "SHERPA_QWEN3_ASR_LOCAL_FILES_ONLY" in shell
    assert "--local-files-only" in shell
    assert "--force" in shell
    assert "Qwen3-ASR-0.6B-hf" not in shell
    assert 'scripts/verify_models.py" --model-root "$TARGET"' in shell


def test_restore_and_windows_setup_reuse_canonical_local_source_flow() -> None:
    restore = (PROJECT_ROOT / "restore-models.ps1").read_text(encoding="utf-8")
    windows = (PROJECT_ROOT / "setup-windows.ps1").read_text(encoding="utf-8")

    assert "setup-models.ps1" in restore
    assert "SourceModelRoot" in restore
    assert "LocalFilesOnly" in restore
    assert "sherpa-onnx-paraformer" not in restore
    assert "manifestSha256" not in restore
    assert "1729" not in restore

    assert "SherpaSourceDir" in windows
    assert "SourceModelRoot" in windows
    assert "LocalFilesOnly" in windows
    assert "$modelArguments['SherpaSourceDir']" in windows
    assert "$modelArguments['SourceModelRoot']" in windows


def test_all_handoff_compose_files_force_the_sherpa_fp32_backend() -> None:
    compose_files = (
        "docker-compose.lan-open.yml",
        "docker-compose.vpn.example.yml",
        "docker-compose.server.example.yml",
    )
    for name in compose_files:
        text = (PROJECT_ROOT / "docs" / "handoff" / name).read_text(
            encoding="utf-8"
        )
        assert "image: cube-audio-sherpa-qwen3:0.6b-fp32" in text
        assert "image: cube-audio-repaired:0.4.0" not in text
        assert "QWEN3_ASR_BACKEND: sherpa-onnx" in text
        assert (
            "SHERPA_QWEN3_ASR_MODEL_PATH: /opt/cube-audio/models/"
            f"{SHERPA_MODEL_RELATIVE}"
        ) in text
        assert "SHERPA_QWEN3_ENCODER_FILE: encoder.onnx" in text
        assert "SHERPA_QWEN3_DECODER_FILE: decoder.onnx" in text
        assert "Qwen3-ASR-0.6B-hf" not in text
        assert "HF_HUB_OFFLINE" not in text
        assert "TRANSFORMERS_OFFLINE" not in text
