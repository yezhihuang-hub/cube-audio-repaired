from pathlib import Path
import tomllib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = PROJECT_ROOT / "Dockerfile"
DOCKERIGNORE = PROJECT_ROOT / ".dockerignore"
ENV_EXAMPLE = PROJECT_ROOT / ".env.example"
PYPROJECT = PROJECT_ROOT / "pyproject.toml"
SETUP_SCRIPT = PROJECT_ROOT / "setup-wheelhouse.sh"
CI_WORKFLOW = PROJECT_ROOT / ".github" / "workflows" / "offline-linux-build.yml"
WHEELHOUSE_VARIANT = "linux-x86_64-cp311"
WHEELHOUSE_RELEASE_URL = (
    "https://github.com/yezhihuang-hub/cube-audio-repaired/releases/download/"
    "wheelhouse-linux-cp311-v1/"
    "cube-audio-wheelhouse-linux-x86_64-cp311-v1.zip"
)
WHEELHOUSE_ARCHIVE_BYTES = "39876072"
WHEELHOUSE_ARCHIVE_SHA256 = (
    "eb21ffc682652a16bc0148154d39ba989cb81dc4aff8f3b6c883dc6de8d6dee2"
)
BASE_IMAGE_DIGEST = (
    "sha256:28255a3ace7eb4c48bc1b57b90af29e1bc82b4fd6c60614a8e3dce61b87ff941"
)


def _docker_instructions(text: str) -> list[str]:
    return [
        line.strip()
        for line in text.replace("\\\n", " ").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def test_docker_context_includes_only_the_linux_wheelhouse_variant():
    dockerignore = DOCKERIGNORE.read_text(encoding="utf-8")

    assert f"!wheelhouse/{WHEELHOUSE_VARIANT}/" in dockerignore
    assert f"!wheelhouse/{WHEELHOUSE_VARIANT}/**" in dockerignore
    assert "!wheelhouse/**" not in dockerignore


def test_docker_base_and_sherpa_qwen_cpu_runtime_are_pinned_for_server_build():
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    instructions = _docker_instructions(dockerfile)

    assert dockerfile.startswith("# syntax=docker/dockerfile:1\n")
    assert (
        f"ARG PYTHON_IMAGE=python:3.11.15-slim-bookworm@{BASE_IMAGE_DIGEST}"
        in dockerfile
    )
    assert "FROM ${PYTHON_IMAGE}" in dockerfile
    assert "QWEN3_ASR_BACKEND=sherpa-onnx" in dockerfile
    assert (
        "SHERPA_QWEN3_ASR_MODEL_PATH=/opt/cube-audio/models/"
        "sherpa-onnx-qwen3-asr-0.6B-fp32/model_0.6B"
    ) in dockerfile
    assert "SHERPA_QWEN3_ENCODER_FILE=encoder.onnx" in dockerfile
    assert "SHERPA_QWEN3_DECODER_FILE=decoder.onnx" in dockerfile
    assert "PYTORCH_INDEX_URL" not in dockerfile
    assert "torch==" not in dockerfile
    assert "Qwen3-ASR-0.6B-hf" not in dockerfile
    assert "COPY wheelhouse/" not in dockerfile

    pip_install_instructions = [
        instruction
        for instruction in instructions
        if "python -m pip install" in instruction
    ]
    assert len(pip_install_instructions) == 1
    install_layer = pip_install_instructions[0]
    assert install_layer.startswith("RUN python -m pip install ")
    assert install_layer.count("python -m pip install") == 1
    assert '--index-url "${PYPI_INDEX_URL}" .' in install_layer
    assert "python -m pip check" in install_layer


def test_production_dependencies_exclude_transformers_runtime() -> None:
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    dependencies = pyproject["project"]["dependencies"]
    rollback = pyproject["project"]["optional-dependencies"][
        "transformers-rollback"
    ]

    assert not any(
        dependency.lower().startswith(
            ("torch", "transformers", "huggingface-hub")
        )
        for dependency in dependencies
    )
    assert rollback == [
        "huggingface-hub==1.25.1",
        "torch==2.7.1",
        "transformers==5.13.1",
    ]


def test_docker_installs_only_the_production_project_dependencies():
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    install_layer = next(
        instruction
        for instruction in _docker_instructions(dockerfile)
        if "python -m pip install" in instruction
    )
    install_commands = [
        command.strip()
        for command in install_layer.split("&&")
        if "python -m pip install" in command
    ]

    assert len(install_commands) == 1
    project_install = install_commands[0]
    assert '--index-url "${PYPI_INDEX_URL}"' in project_install
    assert project_install.endswith(".")
    assert "transformers-rollback" not in project_install
    assert "python -m pip check" in install_layer


def test_ci_uses_the_qwen_dependency_route_instead_of_the_legacy_wheelhouse():
    workflow = CI_WORKFLOW.read_text(encoding="utf-8")

    assert workflow.startswith("name: Qwen3 Linux dependency and Docker build\n")
    assert "qwen3-python-and-docker:" in workflow
    assert "offline-python-and-docker:" not in workflow
    assert "torch==" not in workflow
    assert "download.pytorch.org" not in workflow
    assert "pinned Sherpa Qwen3 CPU dependency set" in workflow
    assert '".[test]"' in workflow
    assert "./setup-wheelhouse.sh" not in workflow
    assert "--build-arg PYPI_INDEX_URL=https://pypi.org/simple" in workflow


def test_env_example_defaults_to_sherpa_fp32_without_hf_runtime() -> None:
    lines = {
        line.strip()
        for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }

    assert "QWEN3_ASR_BACKEND=sherpa-onnx" in lines
    assert (
        "SHERPA_QWEN3_ASR_MODEL_PATH=./assets/models/extracted/"
        "sherpa-onnx-qwen3-asr-0.6B-fp32/model_0.6B"
    ) in lines
    assert "SHERPA_QWEN3_ENCODER_FILE=encoder.onnx" in lines
    assert "SHERPA_QWEN3_DECODER_FILE=decoder.onnx" in lines
    assert not any(line.startswith("QWEN3_ASR_MODEL_PATH=") for line in lines)
    assert not any(line.startswith("HF_HUB_") for line in lines)
    assert not any(line.startswith("TRANSFORMERS_") for line in lines)


def test_setup_script_pins_archive_and_rejects_unsafe_extraction():
    script = SETUP_SCRIPT.read_text(encoding="utf-8")

    assert 'WHEELHOUSE_VARIANT="linux-x86_64-cp311"' in script
    assert 'ASSET_NAME="cube-audio-wheelhouse-${WHEELHOUSE_VARIANT}-v1.zip"' in script
    assert f'RELEASE_URL="{WHEELHOUSE_RELEASE_URL}"' in script
    assert f'EXPECTED_ARCHIVE_BYTES="{WHEELHOUSE_ARCHIVE_BYTES}"' in script
    assert f'EXPECTED_ARCHIVE_SHA256="{WHEELHOUSE_ARCHIVE_SHA256}"' in script
    assert "__REPLACE_WITH_" not in script
    assert "WHEELHOUSE_RELEASE_URL" not in script
    assert "WHEELHOUSE_ARCHIVE_BYTES" not in script
    assert "WHEELHOUSE_ARCHIVE_SHA256" not in script
    assert "WHEELHOUSE_ARCHIVE" in script
    assert 'EXPECTED_MANIFEST_BYTES="4015"' in script
    assert (
        'EXPECTED_MANIFEST_SHA256="480baa64c38f0c5df3e2aedd6d97a083dc5575429b80ae7a42a84a3443c700e7"'
        in script
    )
    assert 'EXPECTED_MANIFEST_ENTRIES="38"' in script
    assert "^[1-9][0-9]*$" in script
    assert "^[0-9a-fA-F]{64}$" in script
    assert "--proto '=https' --proto-redir '=https'" in script
    assert "stat -c '%s'" in script
    assert "sha256sum --strict -c -" in script
    assert 'scripts/extract_model_archive.py" "$ARCHIVE" "$EXPANDED"' in script
    for required_file in (
        "README.md",
        "requirements-build.lock.txt",
        "requirements-runtime.lock.txt",
        "requirements-test.lock.txt",
        "SHA256SUMS",
    ):
        assert required_file in script
    assert "SHA256SUMS file set mismatch" in script
    assert "SHA256SUMS entry count mismatch" in script
    assert "wheelhouse files must be flat" in script
    assert 'if verify_wheelhouse "$TARGET"; then' in script
    manifest_anchor = script.index(
        "printf '%s  %s\\n' \"$EXPECTED_MANIFEST_SHA256\" \"$manifest\""
    )
    manifest_contents_check = script.index(
        'python3 - "$candidate" "$EXPECTED_MANIFEST_ENTRIES"'
    )
    assert manifest_anchor < manifest_contents_check
    assert "is incomplete or damaged; move it aside" in script
    assert 'STAGED=""' in script
    assert 'rm -rf -- "$STAGED"' in script
    assert "tar -x" not in script
