import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = PROJECT_ROOT / "Dockerfile"
DOCKERIGNORE = PROJECT_ROOT / ".dockerignore"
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


def test_docker_base_and_qwen_cpu_runtime_are_pinned_for_server_build():
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    instructions = _docker_instructions(dockerfile)

    assert dockerfile.startswith("# syntax=docker/dockerfile:1\n")
    assert (
        f"ARG PYTHON_IMAGE=python:3.11.15-slim-bookworm@{BASE_IMAGE_DIGEST}"
        in dockerfile
    )
    assert "FROM ${PYTHON_IMAGE}" in dockerfile
    assert "ARG PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cpu" in dockerfile
    assert "QWEN3_ASR_MODEL_PATH=/opt/cube-audio/models/Qwen3-ASR-0.6B-hf" in dockerfile
    assert "QWEN3_ASR_DEVICE=cpu" in dockerfile
    assert "QWEN3_ASR_DTYPE=float32" in dockerfile
    assert "HF_HUB_OFFLINE=1" in dockerfile
    assert "TRANSFORMERS_OFFLINE=1" in dockerfile
    assert "COPY wheelhouse/" not in dockerfile

    pip_install_instructions = [
        instruction
        for instruction in instructions
        if "python -m pip install" in instruction
    ]
    assert len(pip_install_instructions) == 1
    install_layer = pip_install_instructions[0]
    assert install_layer.startswith("RUN python -m pip install ")
    assert install_layer.count("python -m pip install") == 2
    assert '"torch==2.7.1+cpu"' in install_layer
    assert '--index-url "${PYTORCH_INDEX_URL}"' in install_layer
    assert '--extra-index-url "${PYPI_INDEX_URL}"' in install_layer
    assert '--index-url "${PYPI_INDEX_URL}" .' in install_layer
    assert "python -m pip check" in install_layer


def test_torch_and_local_project_have_separate_install_contracts():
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

    assert len(install_commands) == 2
    torch_install, project_install = install_commands
    assert '--index-url "${PYTORCH_INDEX_URL}"' in torch_install
    assert '--extra-index-url "${PYPI_INDEX_URL}"' in torch_install
    assert re.search(r'"torch==2\.7\.1\+cpu"$', torch_install)
    assert '--index-url "${PYPI_INDEX_URL}"' in project_install
    assert re.search(r'\s\.$', project_install)
    assert "python -m pip check" in install_layer


def test_ci_uses_the_qwen_dependency_route_instead_of_the_legacy_wheelhouse():
    workflow = CI_WORKFLOW.read_text(encoding="utf-8")

    assert workflow.startswith("name: Qwen3 Linux dependency and Docker build\n")
    assert "qwen3-python-and-docker:" in workflow
    assert "offline-python-and-docker:" not in workflow
    assert '"torch==2.7.1+cpu"' in workflow
    assert "https://download.pytorch.org/whl/cpu" in workflow
    assert '".[test]"' in workflow
    assert "./setup-wheelhouse.sh" not in workflow
    assert "--build-arg PYPI_INDEX_URL=https://pypi.org/simple" in workflow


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
