from __future__ import annotations

from pathlib import Path
import warnings
from zipfile import ZipFile, ZipInfo

import pytest

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

from extract_model_archive import extract_archive, normalized_member_parts


def test_normalizes_windows_and_posix_member_separators() -> None:
    expected = ("assets", "models", "extracted", "model.onnx")
    assert normalized_member_parts(
        r"assets\models\extracted\model.onnx"
    ) == expected
    assert normalized_member_parts(
        "assets/models/extracted/model.onnx"
    ) == expected


@pytest.mark.parametrize(
    "name",
    ["../escape", "assets/../../escape", "/absolute", "C:/absolute", "\x00bad"],
)
def test_rejects_unsafe_member_names(name: str) -> None:
    with pytest.raises(ValueError):
        normalized_member_parts(name)


def test_extracts_a_windows_style_release_member(tmp_path: Path) -> None:
    archive = tmp_path / "models.zip"
    info = ZipInfo(r"assets\models\extracted\model.onnx")
    with ZipFile(archive, "w") as handle:
        handle.writestr(info, b"model payload")

    destination = tmp_path / "expanded"
    extracted = extract_archive(archive, destination)

    expected = destination / "assets" / "models" / "extracted" / "model.onnx"
    assert extracted == [expected]
    assert expected.read_bytes() == b"model payload"


def test_rejects_duplicate_paths_after_separator_normalization(tmp_path: Path) -> None:
    archive = tmp_path / "duplicate.zip"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with ZipFile(archive, "w") as handle:
            handle.writestr(ZipInfo(r"assets\models\model.onnx"), b"first")
            handle.writestr(ZipInfo("assets/models/model.onnx"), b"second")

    with pytest.raises(ValueError, match="duplicate normalized member"):
        extract_archive(archive, tmp_path / "expanded")
