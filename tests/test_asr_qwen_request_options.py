from __future__ import annotations

import pytest

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

from audio.service.asr_service import _validate_request_options


def test_aios_hotwords_are_accepted_instead_of_returning_paraformer_422() -> None:
    assert _validate_request_options("zh-CN", "AIOS,摩尔线程") == "zh-cn"


@pytest.mark.parametrize(
    ("requested", "normalized"),
    [
        ("auto", "auto"),
        ("en-US", "en-us"),
        ("ja", "ja"),
        ("de", "de"),
        ("yue", "yue"),
    ],
)
def test_qwen_language_options_are_normalized(
    requested: str, normalized: str
) -> None:
    assert _validate_request_options(requested, None) == normalized
