from __future__ import annotations

import pytest
from fastapi import HTTPException

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

from audio.service.asr_service import _validate_request_options


def test_aios_hotwords_are_accepted_instead_of_returning_paraformer_422() -> None:
    assert _validate_request_options("zh-CN", "AIOS,摩尔线程") == "zh-cn"


@pytest.mark.parametrize(
    ("hotwords", "message"),
    [
        (",".join(f"term-{index}" for index in range(257)), "maximum is 256"),
        ("词" * 4097, "maximum is 4096"),
        (["AIOS"], "must be a string or None"),
    ],
)
def test_invalid_hotwords_are_rejected_as_client_errors(
    hotwords, message: str
) -> None:
    with pytest.raises(HTTPException) as raised:
        _validate_request_options("zh-CN", hotwords)

    assert raised.value.status_code == 422
    assert message in str(raised.value.detail)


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
