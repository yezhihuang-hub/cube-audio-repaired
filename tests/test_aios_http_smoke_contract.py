import importlib.util
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SMOKE_SCRIPT = PROJECT_ROOT / "scripts" / "run_aios_http_smoke.py"


def _load_smoke_module():
    spec = importlib.util.spec_from_file_location(
        "run_aios_http_smoke_contract_test", SMOKE_SCRIPT
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_aios_http_smoke_defaults_to_the_production_aios_port() -> None:
    text = SMOKE_SCRIPT.read_text(encoding="utf-8")

    assert (
        'DEFAULT_URL = "http://192.168.3.146:8088/'
        'avs/audio/v1/recognition"'
    ) in text
    assert "192.168.3.146:18088" not in text


def test_aios_http_smoke_requires_exactly_one_logical_result() -> None:
    module = _load_smoke_module()
    item = {
        "key": "temp_1785168000_meeting",
        "text": "测试",
        "start": 0,
        "end": 1000,
        "sentence_info": [
            {"text": "测试", "start": 0, "end": 1000, "spk": 0}
        ],
    }

    for data in ([], [item, dict(item)]):
        with pytest.raises(module.ContractError, match="exactly one"):
            module.validate_legacy_aios_response(
                {"code": 200, "message": "", "data": data}
            )

    assert module.validate_legacy_aios_response(
        {"code": 200, "message": "", "data": [item]}
    )["data_items"] == 1
