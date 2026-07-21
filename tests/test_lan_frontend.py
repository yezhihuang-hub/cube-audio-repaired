from __future__ import annotations

from pathlib import Path


WEB_ROOT = Path(__file__).resolve().parents[1] / "src" / "audio" / "web"


def _read(name: str) -> str:
    return (WEB_ROOT / name).read_text(encoding="utf-8")


def test_lan_ui_preserves_five_product_entries_and_uses_honest_copy() -> None:
    html = _read("index.html")

    for label in ("声纹登记", "单声纹", "单识别", "联合识别", "实时麦克风"):
        assert label in html
    assert 'id="lan-share-toggle"' in html
    assert 'id="lan-access-panel"' in html
    assert 'id="lan-access-code"' in html
    assert 'id="lan-security-notice"' in html
    assert "文件上传仍可使用" in html
    assert "本地模型处理" in html
    assert "音频发送到当前服务主机，不依赖云端" in html
    assert "音频留在本机" not in html


def test_access_code_is_session_only_and_added_to_all_avs_fetches() -> None:
    script = _read("app.js")

    assert 'const ACCESS_CODE_KEY = "cubeLanAccessCode"' in script
    assert "sessionStorage.getItem(ACCESS_CODE_KEY)" in script
    assert "sessionStorage.setItem(ACCESS_CODE_KEY, code)" in script
    assert "sessionStorage.removeItem(ACCESS_CODE_KEY)" in script
    assert "localStorage" not in script
    assert 'path.startsWith("/avs/")' in script
    assert 'headers.set("X-Cube-Access-Code", code)' in script
    assert "fetch(path, requestOptions)" in script
    assert script.count("fetch(") == 1, "all product fetches must use the authenticated api wrapper"


def test_unauthorized_response_reopens_and_focuses_access_code_panel() -> None:
    script = _read("app.js")

    assert "response.status === 401" in script
    assert "handleUnauthorized()" in script
    assert "showLanAccess({ focus: true" in script
    assert "input.focus()" in script
    assert "访问码无效或已失效" in script


def test_secure_remote_ui_only_prompts_for_code_after_real_unauthorized() -> None:
    script = _read("app.js")

    assert 'if (accessCode()) toggle.classList.remove("hidden")' in script
    assert "if (state.lan.insecure)" in script
    assert "正在通过非安全地址" in script
    assert "正在通过局域网地址" not in script
    assert script.index("if (state.lan.insecure)") < script.index(
        "showLanAccess({ message: `正在通过非安全地址"
    )


def test_websocket_auth_stays_in_first_start_message_not_url() -> None:
    script = _read("app.js")

    assert 'new WebSocket(wsUrl("/avs/audio/v1/realtime"))' in script
    assert 'type: "start"' in script
    assert "const code = accessCode()" in script
    assert "if (code) start.access_code = code" in script
    assert "event.code === 1008" in script
    assert "if (event.code === 1008) handleUnauthorized()" in script
    assert "?access_code" not in script
    assert "URLSearchParams" not in script
    assert "location.search" not in script


def test_remote_insecure_context_blocks_microphones_but_not_file_uploads() -> None:
    html = _read("index.html")
    script = _read("app.js")

    assert 'host === "localhost"' in script
    assert 'host === "::1"' in script
    assert "^127" in script
    assert "!window.isSecureContext" in script
    assert "liveButton.disabled = true" in script
    assert "recordButton.disabled = true" in script
    assert "浏览器麦克风需要 HTTPS" in script
    assert "实时麦克风必须通过 HTTPS" in script
    for file_input in ("enroll-file", "voiceprint-file", "asr-file", "combined-file"):
        assert f'id="{file_input}"' in html


def test_lan_controls_have_responsive_product_styles() -> None:
    stylesheet = _read("app.css")

    for selector in (
        ".lan-share-status",
        ".lan-access-panel",
        ".lan-access-form",
        ".lan-security-notice",
        ".mic-action > button:disabled",
    ):
        assert selector in stylesheet
    assert "@media (max-width: 760px)" in stylesheet
