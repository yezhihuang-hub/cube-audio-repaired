from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
POWERSHELL_LAUNCHER = PROJECT_ROOT / "start-lan.ps1"
CMD_LAUNCHER = PROJECT_ROOT / "start-lan.cmd"


def _script_text() -> str:
    return POWERSHELL_LAUNCHER.read_text(encoding="utf-8")


def test_lan_launchers_exist_and_cmd_forwards_arguments() -> None:
    assert POWERSHELL_LAUNCHER.is_file()
    assert CMD_LAUNCHER.is_file()

    cmd = CMD_LAUNCHER.read_text(encoding="utf-8").lower()
    assert '"%~dp0start-lan.ps1" %*' in cmd
    assert "-executionpolicy bypass" in cmd
    assert "pause" in cmd
    assert "exit /b" in cmd


@pytest.mark.skipif(
    shutil.which("powershell.exe") is None,
    reason="Windows PowerShell parser is unavailable on this platform",
)
def test_powershell_launcher_parses_without_errors() -> None:
    parse_command = (
        "$tokens=$null; $errors=$null; "
        "[void][System.Management.Automation.Language.Parser]::ParseFile("
        "(Resolve-Path -LiteralPath $env:CUBE_LAUNCHER_UNDER_TEST), "
        "[ref]$tokens, [ref]$errors); "
        "if ($errors.Count -gt 0) { $errors | ForEach-Object { Write-Error $_ }; exit 1 }"
    )
    environment = os.environ.copy()
    environment["CUBE_LAUNCHER_UNDER_TEST"] = str(POWERSHELL_LAUNCHER)
    completed = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-Command",
            parse_command,
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_launcher_has_secure_access_code_and_authenticated_ready_probe() -> None:
    script = _script_text()

    assert "RandomNumberGenerator" in script
    assert "New-Object byte[] 18" in script
    assert "$env:CUBE_LAN_ACCESS_CODE = $AccessCode" in script
    assert "'X-Cube-Access-Code' = $AccessCode" in script
    assert "/avs/ready" in script
    assert "Invoke-RestMethod" in script
    assert "^[A-Za-z0-9_-]{16,128}$" in script


def test_launcher_binds_all_interfaces_and_preserves_project_startup_contract() -> None:
    script = _script_text()

    assert re.search(r"'--host',\s*\r?\n\s*'0\.0\.0\.0'", script)
    assert "[int]$Port = 8088" in script
    assert ".venv\\Scripts\\python.exe" in script
    assert "--app-dir" in script and "'src'" in script
    assert "--env-file" in script and "'.env'" in script
    assert "Copy-Item -LiteralPath $environmentExamplePath" in script
    assert "Start-Process" in script and "-NoNewWindow" in script
    assert "Wait-Process" in script


def test_existing_loopback_or_unknown_listener_is_never_silently_reused() -> None:
    script = _script_text()

    assert "Get-NetTCPConnection" in script
    assert "LocalAddress" in script
    assert "old loopback-only service" in script
    assert "It is not shared" in script
    assert ".\\start-lan.ps1 -Port 8089" in script
    assert "will not silently reuse" in script


def test_launcher_reports_ranked_network_candidates_and_public_profile_warning() -> None:
    script = _script_text()

    for required in (
        "Get-NetIPAddress",
        "Get-NetAdapter",
        "Get-NetRoute",
        "Get-NetConnectionProfile",
        "HasDefaultRoute",
        "IsPhysical",
        "InterfaceAlias",
        "NetworkCategory",
        "RECOMMENDED",
    ):
        assert required in script

    assert "NetworkCategory -eq 'Public'" in script
    assert "Private-profile firewall rule does not apply on Public networks" in script
    assert "never changes network categories" in script
    assert "Set-NetConnectionProfile" not in script


def test_firewall_is_opt_in_exact_scope_removable_and_never_public() -> None:
    script = _script_text()

    assert "[switch]$OpenFirewall" in script
    assert "[switch]$RemoveFirewall" in script
    assert "Test-IsAdministrator" in script
    assert "New-NetFirewallRule" in script
    assert "Get-NetFirewallPortFilter" in script
    assert "Get-NetFirewallAddressFilter" in script
    assert "Get-NetFirewallApplicationFilter" in script
    assert "-Direction Inbound" in script
    assert "-Profile Private" in script
    assert "-RemoteAddress LocalSubnet" in script
    assert "-Program $ProgramPath" in script
    assert "-Protocol TCP" in script
    assert "-LocalPort $LocalPort" in script
    assert not re.search(r"-Profile\s+(?:Any|Public)", script, re.IGNORECASE)
    assert "Remove-NetFirewallRule" in script
    assert "persistent rule can be removed" in script


def test_tls_options_are_paired_and_forwarded_to_uvicorn() -> None:
    script = _script_text()

    assert "[string]$SslCertFile" in script
    assert "[string]$SslKeyFile" in script
    assert "[string]$ShareHost" in script
    assert "$hasCertificate -xor $hasPrivateKey" in script
    assert "--ssl-certfile" in script
    assert "--ssl-keyfile" in script
    assert "$scheme = if ($hasCertificate) { 'https' } else { 'http' }" in script
    assert "Remote microphone note" in script
    assert "trusted certificate" in script
    assert "certificate-matching URL" in script


def test_exception_cleanup_stops_exact_server_process_tree() -> None:
    script = _script_text()

    assert "function Stop-ProcessTree" in script
    assert "ParentProcessId -in $parents" in script
    assert "Stop-ProcessTree -RootProcessId $serverProcess.Id" in script
    assert "Stop-Process -Id $descendants[$index] -Force" in script


def test_no_browser_switch_guards_browser_launch() -> None:
    script = _script_text()

    assert "[switch]$NoBrowser" in script
    assert re.search(r"if \(-not \$NoBrowser\) \{\s*Start-Process \$localUrl", script)
