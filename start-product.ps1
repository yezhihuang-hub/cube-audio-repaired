[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8088,

    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $projectRoot

$productUrl = "http://127.0.0.1:$Port/"
$healthUrl = "http://127.0.0.1:$Port/avs/health"

try {
    $null = Invoke-RestMethod -Uri $healthUrl -Method Get -TimeoutSec 2
    Write-Host "Audio workspace is already running: $productUrl" -ForegroundColor Green
    if (-not $NoBrowser) {
        Start-Process $productUrl
    }
    return
}
catch {
    # No healthy service on this port; continue with a fresh local process.
}

$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
    throw "Project Python was not found: $pythonPath. Complete the README setup first."
}

$environmentPath = Join-Path $projectRoot '.env'
$environmentExamplePath = Join-Path $projectRoot '.env.example'
if (-not (Test-Path -LiteralPath $environmentPath -PathType Leaf)) {
    if (-not (Test-Path -LiteralPath $environmentExamplePath -PathType Leaf)) {
        throw 'Both .env and .env.example are missing; model configuration is unavailable.'
    }
    Copy-Item -LiteralPath $environmentExamplePath -Destination $environmentPath
    Write-Host 'Created .env from .env.example.' -ForegroundColor Yellow
}

if (-not $NoBrowser) {
    $openBrowser = "Start-Sleep -Seconds 3; Start-Process '$productUrl'"
    Start-Process powershell.exe `
        -WindowStyle Hidden `
        -ArgumentList '-NoProfile', '-Command', $openBrowser
}

Write-Host "Starting the local audio workspace: $productUrl" -ForegroundColor Cyan
Write-Host 'Keep this window open. Press Ctrl+C to stop the service.' -ForegroundColor DarkGray

& $pythonPath -m uvicorn main:app `
    --app-dir src `
    --env-file .env `
    --host 127.0.0.1 `
    --port $Port

exit $LASTEXITCODE
