[CmdletBinding()]
param(
    [int]$Port = 18088,
    [int]$StartupTimeoutSeconds = 360,
    [switch]$SkipUnitTests
)

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
$envFile = Join-Path $projectRoot '.env'

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Missing .venv. Run .\setup-windows.ps1 first.'
}
if (-not (Test-Path -LiteralPath $envFile -PathType Leaf)) {
    Copy-Item -LiteralPath (Join-Path $projectRoot '.env.example') -Destination $envFile
}

function Stop-SmokeProcessTree {
    param([int]$RootProcessId)
    $processes = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue)
    $known = [System.Collections.Generic.HashSet[int]]::new()
    [void]$known.Add($RootProcessId)
    $changed = $true
    while ($changed) {
        $changed = $false
        foreach ($process in $processes) {
            if ($known.Contains([int]$process.ParentProcessId) -and -not $known.Contains([int]$process.ProcessId)) {
                [void]$known.Add([int]$process.ProcessId)
                $changed = $true
            }
        }
    }
    $ids = @($known) | Sort-Object -Descending
    foreach ($id in $ids) {
        Stop-Process -Id $id -Force -ErrorAction SilentlyContinue
    }
}

function Wait-Ready {
    param([string]$Url, [int]$TimeoutSeconds)
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $response = Invoke-RestMethod -Uri $Url -Method Get -TimeoutSec 10
            if ($response.status -eq 'ready') { return $response }
        } catch {
            Start-Sleep -Milliseconds 750
            continue
        }
        Start-Sleep -Milliseconds 750
    }
    throw "Service did not become ready within $TimeoutSeconds seconds: $Url"
}

Push-Location $projectRoot
$server = $null
$savedEnvironment = @{}
$names = @('VOICEPRINT_STORE_PATH','LOG_DIR','CUBE_LAN_ACCESS_CODE','ASR_TEST_BASE_URL','REALTIME_TEST_URL')
foreach ($name in $names) { $savedEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
try {
    & $python .\scripts\verify_models.py
    if ($LASTEXITCODE -ne 0) { throw 'Model verification failed.' }

    if (-not $SkipUnitTests) {
        Remove-Item Env:ASR_TEST_BASE_URL -ErrorAction SilentlyContinue
        Remove-Item Env:REALTIME_TEST_URL -ErrorAction SilentlyContinue
        $env:PYTHONDONTWRITEBYTECODE = '1'
        & $python -m pytest -q -ra -p no:cacheprovider
        if ($LASTEXITCODE -ne 0) { throw 'Unit/contract tests failed.' }
    }

    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $output = Join-Path $projectRoot "artifacts\smoke-$stamp"
    New-Item -ItemType Directory -Path (Join-Path $output 'logs') -Force | Out-Null
    $env:VOICEPRINT_STORE_PATH = Join-Path $output 'voiceprints.json'
    $env:LOG_DIR = Join-Path $output 'logs'
    $env:CUBE_LAN_ACCESS_CODE = ''

    $stdout = Join-Path $output 'uvicorn.stdout.log'
    $stderr = Join-Path $output 'uvicorn.stderr.log'
    $arguments = @(
        '-m','uvicorn','main:app',
        '--app-dir','src',
        '--env-file','.env',
        '--host','127.0.0.1',
        '--port',"$Port"
    )
    $server = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    $baseUrl = "http://127.0.0.1:$Port"
    $ready = Wait-Ready -Url "$baseUrl/avs/ready" -TimeoutSeconds $StartupTimeoutSeconds
    if ($ready.model_verification.status -ne 'verified') {
        throw "Unexpected model verification state: $($ready.model_verification.status)"
    }

    $acceptanceDir = Join-Path $output 'product-acceptance'
    & $python .\scripts\run_product_acceptance.py --base-url $baseUrl --audio .\src\audio\_assets\asr_example.wav --speaker-id 'smoke-speaker' --output-dir $acceptanceDir
    if ($LASTEXITCODE -ne 0) { throw 'Product acceptance failed.' }

    $artifact = Get-Content -LiteralPath (Join-Path $acceptanceDir 'product_acceptance.json') -Raw -Encoding utf8 | ConvertFrom-Json
    if (-not $artifact.passed) { throw 'Product acceptance JSON reports passed=false.' }
    Write-Host ''
    Write-Host 'SMOKE PASSED'
    Write-Host "Output: $output"
    Write-Host "ASR SHA: $($ready.asr_model_sha256)"
    Write-Host "Speaker SHA: $($ready.speaker_embedding_model_sha256)"
} finally {
    if ($null -ne $server) { Stop-SmokeProcessTree -RootProcessId $server.Id }
    foreach ($name in $names) {
        $value = $savedEnvironment[$name]
        if ($null -eq $value) {
            [Environment]::SetEnvironmentVariable($name, $null, 'Process')
        } else {
            [Environment]::SetEnvironmentVariable($name, [string]$value, 'Process')
        }
    }
    Remove-Item Env:PYTHONDONTWRITEBYTECODE -ErrorAction SilentlyContinue
    Pop-Location
}

