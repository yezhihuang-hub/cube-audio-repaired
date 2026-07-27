[CmdletBinding()]
param(
    [string]$ModelArchive = '',
    [Alias('QwenSourceDir')]
    [string]$SherpaSourceDir = '',
    [string]$SourceModelRoot = '',
    [switch]$LocalFilesOnly,
    [switch]$ForceModels
)

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
Push-Location $projectRoot
try {
    $venvPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
        $launcher = $null
        $launcherArgs = @()
        if (Get-Command py.exe -ErrorAction SilentlyContinue) {
            try {
                $version = & py.exe -3.11 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
                if ($LASTEXITCODE -eq 0 -and $version.Trim() -eq '3.11') {
                    $launcher = 'py.exe'
                    $launcherArgs = @('-3.11')
                }
            } catch {}
            if ($null -eq $launcher) {
                try {
                    $listed = @(& py.exe --list-paths 2>$null)
                    foreach ($line in $listed) {
                        if ($line -match '^\s+-V:\S*3\.11\S*\s+(.+python\.exe)\s*$') {
                            $candidate = $Matches[1]
                            $version = & $candidate -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
                            if ($LASTEXITCODE -eq 0 -and $version.Trim() -eq '3.11') {
                                $launcher = $candidate
                                $launcherArgs = @()
                                break
                            }
                        }
                    }
                } catch {}
            }
        }
        if ($null -eq $launcher -and (Get-Command python.exe -ErrorAction SilentlyContinue)) {
            $version = & python.exe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
            if ($LASTEXITCODE -eq 0 -and $version.Trim() -eq '3.11') {
                $launcher = 'python.exe'
            }
        }
        if ($null -eq $launcher) {
            throw 'Python 3.11 x64 was not found. Install Python 3.11, then rerun this script.'
        }
        & $launcher @launcherArgs -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Creating .venv failed.' }
    }

    & $venvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed.' }
    & $venvPython -m pip install -e '.[test]'
    if ($LASTEXITCODE -ne 0) { throw 'Project dependency installation failed.' }
    & $venvPython -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'pip check failed.' }

    if (-not (Test-Path -LiteralPath (Join-Path $projectRoot '.env') -PathType Leaf)) {
        Copy-Item -LiteralPath (Join-Path $projectRoot '.env.example') -Destination (Join-Path $projectRoot '.env')
    }

    $modelArguments = @{}
    if ($ModelArchive) { $modelArguments['ArchivePath'] = $ModelArchive }
    if ($SherpaSourceDir) { $modelArguments['SherpaSourceDir'] = $SherpaSourceDir }
    if ($SourceModelRoot) { $modelArguments['SourceModelRoot'] = $SourceModelRoot }
    if ($LocalFilesOnly) { $modelArguments['LocalFilesOnly'] = $true }
    if ($ForceModels) { $modelArguments['Force'] = $true }
    & (Join-Path $projectRoot 'setup-models.ps1') @modelArguments
    & $venvPython .\scripts\verify_models.py
    if ($LASTEXITCODE -ne 0) { throw 'Final model verification failed.' }

    Write-Host ''
    Write-Host 'SETUP COMPLETE'
    Write-Host 'Run .\quick-smoke.ps1 for the small real-model acceptance.'
    Write-Host 'Run .\start-product.ps1 to open the product UI.'
} finally {
    Pop-Location
}
