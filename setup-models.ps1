[CmdletBinding()]
param(
    [string]$ArchivePath = '',
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$assetName = 'cube-audio-models-fp32-v1.zip'
$releaseUrl = 'https://github.com/yezhihuang-hub/cube-audio-repaired/releases/download/models-fp32-v1/cube-audio-models-fp32-v1.zip'
$expectedBytes = [int64]1148396221
$expectedSha256 = '5c6e41d3bccdb4cae4e9643665f8702387277b11a78e3f634e7d21e8a1e69fea'

if (-not $Force) {
    try {
        & (Join-Path $projectRoot 'restore-models.ps1') -VerifyOnly
        Write-Host 'The exact full-precision model chain is already installed.'
        return
    } catch {
        Write-Host 'Models are absent or incomplete; provisioning will continue.'
    }
} else {
    Write-Host 'Forced model provisioning requested; the Release asset will be verified and restored.'
}

$temporaryRoot = Join-Path ([IO.Path]::GetTempPath()) ("cube-audio-models-" + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $temporaryRoot | Out-Null
try {
    $archive = Join-Path $temporaryRoot $assetName
    if ($ArchivePath) {
        if (-not (Test-Path -LiteralPath $ArchivePath -PathType Leaf)) {
            throw "Model archive does not exist: $ArchivePath"
        }
        Copy-Item -LiteralPath $ArchivePath -Destination $archive
    } else {
        $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
        if ($null -eq $curl) { throw 'curl.exe is required to download the GitHub Release asset.' }
        Write-Host "Downloading $releaseUrl"
        & $curl.Source -L --fail --retry 3 --retry-delay 2 --output $archive $releaseUrl
        if ($LASTEXITCODE -ne 0) { throw "Model download failed with exit code $LASTEXITCODE" }
    }

    $item = Get-Item -LiteralPath $archive
    if ($item.Length -ne $expectedBytes) {
        throw "Model archive size mismatch: expected $expectedBytes, got $($item.Length)"
    }
    $actualHash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $expectedSha256) {
        throw "Model archive SHA-256 mismatch: expected $expectedSha256, got $actualHash"
    }

    $expanded = Join-Path $temporaryRoot 'expanded'
    Expand-Archive -LiteralPath $archive -DestinationPath $expanded
    $sourceRoot = Join-Path $expanded 'assets\models\extracted'
    $restore = Join-Path $projectRoot 'restore-models.ps1'
    if ($Force) {
        & $restore -SourceModelRoot $sourceRoot -ReplaceCorrupt
    } else {
        & $restore -SourceModelRoot $sourceRoot
    }
    Write-Host 'Model Release asset installed and verified.'
} finally {
    if (Test-Path -LiteralPath $temporaryRoot) {
        $resolvedTemporary = (Resolve-Path -LiteralPath $temporaryRoot).Path
        $resolvedSystemTemp = (Resolve-Path -LiteralPath ([IO.Path]::GetTempPath())).Path
        if (-not $resolvedTemporary.StartsWith($resolvedSystemTemp, [StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to clean unexpected temporary path: $resolvedTemporary"
        }
        Remove-Item -LiteralPath $resolvedTemporary -Recurse -Force
    }
}
