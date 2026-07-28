[CmdletBinding()]
param(
    [string]$ArchivePath = '',
    [Alias('QwenSourceDir')]
    [string]$SherpaSourceDir = '',
    [string]$SourceModelRoot = '',
    [switch]$LocalFilesOnly,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$targetRoot = Join-Path $projectRoot 'assets\models\extracted'
$assetName = 'cube-audio-models-fp32-v1.zip'
$releaseUrl = 'https://github.com/yezhihuang-hub/cube-audio-repaired/releases/download/models-fp32-v1/cube-audio-models-fp32-v1.zip'
$expectedBytes = [int64]1148396221
$expectedSha256 = '5c6e41d3bccdb4cae4e9643665f8702387277b11a78e3f634e7d21e8a1e69fea'

# Paraformer and its punctuation model are no longer installed. Sherpa-ONNX
# remains responsible for diarization, VAD, and speaker embeddings.
$baseModelFiles = @(
    [pscustomobject]@{
        RelativePath = 'sherpa-onnx-pyannote-segmentation-3-0\model.onnx'
        Bytes = [int64]5992913
        Sha256 = '220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079'
    },
    [pscustomobject]@{
        RelativePath = '3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx'
        Bytes = [int64]116058710
        Sha256 = '19547e85b6c14ec44b8add4e7cb9ce353c7e995d4f1c9ffd408176ac3a2d6895'
    },
    [pscustomobject]@{
        RelativePath = 'silero_vad.onnx'
        Bytes = [int64]643854
        Sha256 = '9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6'
    }
)

function Test-ExactFile {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][int64]$Bytes,
        [Parameter(Mandatory = $true)][string]$Sha256
    )

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return $false
    }
    $item = Get-Item -LiteralPath $Path
    if ($item.Length -ne $Bytes) {
        return $false
    }
    $actual = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    return $actual -eq $Sha256
}

function Test-BaseModels {
    foreach ($spec in $baseModelFiles) {
        $path = Join-Path $targetRoot $spec.RelativePath
        if (-not (Test-ExactFile -Path $path -Bytes $spec.Bytes -Sha256 $spec.Sha256)) {
            return $false
        }
    }
    return $true
}

function Install-BaseModelsFromSource {
    param(
        [Parameter(Mandatory = $true)][string]$SourceRoot
    )

    if (-not (Test-Path -LiteralPath $SourceRoot -PathType Container)) {
        throw "Source model root does not exist: $SourceRoot"
    }
    $resolvedSourceRoot = (Resolve-Path -LiteralPath $SourceRoot).Path
    foreach ($spec in $baseModelFiles) {
        $source = Join-Path $resolvedSourceRoot $spec.RelativePath
        if (-not (Test-ExactFile -Path $source -Bytes $spec.Bytes -Sha256 $spec.Sha256)) {
            throw "Source model failed verification: $source"
        }

        $target = Join-Path $targetRoot $spec.RelativePath
        $targetParent = Split-Path -Parent $target
        New-Item -ItemType Directory -Path $targetParent -Force | Out-Null
        $temporary = Join-Path $targetParent ('.' + (Split-Path -Leaf $target) + '.copying')
        try {
            Copy-Item -LiteralPath $source -Destination $temporary -Force
            if (-not (Test-ExactFile -Path $temporary -Bytes $spec.Bytes -Sha256 $spec.Sha256)) {
                throw "Copied model failed verification: $temporary"
            }
            Move-Item -LiteralPath $temporary -Destination $target -Force
        } finally {
            if (Test-Path -LiteralPath $temporary -PathType Leaf) {
                Remove-Item -LiteralPath $temporary -Force
            }
        }
        if (-not (Test-ExactFile -Path $target -Bytes $spec.Bytes -Sha256 $spec.Sha256)) {
            throw "Installed model failed verification: $target"
        }
        Write-Host "verified  $target"
    }
}

function Install-BaseModels {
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
            if ($null -eq $curl) {
                throw 'curl.exe is required to download the base model Release asset.'
            }
            Write-Host "Downloading $releaseUrl"
            & $curl.Source -L --fail --proto '=https' --proto-redir '=https' --retry 5 --retry-delay 2 --continue-at - --output $archive $releaseUrl
            if ($LASTEXITCODE -ne 0) {
                throw "Base model download failed with exit code $LASTEXITCODE"
            }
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
        New-Item -ItemType Directory -Path $expanded | Out-Null
        $pythonPath = Get-PythonPath
        & $pythonPath (Join-Path $projectRoot 'scripts\extract_model_archive.py') $archive $expanded
        if ($LASTEXITCODE -ne 0) {
            throw "Base model extraction failed with exit code $LASTEXITCODE"
        }
        $sourceRoot = Join-Path $expanded 'assets\models\extracted'

        foreach ($spec in $baseModelFiles) {
            $source = Join-Path $sourceRoot $spec.RelativePath
            if (-not (Test-ExactFile -Path $source -Bytes $spec.Bytes -Sha256 $spec.Sha256)) {
                throw "Source model failed verification: $source"
            }
            $target = Join-Path $targetRoot $spec.RelativePath
            New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force | Out-Null
            Copy-Item -LiteralPath $source -Destination $target -Force
            if (-not (Test-ExactFile -Path $target -Bytes $spec.Bytes -Sha256 $spec.Sha256)) {
                throw "Installed model failed verification: $target"
            }
            Write-Host "verified  $target"
        }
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
}

function Get-PythonPath {
    $venvPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $venvPython -PathType Leaf) {
        return $venvPython
    }
    $python = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($null -eq $python) {
        $python = Get-Command python -ErrorAction SilentlyContinue
    }
    if ($null -eq $python) {
        throw 'Python 3 is required to verify and provision models.'
    }
    return $python.Source
}

New-Item -ItemType Directory -Path $targetRoot -Force | Out-Null

if ($ArchivePath -and $SourceModelRoot) {
    throw 'ArchivePath and SourceModelRoot are alternative base-model sources; specify only one.'
}
if ($Force -or -not (Test-BaseModels)) {
    if ($SourceModelRoot) {
        Install-BaseModelsFromSource -SourceRoot $SourceModelRoot
    } elseif ($LocalFilesOnly -and -not $ArchivePath) {
        throw 'Base models are missing or invalid and LocalFilesOnly forbids downloading them.'
    } else {
        Install-BaseModels
    }
} else {
    Write-Host 'Sherpa diarization/VAD/speaker models are already installed.'
}

$pythonPath = Get-PythonPath
$qwenScript = Join-Path $projectRoot 'scripts\download_qwen3_asr_model.py'
$qwenTarget = Join-Path $targetRoot 'sherpa-onnx-qwen3-asr-0.6B-fp32\model_0.6B'
$qwenArgs = @($qwenScript, '--model-root', $qwenTarget)
$selectedSherpaSource = if ($SherpaSourceDir) { $SherpaSourceDir } else { $SourceModelRoot }
if ($selectedSherpaSource) {
    $qwenArgs += @('--source-dir', $selectedSherpaSource)
} elseif ($LocalFilesOnly) {
    $qwenArgs += '--local-files-only'
}
if ($Force) {
    $qwenArgs += '--force'
}
& $pythonPath @qwenArgs
if ($LASTEXITCODE -ne 0) {
    throw "Sherpa Qwen3-ASR provisioning failed with exit code $LASTEXITCODE"
}

foreach ($spec in $baseModelFiles) {
    $path = Join-Path $targetRoot $spec.RelativePath
    if (-not (Test-ExactFile -Path $path -Bytes $spec.Bytes -Sha256 $spec.Sha256)) {
        throw "Final base model verification failed: $path"
    }
}

& $pythonPath (Join-Path $projectRoot 'scripts\verify_models.py') --model-root $targetRoot
if ($LASTEXITCODE -ne 0) {
    throw "Final model-manifest verification failed with exit code $LASTEXITCODE"
}

Write-Host 'Sherpa Qwen3-ASR FP32 + diarization + speaker runtime models are ready.'
