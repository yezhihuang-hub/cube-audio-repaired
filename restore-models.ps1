[CmdletBinding(DefaultParameterSetName = 'Copy')]
param(
    [Parameter(Mandatory = $true, ParameterSetName = 'Copy')]
    [string]$SourceModelRoot,

    [Parameter(Mandatory = $true, ParameterSetName = 'Verify')]
    [switch]$VerifyOnly,

    [Parameter(ParameterSetName = 'Copy')]
    [switch]$ReplaceCorrupt
)

$ErrorActionPreference = 'Stop'

$projectRoot = $PSScriptRoot
$targetRoot = Join-Path $projectRoot 'assets\models\extracted'
$manifestPath = Join-Path $targetRoot 'MODEL_MANIFEST.json'
$manifestSha256 = '81c2d7a17df33695bb4b24158c80f91a628b6a74825788b20eae8b0bcd613ec1'

$modelFiles = @(
    [pscustomobject]@{
        RelativePath = 'sherpa-onnx-paraformer-zh-2024-03-09\model.onnx'
        Bytes = [int64]822641426
        Sha256 = 'ed302fb061dcb65655b5240f5f8cd18d6d6c2f5c2b5cb63184d413d728bc1ec4'
    },
    [pscustomobject]@{
        RelativePath = 'sherpa-onnx-paraformer-zh-2024-03-09\tokens.txt'
        Bytes = [int64]75354
        Sha256 = '6c0e3b35cece259829e6cb5b8d90d13db88f61ea3a2953d11898e4b2bfd7a2e2'
    },
    [pscustomobject]@{
        RelativePath = 'sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12\model.onnx'
        Bytes = [int64]294372519
        Sha256 = 'e93593a6dbd69a07f8734ef269dbe861a379755f8d1c8354719432116f2c44bd'
    },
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

function Assert-ExactFile {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][int64]$Bytes,
        [Parameter(Mandatory = $true)][string]$Sha256,
        [Parameter(Mandatory = $true)][string]$Label
    )

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Missing $Label`: $Path"
    }
    $item = Get-Item -LiteralPath $Path
    if ($item.Length -ne $Bytes) {
        throw "Size mismatch for $Label`: expected $Bytes, got $($item.Length): $Path"
    }
    $actual = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $Sha256) {
        throw "SHA-256 mismatch for $Label`: expected $Sha256, got $actual`: $Path"
    }
}

New-Item -ItemType Directory -Path $targetRoot -Force | Out-Null

$sourceRoot = $null
if ($PSCmdlet.ParameterSetName -eq 'Copy') {
    if (-not (Test-Path -LiteralPath $SourceModelRoot -PathType Container)) {
        throw "Source model root does not exist: $SourceModelRoot"
    }
    $sourceRoot = (Resolve-Path -LiteralPath $SourceModelRoot).Path
    $resolvedTarget = (Resolve-Path -LiteralPath $targetRoot).Path
    if ($sourceRoot -eq $resolvedTarget) {
        throw 'SourceModelRoot and target model root are the same. Use -VerifyOnly instead.'
    }

    $sourceManifestPath = Join-Path $sourceRoot 'MODEL_MANIFEST.json'
    Assert-ExactFile -Path $sourceManifestPath -Bytes 1729 -Sha256 $manifestSha256 -Label 'source MODEL_MANIFEST.json'

    $targetManifestIsValid = $false
    if (Test-Path -LiteralPath $manifestPath -PathType Leaf) {
        $targetManifestItem = Get-Item -LiteralPath $manifestPath
        if ($targetManifestItem.Length -eq 1729) {
            $targetManifestHash = (Get-FileHash -LiteralPath $manifestPath -Algorithm SHA256).Hash.ToLowerInvariant()
            $targetManifestIsValid = $targetManifestHash -eq $manifestSha256
        }
    }
    if (-not $targetManifestIsValid) {
        # The source manifest is already exact-hash verified. Replacing only this
        # text file is safe and also repairs Windows CRLF checkout conversion.
        Copy-Item -LiteralPath $sourceManifestPath -Destination $manifestPath -Force
    }
}

Assert-ExactFile -Path $manifestPath -Bytes 1729 -Sha256 $manifestSha256 -Label 'MODEL_MANIFEST.json'

$verifiedBytes = [int64]0
foreach ($spec in $modelFiles) {
    $target = Join-Path $targetRoot $spec.RelativePath

    if ($PSCmdlet.ParameterSetName -eq 'Copy') {
        $source = Join-Path $sourceRoot $spec.RelativePath
        Assert-ExactFile -Path $source -Bytes $spec.Bytes -Sha256 $spec.Sha256 -Label "source $($spec.RelativePath)"

        $targetIsValid = $false
        if (Test-Path -LiteralPath $target -PathType Leaf) {
            $targetItem = Get-Item -LiteralPath $target
            if ($targetItem.Length -eq $spec.Bytes) {
                $targetHash = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant()
                $targetIsValid = $targetHash -eq $spec.Sha256
            }
            if (-not $targetIsValid -and -not $ReplaceCorrupt) {
                throw "Target exists but is not the expected file: $target. Re-run with -ReplaceCorrupt only after confirming this target."
            }
        }

        if (-not $targetIsValid) {
            New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force | Out-Null
            Copy-Item -LiteralPath $source -Destination $target -Force:$ReplaceCorrupt
        }
    }

    Assert-ExactFile -Path $target -Bytes $spec.Bytes -Sha256 $spec.Sha256 -Label "target $($spec.RelativePath)"
    $verifiedBytes += $spec.Bytes
    Write-Host "verified  $($spec.RelativePath)"
}

Write-Host ''
Write-Host "Verified exact full-precision model chain: $($modelFiles.Count) files, $verifiedBytes bytes."
Write-Host 'Keep ASR_MODEL_FILE=model.onnx and SPEAKER_EMBEDDING_MODEL_FILE=3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx.'
Write-Host 'Next: copy .env.example to .env, start the service, then inspect GET /avs/ready.'
