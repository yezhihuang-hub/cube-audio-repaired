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
$setupScript = Join-Path $projectRoot 'setup-models.ps1'

if (-not (Test-Path -LiteralPath $setupScript -PathType Leaf)) {
    throw "Missing canonical model setup script: $setupScript"
}

# Keep one implementation of the model contract.  setup-models.ps1 verifies
# every local source before copying, stages each file beside its destination,
# atomically replaces the target, and runs the canonical 11-file verifier.
$arguments = @{
    LocalFilesOnly = $true
}
if ($PSCmdlet.ParameterSetName -eq 'Copy') {
    if (-not (Test-Path -LiteralPath $SourceModelRoot -PathType Container)) {
        throw "Source model root does not exist: $SourceModelRoot"
    }
    $arguments['SourceModelRoot'] = (Resolve-Path -LiteralPath $SourceModelRoot).Path
}
if ($ReplaceCorrupt) {
    # Retained for command-line compatibility.  Force also refreshes files that
    # already verify; corrupt known targets are safely repaired either way.
    $arguments['Force'] = $true
}

& $setupScript @arguments
if ($LASTEXITCODE -ne 0) {
    throw "Model restore/verification failed with exit code $LASTEXITCODE"
}

if ($PSCmdlet.ParameterSetName -eq 'Verify') {
    Write-Host 'Verified the exact local Sherpa Qwen3-ASR FP32 model chain.'
} else {
    Write-Host 'Restored and verified the exact Sherpa Qwen3-ASR FP32 model chain.'
}
