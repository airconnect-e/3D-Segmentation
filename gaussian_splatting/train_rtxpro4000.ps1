<# Train a COLMAP-initialized 3D Gaussian Splatting scene within RTX PRO 4000's 24 GB VRAM. #>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Scene,
    [string]$Name = "scene",
    [ValidateRange(1, 8)][int]$DataFactor = 1,
    [ValidateRange(1000, 100000)][int]$MaxSteps = 60000,
    [ValidateRange(1000000, 5000000)][int]$MaxGaussians = 2000000,
    [string]$VenvDir = (Join-Path (Split-Path $PSScriptRoot -Parent) ".venv-gsplat"),
    [string]$GsplatDir = (Join-Path (Split-Path $PSScriptRoot -Parent) "third_party\gsplat"),
    [string]$RunsDir = (Join-Path (Split-Path $PSScriptRoot -Parent) "runs")
)

$ErrorActionPreference = "Stop"
$Scene = (Resolve-Path $Scene).Path
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$Trainer = Join-Path $GsplatDir "examples\simple_trainer.py"
$ResultDir = Join-Path $RunsDir $Name

if (-not (Test-Path (Join-Path $Scene "images")) -or -not (Test-Path (Join-Path $Scene "sparse\0"))) {
    throw "-Scene must contain images/ and sparse/0/. Got '$Scene'."
}
if (-not (Test-Path $VenvPython) -or -not (Test-Path $Trainer)) {
    throw "gsplat is not installed. Run .\gaussian_splatting\setup_gsplat.ps1 first."
}
if (Test-Path $ResultDir) {
    throw "Result directory already exists: '$ResultDir'. Choose another -Name instead of overwriting a run."
}

New-Item -ItemType Directory -Force $RunsDir | Out-Null
$lastStep = $MaxSteps - 1
$evalSteps = @([math]::Floor($MaxSteps / 4), [math]::Floor($MaxSteps / 2), $MaxSteps) | Select-Object -Unique

& nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

Push-Location $GsplatDir
try {
    # Quality profile: full-resolution input, MCMC densification, and a long
    # optimization.  On an RTX PRO 4000, pass -DataFactor 2 only if this scene
    # genuinely exhausts 24 GB VRAM.
    & $VenvPython $Trainer mcmc `
        --data-dir $Scene `
        --data-factor $DataFactor `
        --result-dir $ResultDir `
        --max-steps $MaxSteps `
        --strategy.cap-max $MaxGaussians `
        --save-steps $MaxSteps `
        --eval-steps $evalSteps `
        --ply-steps $MaxSteps `
        --save-ply `
        --disable-viewer
    if ($LASTEXITCODE -ne 0) { throw "gsplat training failed with exit code $LASTEXITCODE." }
}
finally {
    Pop-Location
}

Write-Host "Finished: $ResultDir\ply\point_cloud_$lastStep.ply" -ForegroundColor Green
