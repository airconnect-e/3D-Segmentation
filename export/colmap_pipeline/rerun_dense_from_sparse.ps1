<#
Build a COLMAP dense workspace from an existing sparse model without rerunning SfM.
The output intentionally retains stereo/depth_maps for exact per-image
visibility and segmentation back-projection.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Images,
    [Parameter(Mandatory = $true)][string]$SparseModel,
    [Parameter(Mandatory = $true)][string]$Output,
    [string]$Colmap = (Join-Path $PSScriptRoot "colmap_bin\bin\colmap.exe"),
    [ValidateRange(1, 10000)][int]$MaxImageSize = 1280,
    [ValidateRange(1, 100)][int]$MinNumPixels = 2
)

$ErrorActionPreference = "Stop"
foreach ($entry in @{ Images = $Images; SparseModel = $SparseModel; Colmap = $Colmap }.GetEnumerator()) {
    if (-not (Test-Path -LiteralPath $entry.Value)) { throw "$($entry.Key) not found: $($entry.Value)" }
}
if (-not (Test-Path -LiteralPath (Join-Path $SparseModel "cameras.bin")) -or
    -not (Test-Path -LiteralPath (Join-Path $SparseModel "images.bin"))) {
    throw "SparseModel must contain cameras.bin and images.bin: $SparseModel"
}
if (Test-Path -LiteralPath $Output) {
    $existing = Get-ChildItem -LiteralPath $Output -Force -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($existing) { throw "Output already contains data: $Output. Choose a new directory to avoid overwriting depth maps." }
}
New-Item -ItemType Directory -Force -Path $Output | Out-Null

function Invoke-Colmap([string]$Step, [string[]]$Arguments) {
    Write-Host "`n==== $Step ====" -ForegroundColor Cyan
    & $Colmap @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Step failed with exit code $LASTEXITCODE." }
}

Invoke-Colmap "image_undistorter" @(
    "image_undistorter", "--image_path", $Images, "--input_path", $SparseModel,
    "--output_path", $Output, "--output_type", "COLMAP", "--max_image_size", $MaxImageSize
)
Invoke-Colmap "patch_match_stereo" @(
    "patch_match_stereo", "--workspace_path", $Output, "--workspace_format", "COLMAP",
    "--PatchMatchStereo.geom_consistency", "1", "--PatchMatchStereo.cache_size", "8"
)
Invoke-Colmap "stereo_fusion" @(
    "stereo_fusion", "--workspace_path", $Output, "--workspace_format", "COLMAP",
    "--input_type", "geometric", "--output_path", (Join-Path $Output "fused.ply"),
    "--StereoFusion.min_num_pixels", $MinNumPixels,
    "--StereoFusion.max_reproj_error", "3", "--StereoFusion.max_depth_error", "0.02",
    "--StereoFusion.max_normal_error", "25"
)
Write-Host "Dense workspace complete: $Output" -ForegroundColor Green
Write-Host "Depth maps retained at: $(Join-Path $Output 'stereo\depth_maps')" -ForegroundColor Green
