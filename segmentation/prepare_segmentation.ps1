<# Build the disk-backed spatial index required before multi-view 3D label fusion. #>
[CmdletBinding()]
param(
    [string]$Cloud = (Join-Path (Split-Path $PSScriptRoot -Parent) "data\fused_dense.ply"),
    [string]$OutputDir = (Join-Path (Split-Path $PSScriptRoot -Parent) "data\segmentation_cache"),
    [double]$TileSize = 0.5,
    [string]$Python = "python",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
if (-not (Test-Path $Cloud)) { throw "Point cloud not found: $Cloud" }
& $Python (Join-Path $PSScriptRoot "prepare_cloud_index.py") `
    --input $Cloud --output-dir $OutputDir --tile-size $TileSize $(if ($Force) { "--force" })
if ($LASTEXITCODE -ne 0) { throw "Cloud-index preparation failed with exit code $LASTEXITCODE." }
