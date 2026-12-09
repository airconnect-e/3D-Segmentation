<#
Resumable surface-to-deliverable workflow for the current COLMAP/gsplat scene.

Prerequisites (already complete for the current scene):
  1. COLMAP images + sparse/0, and preferably dense_visibility/fused.ply.
  2. A trained gsplat Gaussian PLY.

This script selects a surface source, builds tiled Poisson meshes when needed,
then optionally runs Blender cleanup, UV unwrap, texture/PBR baking, and export.
#>
[CmdletBinding()]
param(
    [ValidateSet("DenseCloud", "Gaussian")][string]$SurfaceSource = "DenseCloud",
    [string]$Scene = "",
    [string]$DensePly = "",
    [string]$GaussianPly = "",
    [string]$DenseInitDir = "",
    [string]$MeshRoot = "",
    [string]$AssetRoot = "",
    [string]$PythonExe = "",
    [string]$ColmapExe = "",
    [string]$BlenderExe = "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe",
    [ValidateRange(2, 8)][int]$GridX = 4,
    [ValidateRange(2, 8)][int]$GridZ = 4,
    [ValidateRange(0.0, 0.49)][double]$Overlap = 0.08,
    [ValidateRange(8, 13)][int]$PoissonDepth = 11,
    [ValidateRange(0.1, 20.0)][double]$PointWeight = 4,
    [ValidateRange(0.0, 20.0)][double]$Trim = 8,
    [ValidateRange(0.0, 1.0)][double]$GaussianOpacityThreshold = 0.05,
    [ValidateRange(0, 20000000)][int]$MaxGaussianPoints = 0,
    [switch]$BakeTextures,
    [ValidateSet(1024, 2048, 4096, 8192, 16384)][int]$TextureSize = 4096,
    [ValidateRange(100, 10000000)][int]$TargetFacesPerTile = 1000000,
    [ValidateRange(0, 10000)][int]$FillHoleSides = 32,
    [ValidateRange(0.0, 1.0)][double]$VoxelSize = 0.0,
    [switch]$PhotoTexture,
    [ValidateRange(1, 2000)][int]$PhotoMaxCameras = 200,
    [ValidateRange(1.0, 89.9)][double]$PhotoMinAngleDeg = 85.0,
    [ValidateRange(0.0, 64.0)][double]$PhotoCosineExponent = 8.0,
    [ValidateRange(0, 512)][int]$PhotoInpaintSteps = 48,
    [switch]$PhotoNoOcclusion,
    [switch]$LabelMap,
    [string]$DetailDir = "",
    [ValidateRange(0.0, 8.0)][double]$DetailStrength = 0.5,
    [ValidateRange(0.1, 89.0)][double]$DetailMaxTiltDeg = 30.0,
    [ValidateRange(0.25, 64.0)][double]$UvIslandMargin = 2.0,
    [ValidateRange(1.0, 89.9)][double]$UvAngleLimit = 89.0,
    [ValidateRange(0.001, 0.999)][double]$UvMinFill = 0.10,
    [ValidateRange(0, 64)][int]$BakeMargin = 2,
    [string]$OnlyTile = "",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$meshRootWasSpecified = [bool]$MeshRoot
$Scene = if ($Scene) { $Scene } else { Join-Path $root "data\scenes" }
$DensePly = if ($DensePly) { $DensePly } else { Join-Path $Scene "dense_visibility\fused.ply" }
$GaussianPly = if ($GaussianPly) { $GaussianPly } else { Join-Path $root "runs\road_scene_densefixed_5m\ply\point_cloud_19999.ply" }
$DenseInitDir = if ($DenseInitDir) { $DenseInitDir } else { Join-Path $root "data\gsplat_dense_init_5m" }
$MeshRoot = if ($meshRootWasSpecified) {
    $MeshRoot
} elseif ($SurfaceSource -eq "Gaussian") {
    Join-Path $root "runs\road_mesh_gaussian_tiles"
} else {
    Join-Path $root "runs\road_mesh_tiles_hd"
}
$AssetRoot = if ($AssetRoot) { $AssetRoot } else { Join-Path $root "runs\road_asset_pbr" }
$PythonExe = if ($PythonExe) { $PythonExe } else { Join-Path $root ".venv-gsplat311\Scripts\python.exe" }
$ColmapExe = if ($ColmapExe) { $ColmapExe } else { Join-Path $root "export\colmap_pipeline\colmap_bin\bin\colmap.exe" }

function Full-Path([string]$PathValue) {
    return [System.IO.Path]::GetFullPath($PathValue)
}
function Require-Path([string]$Label, [string]$PathValue) {
    if (-not (Test-Path -LiteralPath $PathValue)) { throw "$Label not found: $PathValue" }
}
function Invoke-Python([string[]]$Arguments) {
    Write-Host "python $($Arguments -join ' ')" -ForegroundColor DarkGray
    if ($DryRun) { return }
    & $PythonExe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python stage failed with exit code $LASTEXITCODE" }
}
function Format-Invariant([double]$Value) {
    # A comma decimal separator from a localised shell would break argparse.
    return $Value.ToString("R", [System.Globalization.CultureInfo]::InvariantCulture)
}
function Quote-ProcessArgument([string]$Value) {
    if ($Value -notmatch '[\s"]') { return $Value }
    return '"' + $Value.Replace('"', '\"') + '"'
}

$Scene = Full-Path $Scene
$DensePly = Full-Path $DensePly
$GaussianPly = Full-Path $GaussianPly
$DenseInitDir = Full-Path $DenseInitDir
$MeshRoot = Full-Path $MeshRoot
$AssetRoot = Full-Path $AssetRoot
$PythonExe = Full-Path $PythonExe
$ColmapExe = Full-Path $ColmapExe
$BlenderExe = Full-Path $BlenderExe

Require-Path "COLMAP scene" $Scene
foreach ($name in @("cameras.bin", "images.bin", "points3D.bin")) {
    Require-Path "COLMAP sparse model file" (Join-Path $Scene "sparse\0\$name")
}
Require-Path "Python" $PythonExe
Require-Path "COLMAP executable" $ColmapExe
Require-Path "Dense initialization labels" $DenseInitDir
if ($SurfaceSource -eq "Gaussian") {
    Require-Path "Gaussian scene" $GaussianPly
}
if ($SurfaceSource -eq "DenseCloud") { Require-Path "Dense oriented PLY" $DensePly }

Write-Host "COLMAP camera/sparse model: READY" -ForegroundColor Green
if (Test-Path $GaussianPly) {
    Write-Host "Gaussian scene: READY ($GaussianPly)" -ForegroundColor Green
}
else {
    Write-Host "Gaussian scene: NOT PROVIDED (not required for DenseCloud surface mode)" -ForegroundColor Yellow
}
Write-Host "Surface source: $SurfaceSource" -ForegroundColor Cyan

$surfacePoints = $DensePly
if ($SurfaceSource -eq "Gaussian") {
    $surfacePoints = Join-Path $MeshRoot "gaussian_oriented_points.ply"
    $surfaceSummary = Join-Path $MeshRoot "gaussian_oriented_summary.json"
    if (-not ((Test-Path $surfacePoints) -and (Test-Path $surfaceSummary))) {
        if (-not $DryRun) { New-Item -ItemType Directory -Force $MeshRoot | Out-Null }
        $arguments = @(
            (Join-Path $PSScriptRoot "gaussian_to_oriented_ply.py"),
            "--gaussian-ply", $GaussianPly,
            "--scene", $Scene,
            "--output", $surfacePoints,
            "--summary", $surfaceSummary,
            "--opacity-threshold", $GaussianOpacityThreshold,
            "--max-points", $MaxGaussianPoints
        )
        Invoke-Python $arguments
    }
    else { Write-Host "Gaussian oriented points: REUSED" -ForegroundColor Green }
}

$tileMetadata = Join-Path $MeshRoot "tiles.json"
if (-not (Test-Path $tileMetadata)) {
    if (-not $DryRun) { New-Item -ItemType Directory -Force $MeshRoot | Out-Null }
    Invoke-Python @(
        (Join-Path $root "segmentation\tile_oriented_ply.py"),
        "--source", $surfacePoints,
        "--output-dir", $MeshRoot,
        "--grid-x", $GridX,
        "--grid-z", $GridZ,
        "--overlap", $Overlap,
        "--chunk-size", "1000000"
    )
}
else {
    $existingTiles = Get-Content $tileMetadata -Raw | ConvertFrom-Json
    if ((Full-Path ([string]$existingTiles.source)) -ne (Full-Path $surfacePoints)) {
        throw "Existing tiles use a different surface source: $($existingTiles.source). Choose another -MeshRoot."
    }
    Write-Host "Point-cloud tiles: REUSED ($tileMetadata)" -ForegroundColor Green
}

$meshManifest = Join-Path $MeshRoot "mesh_manifest.json"
if (-not (Test-Path $meshManifest)) {
    $meshArguments = @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $root "run_tiled_mesh_hd.ps1"),
        "-Depth", $PoissonDepth,
        "-PointWeight", $PointWeight,
        "-Trim", $Trim,
        "-TileRoot", $MeshRoot,
        "-DenseInitDir", $DenseInitDir,
        "-ColmapExe", $ColmapExe,
        "-PythonExe", $PythonExe
    )
    Write-Host "powershell $($meshArguments -join ' ')" -ForegroundColor DarkGray
    if (-not $DryRun) {
        & powershell.exe @meshArguments
        if ($LASTEXITCODE -ne 0) { throw "Tiled meshing failed with exit code $LASTEXITCODE" }
    }
}
else { Write-Host "Surface meshes: REUSED ($meshManifest)" -ForegroundColor Green }

if (-not $BakeTextures) {
    Write-Host "Mesh workflow ready. Add -BakeTextures to run cleanup, UV and PBR baking." -ForegroundColor Yellow
    exit 0
}
Require-Path "Blender" $BlenderExe
if ($TextureSize -eq 16384) {
    Write-Warning "16K textures use several GB of RAM per tile. Process one tile at a time with -OnlyTile."
}
if ($DryRun -and -not (Test-Path $meshManifest)) {
    Write-Host "Dry-run stops before reading a not-yet-created mesh manifest." -ForegroundColor Yellow
    exit 0
}

$manifest = Get-Content $meshManifest -Raw | ConvertFrom-Json
if (-not $DryRun) { New-Item -ItemType Directory -Force $AssetRoot | Out-Null }
foreach ($tile in $manifest.tiles) {
    if ($OnlyTile -and $tile.id -ne $OnlyTile) { continue }
    $tileOutput = Join-Path $AssetRoot ("tile_" + $tile.id)
    $summary = Join-Path $tileOutput "asset_summary.json"
    if (Test-Path $summary) {
        Write-Host "PBR asset $($tile.id): REUSED" -ForegroundColor Green
        continue
    }
    if (Test-Path $tileOutput) {
        $partialFiles = @(Get-ChildItem -LiteralPath $tileOutput -Force -ErrorAction SilentlyContinue)
        if ($partialFiles.Count -gt 0) {
            $assetRootPrefix = $AssetRoot.TrimEnd('\') + '\'
            $tileFullPath = Full-Path $tileOutput
            if (-not $tileFullPath.StartsWith($assetRootPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "Refusing to archive a partial tile outside AssetRoot: $tileFullPath"
            }
            $archive = "$tileOutput.partial.$(Get-Date -Format 'yyyyMMdd_HHmmss')"
            Write-Host "Archiving interrupted tile $($tile.id) -> $archive" -ForegroundColor Yellow
            if (-not $DryRun) {
                Move-Item -LiteralPath $tileOutput -Destination $archive
            }
        }
    }
    if (-not $DryRun) { New-Item -ItemType Directory -Force $tileOutput | Out-Null }
    $blenderArguments = @(
        "--background", "--python", (Join-Path $PSScriptRoot "blender_clean_uv_bake.py"), "--",
        "--input", [string]$tile.obj,
        "--output-dir", $tileOutput,
        "--texture-size", $TextureSize,
        "--target-faces", $TargetFacesPerTile,
        "--fill-hole-sides", $FillHoleSides,
        "--voxel-size", $VoxelSize,
        "--bake-margin", $BakeMargin,
        "--uv-island-margin", (Format-Invariant $UvIslandMargin),
        "--uv-angle-limit", (Format-Invariant $UvAngleLimit),
        "--uv-min-fill", (Format-Invariant $UvMinFill)
    )
    if ($PhotoTexture) {
        $blenderArguments += @(
            "--photo-scene", $Scene,
            "--photo-max-cameras", $PhotoMaxCameras,
            "--photo-min-angle-deg", (Format-Invariant $PhotoMinAngleDeg),
            "--photo-cosine-exponent", (Format-Invariant $PhotoCosineExponent),
            "--photo-inpaint-steps", $PhotoInpaintSteps
        )
        if ($PhotoNoOcclusion) { $blenderArguments += "--photo-no-occlusion" }
        if ($DetailDir) {
            $detailFull = Full-Path $DetailDir
            Require-Path "Detail relief manifest" (Join-Path $detailFull "detail_manifest.json")
            $blenderArguments += @(
                "--detail-dir", $detailFull,
                "--detail-strength", (Format-Invariant $DetailStrength),
                "--detail-max-tilt-deg", (Format-Invariant $DetailMaxTiltDeg)
            )
        }
    }
    elseif ($DetailDir) {
        throw "-DetailDir needs -PhotoTexture: the detail bake reuses its camera geometry."
    }
    if ($LabelMap) { $blenderArguments += "--label-map" }
    Write-Host "Blender bake $($tile.id) -> $tileOutput" -ForegroundColor Cyan
    if ($DryRun) { continue }
    $argumentLine = ($blenderArguments | ForEach-Object { Quote-ProcessArgument ([string]$_) }) -join " "
    $process = Start-Process -FilePath $BlenderExe -ArgumentList $argumentLine `
        -Wait -PassThru -NoNewWindow `
        -RedirectStandardOutput (Join-Path $tileOutput "blender_stdout.log") `
        -RedirectStandardError (Join-Path $tileOutput "blender_stderr.log")
    if ($process.ExitCode -ne 0 -or -not (Test-Path $summary)) {
        throw "Blender bake failed for $($tile.id); see $tileOutput"
    }
}

if (-not $DryRun) {
    $assets = @()
    foreach ($tile in $manifest.tiles) {
        $tileOutput = Join-Path $AssetRoot ("tile_" + $tile.id)
        $summaryPath = Join-Path $tileOutput "asset_summary.json"
        if (-not (Test-Path $summaryPath)) { continue }
        $summary = Get-Content $summaryPath -Raw | ConvertFrom-Json
        $textures = @("BaseColor.png", "Normal.png", "AO.png", "Roughness.png", "Metallic.png")
        if ($LabelMap) { $textures += "Label.png" }
        if ($DetailDir) { $textures += "Normal_detail.png" }
        $assets += [PSCustomObject]@{
            id = $tile.id
            vertices = [int64]$summary.output_vertices
            triangles = [int64]$summary.output_triangles
            uv_fill_fraction = $summary.uv_fill_fraction
            base_color_source = $summary.base_color_source
            obj = (Join-Path $tileOutput "mesh_textured.obj")
            glb = (Join-Path $tileOutput "mesh_textured.glb")
            blend = (Join-Path $tileOutput "asset.blend")
            textures = $textures
        }
    }
    [PSCustomObject]@{
        source_mesh_manifest = $meshManifest
        surface_source = $SurfaceSource
        texture_size = $TextureSize
        target_faces_per_tile = $TargetFacesPerTile
        photo_texture = [bool]$PhotoTexture
        label_map = [bool]$LabelMap
        detail_normal = [bool]$DetailDir
        asset_count = $assets.Count
        assets = $assets
    } | ConvertTo-Json -Depth 6 | Set-Content (Join-Path $AssetRoot "asset_manifest.json") -Encoding UTF8
    Write-Host "Asset workflow complete: $(Join-Path $AssetRoot 'asset_manifest.json')" -ForegroundColor Green
}
