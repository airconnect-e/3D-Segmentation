<#
  run_object_photo_asset.ps1 - phone videos of one object -> textured mesh.
  ---------------------------------------------------------------------------
  The road workflow (run_asset_workflow.ps1) is tiled and bakes per tile in
  Cycles. A single object captured on phone video needs neither: this builds
  one mesh and one large photo-projected atlas, up to 16K.

    frames  sharpest frame per 1/TargetFps s, native resolution
    sfm     SIFT, sequential + vocab-tree matching, incremental mapper
    dense   undistort at DenseMaxImageSize, PatchMatch on every DenseStride-th
            frame plus frames that cover what the stride misses, fusion
    crop    upright cylinder around the capture focus, on the fused cloud,
            so Poisson's octree is not spent on the background
    mesh    Poisson at a low trim, then removal of surface far from the cloud
            and of small disconnected pieces
    uv      Blender decimate + smart_project + concave pack
    bake    full-resolution undistort, GPU photo projection (bake_photo_atlas.py)

  Every stage is skipped when its output already exists, so a run can be
  stopped and resumed. Use -Stop to end after a stage, e.g. -Stop sfm to check
  registration before committing to dense MVS, and -Stop dense to read the
  prepare_object_mesh.py --report it prints before choosing the crop.

    powershell -ExecutionPolicy Bypass -File asset_pipeline\run_object_photo_asset.ps1 `
        -Videos data\box_capture\raw -Work data\box_capture -Stop dense
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Videos,
    [Parameter(Mandatory = $true)][string]$Work,
    [string]$Colmap = "",
    [string]$Python = "",
    [string]$BlenderExe = "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe",
    [ValidateRange(0.1, 30)][double]$TargetFps = 3,
    [string]$CameraModel = "OPENCV",
    [ValidateRange(1, 200)][int]$OverlapFrames = 15,
    [ValidateRange(0, 500)][int]$VocabImages = 25,
    # Geometry only: the texture is projected from the full-resolution frames,
    # so dense depth does not need them. PatchMatch time scales with pixels
    # times source views; 2000 px with 20 sources took 12 s a view on an RTX
    # PRO 4000, three hours for this capture.
    [ValidateRange(500, 10000)][int]$DenseMaxImageSize = 1600,
    [ValidateRange(2, 40)][int]$DenseSourceImages = 12,
    # Video at a few fps sees every surface from many neighbouring frames, so
    # every second frame as a PatchMatch reference halves dense time. All
    # frames remain source views for the ones kept.
    [ValidateRange(1, 20)][int]$DenseStride = 2,
    # The stride starves parts filmed briefly or from afar. Add references back
    # until every coverage cell is seen by this many (0 = stride only). On the
    # box capture, 10 added 350 references to stride 3's 322, nearly all from
    # the clips of the less-filmed second cabinet.
    [ValidateRange(0, 100)][int]$DenseMinViews = 10,
    [ValidateRange(1, 100000)][int]$DenseMinGain = 50,
    [ValidateRange(1, 64)][int]$CacheSize = 24,
    [ValidateRange(8, 14)][int]$PoissonDepth = 12,
    # Poisson's trim is relative to sample density and deletes whatever was
    # filmed from farther away. Keep it low and cull by distance to the cloud
    # instead (MaxGap point spacings; 0 = off).
    [ValidateRange(0, 20)][double]$PoissonTrim = 5,
    [ValidateRange(0, 20)][double]$MaxGap = 2,
    [double]$CropRadius = 0,
    [double]$CropBelow = [double]::PositiveInfinity,
    [double]$CropAbove = [double]::PositiveInfinity,
    # Polygon "a,b a,b ..." in prepare_object_mesh.py's horizontal frame, on
    # top of the cylinder, to leave out fence and shrubs beside the object.
    [string]$Footprint = "",
    # Close mesh holes up to this radius in model units (COLMAP's scale is
    # arbitrary, so there is no general default); 0 = off.
    [ValidateRange(0, 1000)][double]$FillHoles = 0,
    # Regex of frames SfM registered in the wrong place (a clip of one cabinet
    # inside its twin). Their points leave the crop and their pixels the bake.
    [string]$Exclude = "",
    [ValidateRange(0, 100000000)][int]$TargetFaces = 1000000,
    [ValidateSet(2048, 4096, 8192, 16384)][int]$TextureSize = 16384,
    [ValidateRange(1, 64)][double]$Padding = 4,
    [ValidateRange(1000, 10000)][int]$TextureMaxImageSize = 3840,
    [ValidateSet("frames", "sfm", "dense", "crop", "mesh", "uv", "bake")][string]$Stop = "bake"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Colmap = if ($Colmap) { $Colmap } else { Join-Path $root "export\colmap_pipeline\colmap_bin\bin\colmap.exe" }
$Python = if ($Python) { $Python } else { Join-Path $root ".venv-gsplat311\Scripts\python.exe" }
$vocabTree = Join-Path $root "export\colmap_pipeline\vocab\vocab_tree_faiss_flickr100K_words32K.bin"
$Videos = [System.IO.Path]::GetFullPath($Videos)
$Work = [System.IO.Path]::GetFullPath($Work)
foreach ($item in @(@("Videos", $Videos), @("COLMAP", $Colmap), @("Python", $Python), @("Blender", $BlenderExe))) {
    if (-not (Test-Path -LiteralPath $item[1])) { throw "$($item[0]) not found: $($item[1])" }
}

$images = Join-Path $Work "frames\images"
$database = Join-Path $Work "database.db"
$sparseRoot = Join-Path $Work "sparse"
$dense = Join-Path $Work "dense"
$meshDir = Join-Path $Work "mesh"
$objectCloud = Join-Path $meshDir "object_cloud.ply"
$poisson = Join-Path $meshDir "poisson.ply"
$object = Join-Path $meshDir "object.ply"
$objectUv = Join-Path $meshDir "object_uv.obj"
$textureWs = Join-Path $Work "texture_ws"
$asset = Join-Path $Work "asset_$TextureSize"
$invariant = [System.Globalization.CultureInfo]::InvariantCulture

function Step([string]$Message) {
    Write-Host "`n==== $Message ====" -ForegroundColor Cyan
    Write-Host "     $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor DarkGray
}
function Invoke-Checked([string]$Label, [string]$Exe, [string[]]$Arguments) {
    Step $Label
    Write-Host "$Exe $($Arguments -join ' ')" -ForegroundColor DarkGray
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Label failed with exit code $LASTEXITCODE" }
}
function Skip([string]$Label, [string]$PathValue) {
    Write-Host "$Label`: REUSED $PathValue" -ForegroundColor Yellow
}
function Finish-If([string]$Stage) {
    if ($Stop -eq $Stage) {
        Write-Host "`nStopped after '$Stage' as requested." -ForegroundColor Yellow
        exit 0
    }
}
function Format-Invariant([double]$Value) { $Value.ToString("R", $invariant) }

# ---- frames ---------------------------------------------------------------
if (Test-Path (Join-Path $Work "frames\extraction_summary.json")) { Skip "frames" $images }
else {
    Invoke-Checked "frames ($TargetFps fps, sharpest per interval)" $Python @(
        "-I", (Join-Path $root "export\colmap_pipeline\extract_video_frames_for_colmap.py"),
        "--source-dir", $Videos, "--output-dir", $images,
        "--target-fps", (Format-Invariant $TargetFps), "--threads", "8"
    )
}
Finish-If "frames"

# ---- sfm ------------------------------------------------------------------
$models = @(Get-ChildItem $sparseRoot -Directory -ErrorAction SilentlyContinue |
    Where-Object { Test-Path (Join-Path $_.FullName "images.bin") })
if ($models) { Skip "sfm" $sparseRoot }
else {
    New-Item -ItemType Directory -Force $sparseRoot | Out-Null
    if (Test-Path $database) { throw "A database without a model exists: $database. Remove it to restart SfM." }
    # Every frame comes from the same phone lens and video mode, so one shared
    # camera is far better constrained than one per video.
    Invoke-Checked "sfm 1/4 feature_extractor" $Colmap @(
        "feature_extractor", "--database_path", $database, "--image_path", $images,
        "--ImageReader.single_camera", "1", "--ImageReader.camera_model", $CameraModel,
        "--FeatureExtraction.use_gpu", "1"
    )
    # Neighbouring frames match sequentially; loop detection and the vocab-tree
    # pass link the separate videos, which share no frame order.
    Invoke-Checked "sfm 2/4 sequential_matcher" $Colmap @(
        "sequential_matcher", "--database_path", $database,
        "--SequentialMatching.overlap", $OverlapFrames,
        "--SequentialMatching.quadratic_overlap", "1",
        "--SequentialMatching.loop_detection", "1",
        "--SequentialMatching.loop_detection_period", "5",
        "--SequentialMatching.vocab_tree_path", $vocabTree,
        "--FeatureMatching.use_gpu", "1"
    )
    if ($VocabImages -gt 0) {
        Invoke-Checked "sfm 3/4 vocab_tree_matcher" $Colmap @(
            "vocab_tree_matcher", "--database_path", $database,
            "--VocabTreeMatching.num_images", $VocabImages,
            "--VocabTreeMatching.vocab_tree_path", $vocabTree,
            "--FeatureMatching.use_gpu", "1"
        )
    }
    Invoke-Checked "sfm 4/4 mapper" $Colmap @(
        "mapper", "--database_path", $database, "--image_path", $images,
        "--output_path", $sparseRoot,
        "--Mapper.ba_global_ignore_redundant_points3D", "1"
    )
    $models = @(Get-ChildItem $sparseRoot -Directory |
        Where-Object { Test-Path (Join-Path $_.FullName "images.bin") })
    if (-not $models) { throw "mapper produced no model under $sparseRoot" }
}
# The mapper writes one directory per connected component; keep the largest.
$best = $models | Sort-Object { (Get-Item (Join-Path $_.FullName "images.bin")).Length } -Descending |
    Select-Object -First 1
$sparse = $best.FullName
$frameCount = @(Get-ChildItem $images -File).Count
Write-Host "Models: $($models.Count). Largest: $sparse ($frameCount frames extracted)" -ForegroundColor Green
& $Colmap model_analyzer --path $sparse
Finish-If "sfm"

# ---- dense ----------------------------------------------------------------
$fused = Join-Path $dense "fused.ply"
if (Test-Path $fused) { Skip "dense" $fused }
else {
    if (-not (Test-Path (Join-Path $dense "stereo\patch-match.cfg"))) {
        Invoke-Checked "dense 1/3 image_undistorter (max $DenseMaxImageSize px)" $Colmap @(
            "image_undistorter", "--image_path", $images, "--input_path", $sparse,
            "--output_path", $dense, "--output_type", "COLMAP",
            "--max_image_size", $DenseMaxImageSize
        )
    }
    # Thinned references need sources that are references too, or the
    # geometric pass reads depth maps that were never computed and crashes.
    Invoke-Checked "dense thin references (stride $DenseStride, $DenseMinViews views per cell, $DenseSourceImages sources)" $Python @(
        "-I", (Join-Path $root "asset_pipeline\select_dense_sources.py"),
        "--workspace", $dense, "--stride", $DenseStride, "--num-sources", $DenseSourceImages,
        "--min-views", $DenseMinViews, "--min-gain", $DenseMinGain
    )
    # COLMAP skips depth maps that already exist, so a rerun resumes here.
    Invoke-Checked "dense 2/3 patch_match_stereo" $Colmap @(
        "patch_match_stereo", "--workspace_path", $dense, "--workspace_format", "COLMAP",
        "--PatchMatchStereo.geom_consistency", "1",
        "--PatchMatchStereo.cache_size", $CacheSize
    )
    Invoke-Checked "dense 3/3 stereo_fusion" $Colmap @(
        "stereo_fusion", "--workspace_path", $dense, "--workspace_format", "COLMAP",
        "--input_type", "geometric", "--output_path", $fused,
        "--StereoFusion.cache_size", $CacheSize
    )
}
Invoke-Checked "dense report" $Python @(
    "-I", (Join-Path $root "asset_pipeline\prepare_object_mesh.py"),
    "--input", $fused, "--sparse", $sparse, "--report"
)
Finish-If "dense"

$cylinderArgs = @("--sparse", $sparse, "--radius", (Format-Invariant $CropRadius))
if (-not [double]::IsInfinity($CropBelow)) { $cylinderArgs += @("--below", (Format-Invariant $CropBelow)) }
if (-not [double]::IsInfinity($CropAbove)) { $cylinderArgs += @("--above", (Format-Invariant $CropAbove)) }
# "=" form: argparse would read a leading "-4.0,..." as an option.
if ($Footprint) { $cylinderArgs += @("--footprint=$Footprint") }
$excludeArgs = if ($Exclude) { @("--exclude=$Exclude") } else { @() }

# ---- crop -----------------------------------------------------------------
if (Test-Path $objectCloud) { Skip "crop" $objectCloud }
else {
    New-Item -ItemType Directory -Force $meshDir | Out-Null
    Invoke-Checked "crop fused cloud" $Python (@(
        "-I", (Join-Path $root "asset_pipeline\prepare_object_mesh.py"),
        "--input", $fused, "--output", $objectCloud
    ) + $cylinderArgs + $excludeArgs)
}
Finish-If "crop"

# ---- mesh -----------------------------------------------------------------
if (Test-Path $poisson) { Skip "mesh" $poisson }
else {
    Invoke-Checked "mesh poisson_mesher (depth $PoissonDepth, trim $PoissonTrim)" $Colmap @(
        "poisson_mesher", "--input_path", $objectCloud, "--output_path", $poisson,
        "--PoissonMeshing.depth", $PoissonDepth,
        "--PoissonMeshing.trim", (Format-Invariant $PoissonTrim)
    )
}
if (Test-Path $object) { Skip "mesh cleanup" $object }
else {
    # The same cylinder again, because Poisson extrapolates past the cloud,
    # then the distance cull and removal of small disconnected pieces.
    Invoke-Checked "mesh cleanup (gap $MaxGap)" $Python (@(
        "-I", (Join-Path $root "asset_pipeline\prepare_object_mesh.py"),
        "--input", $poisson, "--output", $object,
        "--cloud", $objectCloud, "--max-gap", (Format-Invariant $MaxGap),
        "--fill-holes", (Format-Invariant $FillHoles)
    ) + $cylinderArgs)
}
Finish-If "mesh"

# ---- uv -------------------------------------------------------------------
if (Test-Path $objectUv) { Skip "uv" $objectUv }
else {
    Invoke-Checked "uv (Blender, $TargetFaces faces, ${TextureSize}px atlas)" $BlenderExe @(
        "--background", "--factory-startup",
        "--python", (Join-Path $root "asset_pipeline\blender_uv_unwrap.py"), "--",
        "--input", $object, "--output", $objectUv,
        "--texture-size", $TextureSize, "--padding", (Format-Invariant $Padding),
        "--target-faces", $TargetFaces
    )
}
Finish-If "uv"

# ---- bake -----------------------------------------------------------------
if (Test-Path (Join-Path $textureWs "sparse\images.bin")) { Skip "texture undistort" $textureWs }
else {
    # Dense MVS ran on reduced images; the texture gets the full-resolution
    # frames, undistorted to PINHOLE so projection needs no lens model.
    Invoke-Checked "bake 1/2 image_undistorter (max $TextureMaxImageSize px)" $Colmap @(
        "image_undistorter", "--image_path", $images, "--input_path", $sparse,
        "--output_path", $textureWs, "--output_type", "COLMAP",
        "--max_image_size", $TextureMaxImageSize
    )
}
if (Test-Path (Join-Path $asset "bake_summary.json")) { Skip "bake" $asset }
else {
    Invoke-Checked "bake 2/2 bake_photo_atlas ($TextureSize px)" $Python (@(
        "-I", (Join-Path $root "asset_pipeline\bake_photo_atlas.py"),
        "--mesh", $objectUv, "--dense", $textureWs, "--output-dir", $asset,
        "--texture-size", $TextureSize, "--mvs", $dense
    ) + $excludeArgs)
}
Write-Host "`nAsset: $asset" -ForegroundColor Green
