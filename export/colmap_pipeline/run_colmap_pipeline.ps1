<#
  run_colmap_pipeline.ps1  -  images -> COLMAP SfM + dense MVS -> fused.ply
  ------------------------------------------------------------------------
  Usage (from this folder):
    powershell -File run_colmap_pipeline.ps1 -Images "C:\path\to\images" -Out "C:\path\to\workspace"

  Optional:
    -Colmap        path to colmap.exe          (default: .\colmap_bin\bin\colmap.exe)
    -MaxImageSize  dense undistort size in px   (default 1280; 1600/1920 = denser+slower)
    -MinNumPixels  fusion filter, lower=denser  (default 2; COLMAP default is 5)
    -CameraModel   COLMAP camera model          (default SIMPLE_RADIAL)

  Needs: NVIDIA GPU + CUDA. Output cloud -> <Out>\dense\fused.ply
#>
param(
  [Parameter(Mandatory=$true)][string]$Images,
  [Parameter(Mandatory=$true)][string]$Out,
  [string]$Colmap = "$PSScriptRoot\colmap_bin\bin\colmap.exe",
  [int]$MaxImageSize = 1280,
  [int]$MinNumPixels = 2,
  [string]$CameraModel = "SIMPLE_RADIAL"
)
$ErrorActionPreference = "Stop"
$db    = "$Out\database.db"
$sparse= "$Out\sparse"
$dense = "$Out\dense"
New-Item -ItemType Directory -Force $Out,$sparse | Out-Null
function Step($m){ Write-Host "`n==== $m ====" -ForegroundColor Cyan }

Step "1/6 feature_extractor (GPU SIFT)"
& $Colmap feature_extractor --database_path $db --image_path $Images `
    --ImageReader.single_camera 1 --ImageReader.camera_model $CameraModel `
    --FeatureExtraction.use_gpu 1

Step "2/6 exhaustive_matcher (all pairs -> loop closure)"
& $Colmap exhaustive_matcher --database_path $db --FeatureMatching.use_gpu 1

Step "3/6 mapper (SfM + global bundle adjustment)"
& $Colmap mapper --database_path $db --image_path $Images --output_path $sparse

# pick the model with the most registered images (largest images.bin)
$best = Get-ChildItem $sparse -Directory |
        Sort-Object { (Get-Item "$($_.FullName)\images.bin" -EA SilentlyContinue).Length } -Descending |
        Select-Object -First 1
if (-not $best) { throw "mapper produced no model" }
Write-Host "Using model: $($best.Name)" -ForegroundColor Green
$model = $best.FullName

Step "4/6 image_undistorter (max $MaxImageSize px)"
& $Colmap image_undistorter --image_path $Images --input_path $model `
    --output_path $dense --output_type COLMAP --max_image_size $MaxImageSize

Step "5/6 patch_match_stereo (geometric consistency)"
& $Colmap patch_match_stereo --workspace_path $dense --workspace_format COLMAP `
    --PatchMatchStereo.geom_consistency 1 --PatchMatchStereo.cache_size 8

Step "6/6 stereo_fusion (MinNumPixels=$MinNumPixels -> fused.ply)"
& $Colmap stereo_fusion --workspace_path $dense --workspace_format COLMAP `
    --input_type geometric --output_path "$dense\fused.ply" `
    --StereoFusion.min_num_pixels $MinNumPixels --StereoFusion.max_reproj_error 3 `
    --StereoFusion.max_depth_error 0.02 --StereoFusion.max_normal_error 25

# export sparse model to TXT for inspection
& $Colmap model_converter --input_path $model --output_path $model --output_type TXT | Out-Null
Write-Host "`nDONE -> $dense\fused.ply" -ForegroundColor Green
