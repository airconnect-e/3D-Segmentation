param(
    [ValidateRange(8, 14)]
    [int]$Depth = 11,
    [double]$Trim = 10
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$outputDir = Join-Path $projectRoot "runs\road_mesh_poisson_45m"
$logPath = Join-Path $projectRoot "runs\mesh_poisson_45m.log"
$colmap = Join-Path $projectRoot "export\colmap_pipeline\colmap_bin\bin\colmap.exe"
$python = Join-Path $projectRoot ".venv-gsplat311\Scripts\python.exe"
$sourceCloud = Join-Path $projectRoot "data\scenes\dense_visibility\fused.ply"
$denseInit = Join-Path $projectRoot "data\gsplat_dense_init_5m"
$meshInput = Join-Path $outputDir "oriented_points_11m.ply"
$mesh = Join-Path $outputDir "road_mesh_rgb.ply"
$labeledMesh = Join-Path $outputDir "road_mesh_rgb_segmented.ply"
$obj = Join-Path $outputDir "road_mesh_rgb_segmented.obj"
$summary = Join-Path $outputDir "road_mesh_summary.json"

New-Item -ItemType Directory -Force $outputDir | Out-Null

function Write-ProgressLog {
    param([string]$Message)
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $Message"
    $line | Tee-Object -FilePath $logPath -Append
}

if (-not (Test-Path $meshInput)) {
    Write-ProgressLog "Sampling 11,451,599 evenly distributed oriented points from the 45,806,396-point cloud"
    & $python (Join-Path $projectRoot "segmentation\sample_oriented_ply.py") `
        --source $sourceCloud `
        --output $meshInput `
        --stride 4 `
        --chunk-size 1000000 2>&1 | Tee-Object -FilePath $logPath -Append
    if ($LASTEXITCODE -ne 0) {
        throw "Dense cloud sampling failed with exit code $LASTEXITCODE"
    }
}

Write-ProgressLog "Starting COLMAP Poisson mesh from 11,451,599 oriented RGB points (depth=$Depth, trim=$Trim)"
& $colmap poisson_mesher `
    --input_path $meshInput `
    --output_path $mesh `
    --PoissonMeshing.depth $Depth `
    --PoissonMeshing.trim $Trim `
    --PoissonMeshing.num_threads -1 2>&1 | Tee-Object -FilePath $logPath -Append
if ($LASTEXITCODE -ne 0) {
    throw "COLMAP poisson_mesher failed with exit code $LASTEXITCODE"
}
Write-ProgressLog "Poisson mesh complete: $mesh"

Write-ProgressLog "Transferring crack/joint/patching labels and exporting OBJ"
& $python (Join-Path $projectRoot "segmentation\export_labeled_mesh_obj.py") `
    --mesh $mesh `
    --dense-init-dir $denseInit `
    --labeled-ply $labeledMesh `
    --obj $obj `
    --summary $summary `
    --chunk-size 250000 `
    --workers -1 2>&1 | Tee-Object -FilePath $logPath -Append
if ($LASTEXITCODE -ne 0) {
    throw "Mesh labeling/OBJ export failed with exit code $LASTEXITCODE"
}
Write-ProgressLog "DONE: $obj"
