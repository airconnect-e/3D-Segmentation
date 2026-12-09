param(
    [ValidateRange(8, 13)]
    [int]$Depth = 11,
    [double]$PointWeight = 4,
    [double]$Trim = 8,
    [string]$TileRoot = "",
    [string]$DenseInitDir = "",
    [string]$ColmapExe = "",
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$tileRoot = if ($TileRoot) { (Resolve-Path $TileRoot).Path } else { Join-Path $root "runs\road_mesh_tiles_hd" }
$metadataPath = Join-Path $tileRoot "tiles.json"
$runLog = Join-Path $tileRoot "full_run.log"
$colmap = if ($ColmapExe) { (Resolve-Path $ColmapExe).Path } else { Join-Path $root "export\colmap_pipeline\colmap_bin\bin\colmap.exe" }
$python = if ($PythonExe) { (Resolve-Path $PythonExe).Path } else { Join-Path $root ".venv-gsplat311\Scripts\python.exe" }
$denseInit = if ($DenseInitDir) { (Resolve-Path $DenseInitDir).Path } else { Join-Path $root "data\gsplat_dense_init_5m" }
foreach ($requiredPath in @($metadataPath, $colmap, $python, $denseInit)) {
    if (-not (Test-Path $requiredPath)) { throw "Required tiled-mesh input not found: $requiredPath" }
}
$metadata = Get-Content $metadataPath -Raw | ConvertFrom-Json
$culture = [System.Globalization.CultureInfo]::InvariantCulture

function Format-Number {
    param([double]$Value)
    return $Value.ToString("R", $culture)
}

function Write-RunLog {
    param([string]$Message)
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $Message"
    $line | Tee-Object -FilePath $runLog -Append
}

function Invoke-CheckedProcess {
    param(
        [string]$FilePath,
        [string[]]$Arguments,
        [string]$Stdout,
        [string]$Stderr
    )
    $process = Start-Process -FilePath $FilePath -ArgumentList $Arguments `
        -Wait -PassThru -NoNewWindow `
        -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr
    if ($process.ExitCode -ne 0) {
        throw "$FilePath failed with exit code $($process.ExitCode). See $Stderr"
    }
}

Write-RunLog "Starting tiled HD meshing: depth=$Depth point_weight=$PointWeight trim=$Trim"
foreach ($tile in $metadata.tiles) {
    if ([int64]$tile.point_count -eq 0) {
        Write-RunLog "Skipping $($tile.id): no points"
        continue
    }
    $tileDir = Join-Path $tileRoot ("tile_" + $tile.id)
    New-Item -ItemType Directory -Force $tileDir | Out-Null
    $pointCloud = Join-Path $tileRoot $tile.point_cloud
    $rawMesh = Join-Path $tileDir "raw_mesh.ply"
    $coreMesh = Join-Path $tileDir "mesh_core_rgb.ply"
    $cropSummary = Join-Path $tileDir "crop_summary.json"
    $labeledMesh = Join-Path $tileDir "mesh_core_segmented.ply"
    $obj = Join-Path $tileDir "mesh_core_segmented.obj"
    $labelSummary = Join-Path $tileDir "label_summary.json"

    if ((Test-Path $obj) -and (Test-Path $labeledMesh) -and (Test-Path $labelSummary)) {
        Write-RunLog "Skipping $($tile.id): final outputs already exist"
        continue
    }

    if (-not (Test-Path $rawMesh)) {
        Write-RunLog "Meshing $($tile.id) from $($tile.point_count) oriented points"
        $poissonArgs = @(
            "poisson_mesher",
            "--input_path", $pointCloud,
            "--output_path", $rawMesh,
            "--PoissonMeshing.depth", [string]$Depth,
            "--PoissonMeshing.point_weight", (Format-Number $PointWeight),
            "--PoissonMeshing.trim", (Format-Number $Trim),
            "--PoissonMeshing.color", "1",
            "--PoissonMeshing.num_threads", "-1"
        )
        Invoke-CheckedProcess $colmap $poissonArgs `
            (Join-Path $tileDir "poisson_stdout.log") `
            (Join-Path $tileDir "poisson_stderr.log")
        if ((Get-Item $rawMesh).Length -eq 0) {
            throw "$($tile.id) produced an empty mesh"
        }
    }

    if (-not ((Test-Path $coreMesh) -and (Test-Path $cropSummary))) {
        Write-RunLog "Cropping overlap for $($tile.id)"
        $cropArgs = @(
            (Join-Path $root "segmentation\crop_triangle_mesh.py"),
            "--input", $rawMesh,
            "--output", $coreMesh,
            "--summary", $cropSummary,
            "--xmin", (Format-Number ([double]$tile.core[0])),
            "--xmax", (Format-Number ([double]$tile.core[1])),
            "--zmin", (Format-Number ([double]$tile.core[2])),
            "--zmax", (Format-Number ([double]$tile.core[3]))
        )
        if ($tile.include_max_x) { $cropArgs += "--include-max-x" }
        if ($tile.include_max_z) { $cropArgs += "--include-max-z" }
        Invoke-CheckedProcess $python $cropArgs `
            (Join-Path $tileDir "crop_stdout.log") `
            (Join-Path $tileDir "crop_stderr.log")
    }

    if (-not ((Test-Path $obj) -and (Test-Path $labeledMesh) -and (Test-Path $labelSummary))) {
        Write-RunLog "Transferring RGB/labels and exporting OBJ for $($tile.id)"
        $labelArgs = @(
            (Join-Path $root "segmentation\export_labeled_mesh_obj.py"),
            "--mesh", $coreMesh,
            "--dense-init-dir", $denseInit,
            "--labeled-ply", $labeledMesh,
            "--obj", $obj,
            "--summary", $labelSummary,
            "--chunk-size", "250000",
            "--workers", "-1"
        )
        Invoke-CheckedProcess $python $labelArgs `
            (Join-Path $tileDir "label_stdout.log") `
            (Join-Path $tileDir "label_stderr.log")
    }
    Write-RunLog "Completed $($tile.id)"
}

$completed = @()
$totalVertices = [int64]0
$totalTriangles = [int64]0
foreach ($tile in $metadata.tiles) {
    $tileDir = Join-Path $tileRoot ("tile_" + $tile.id)
    $summaryPath = Join-Path $tileDir "label_summary.json"
    if (-not (Test-Path $summaryPath)) { continue }
    $summary = Get-Content $summaryPath -Raw | ConvertFrom-Json
    $totalVertices += [int64]$summary.vertices
    $totalTriangles += [int64]$summary.triangles
    $completed += [PSCustomObject]@{
        id = $tile.id
        vertices = [int64]$summary.vertices
        triangles = [int64]$summary.triangles
        obj = (Join-Path $tileDir "mesh_core_segmented.obj")
        ply = (Join-Path $tileDir "mesh_core_segmented.ply")
    }
}
$manifest = [PSCustomObject]@{
    representation = "cropped, aligned polygon-mesh tiles in original COLMAP coordinates"
    depth = $Depth
    point_weight = $PointWeight
    trim = $Trim
    tile_count = $completed.Count
    total_vertices = $totalVertices
    total_triangles = $totalTriangles
    tiles = $completed
}
$manifest | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $tileRoot "mesh_manifest.json") -Encoding UTF8
Write-RunLog "DONE: $($completed.Count) tiles, $totalVertices vertices, $totalTriangles triangles"
