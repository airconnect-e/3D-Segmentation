# 3D Road Reconstruction and Segmentation

## Read this first (human and AI hand-off)

This repository is building a **road-condition 3D workflow**:

```text
road images -> COLMAP poses/sparse model -> dense point cloud / Gaussian Splatting
            -> 2D segmentation masks -> future multi-view 3D labels
```

The target classes are:

| ID | Class |
|---:|---|
| 0 | background / unlabelled |
| 1 | crack |
| 2 | joint |
| 3 | patching |

The image segmentation model is still being trained. The pending choice is
**Mask2Former** (preferred for thin crack regions) versus **YOLO11m-seg**.
Do not make model-dependent 3D fusion assumptions until its output format is
available; the mask contract is documented in `segmentation/README.md`.

## Machine-local data: never assume `D:\AI\...`

All large data, environments, vendor clones, and renders are intentionally
ignored by Git. On another machine, these paths can be anywhere. Set paths for
the current shell before running commands:

```powershell
$env:PROJECT_ROOT = "D:\path\to\3D-Segmentation"
$env:SCENE_DIR = "D:\path\to\scenes"              # contains images/ and sparse/0/
$env:DENSE_PLY = "D:\path\to\fused_dense.ply"      # optional dense cloud
Set-Location $env:PROJECT_ROOT
```

The common local layout is only a convenience, not a requirement:

```text
data/
  scenes/
    images/                         # source images
    sparse/0/                       # COLMAP cameras/images/points3D model
  fused_dense.ply                   # dense fusion output; optional
runs/                               # local renders, videos, checkpoints
```

Before acting, verify the supplied paths exist. Do not delete, move, or
overwrite a user's image set, sparse model, dense cloud, or render output
unless explicitly asked.

## Current known capture

The current scene has:

- 992 images at 1280x719.
- A working COLMAP sparse model in `sparse/0` with 992 registered camera poses
  and 1,055,967 sparse 3D points.
- `fused_dense.ply` with 45,932,441 points when the local dense cloud is
  available.
- A single PINHOLE camera model (no lens-distortion correction is required for
  the pose animation's reprojection).

`database.db` is **not** needed for Gaussian Splatting, camera visualization,
or re-running dense MVS from the existing sparse model. It is only needed to
redo COLMAP feature extraction/matching/SfM.

GLOMAP is not required: COLMAP already produced a complete pose sequence.

## Important limitation: sparse tracks vs. fused dense PLY

`sparse/0/images.bin` and `points3D.bin` retain the exact relationship between
an input image and each sparse point it observed. This is the only exact
per-camera point provenance currently available.

`fused_dense.ply` is a later fusion result. It contains XYZ, normals, and RGB,
but **does not contain a source-camera ID for each dense point**. A dense video
can use real camera intrinsics/poses, z-buffer visibility, and a local reveal
radius, but it cannot truthfully say that a given dense point was created by
one specific image.

For dense, per-image provenance in the future, rerun only the dense COLMAP
stage from `images/` + `sparse/0/` and retain the resulting
`stereo/depth_maps/` workspace:

```text
image_undistorter -> patch_match_stereo -> stereo_fusion
```

Do not rerun SfM unless the sparse reconstruction itself needs replacement.

## Main components

| Directory | Purpose | Read next |
|---|---|---|
| `gaussian_splatting/` | Quality-oriented gsplat training on RTX PRO 4000 24GB | `gaussian_splatting/README.md` |
| `segmentation/` | Streaming preparation for current/future road point clouds | `segmentation/README.md` |
| `export/colmap_pipeline/` | COLMAP pipeline, pose viewer, and animation/video tools | `export/colmap_pipeline/README.md` |

## Hardware constraints

The intended training/dense-reconstruction machine is **RTX PRO 4000, 24GB
VRAM**. The development machine previously detected by this project has a
GTX 1650 Ti with 4GB VRAM; do not run the 992-image full-resolution COLMAP
dense MVS job there. Use the target 24GB GPU for dense MVS and high-quality
Gaussian Splatting.

ArtiFixer is intentionally not used: its released 14B checkpoint does not fit
in 24GB VRAM. The practical reconstruction path here is COLMAP + gsplat.

## Safe, portable entry points

### Gaussian Splatting (target 24GB GPU)

```powershell
powershell -ExecutionPolicy Bypass -File .\gaussian_splatting\train_rtxpro4000.ps1 `
  -Scene $env:SCENE_DIR -Name road_scene
```

### Prepare a large cloud for future 3D segmentation

```powershell
powershell -ExecutionPolicy Bypass -File .\segmentation\prepare_segmentation.ps1 `
  -Cloud $env:DENSE_PLY -OutputDir .\data\segmentation_cache
```

The segmentation utilities support binary PLY now and LAS/LAZ/COPC LAZ for
future road-scale clouds. They use streaming/chunked processing and stable
`uint64` point IDs; do not load a 100M+ point cloud into one array.

### Exact sparse camera-to-point animation

This uses only source tracks, so it is the correct mode when the requirement
is: show only points actually observed by each COLMAP image.

```powershell
python .\export\colmap_pipeline\animate_colmap_poses.py `
  --model "$env:SCENE_DIR\sparse\0" `
  --max-points 1055967 `
  --render-video .\runs\colmap_exact_sparse.mp4
```

For dense-Ply visualization options and MP4 re-encoding, see
`export/colmap_pipeline/README.md`.

## Repository hygiene

- `data/`, `runs/`, local dependencies, PLYs, videos, render frames, and
  screenshots are ignored. They must not be committed accidentally.
- Keep code, small configuration, README files, and reproducible scripts in
  Git.
- Generated screenshots (`ScreenCapture_*`, `ScreenCamera_*`) are disposable.
- If a dataset is on another drive, reference it through a parameter or an
  environment variable; do not hard-code a user-specific absolute path.
