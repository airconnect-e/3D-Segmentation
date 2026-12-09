# 3D Road Reconstruction and Segmentation

## Read this first (human and AI hand-off)

This repository is building a **road-condition 3D workflow**:

```text
road images -> COLMAP poses/sparse model -> dense point cloud / Gaussian Splatting
            -> 2D segmentation masks -> multi-view 3D labels
            -> tiled polygon mesh -> clean/remesh/decimate -> UV
            -> BaseColor/Normal/AO/Roughness/Metallic -> OBJ/GLB/BLEND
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
Both adapters write the same class-ID mask contract documented in
`segmentation/README.md`. Exact sparse-track fusion is therefore available
now; dense fusion still requires retained COLMAP depth maps for per-view
provenance.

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
- `fused.ply` with 45,806,396 points when the local dense cloud is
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
| `depth/` | Depth Anything 3 depth prior, aligned to COLMAP sparse tracks | `depth/README.md` |
| `gaussian_splatting/` | Quality-oriented gsplat training on RTX PRO 4000 24GB | `gaussian_splatting/README.md` |
| `segmentation/` | Streaming preparation for current/future road point clouds | `segmentation/README.md` |
| `export/colmap_pipeline/` | COLMAP pipeline, pose viewer, and animation/video tools | `export/colmap_pipeline/README.md` |
| `asset_pipeline/` | Surface extraction, tiled cleanup, UV and PBR texture baking | `asset_pipeline/README.md` |
| `road_2d/` | The walked road from above: orthophoto with cracks, zoomable top view with a ruler, map page (ready to open in `road_2d/web/`) | `road_2d/README.md` |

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

### AI depth prior (Depth Anything 3 + COLMAP sparse alignment)

A monocular network predicts depth only up to an unknown per-image affine
transform, so the raw maps are aligned against the exact sparse observations
COLMAP recorded for each image before they are used. The fit is scored on
observations held out of it: **held-out median depth error 0.78%** on this scene
with `DA3-GIANT-1.1`. The aligned maps then feed gsplat's depth loss densely,
raising supervision from 4,765 to 24,765 depth samples per image.

```powershell
powershell -ExecutionPolicy Bypass -File .\depth\run_depth_prior.ps1 `
  -ProcessRes 1036 -Trainer 2dgs -MaxSteps 30000 -ExtractMesh
```

`-Trainer 2dgs` trains surface-aligned 2D Gaussians and `-ExtractMesh` fuses
their rendered depth into a watertight triangle mesh, written in COLMAP world
coordinates so it feeds the existing tiling and photo-texturing stages. Use
`-Trainer 3dgs` instead when the deliverable is a Gaussian scene, not a mesh.

Requires a separate `.venv-depth` because Depth Anything 3 pins `numpy<2`, and a
one-time gsplat rebuild for the 2DGS CUDA kernels:

```powershell
powershell -ExecutionPolicy Bypass -File .\gaussian_splatting\build_gsplat_modules.ps1
```

`depth/README.md` has the setup, the measured comparison of presets, working
resolutions and extrinsic conventions, the two gsplat bugs this needed fixed,
and the resolution ceiling of TSDF meshing versus the existing per-tile Poisson.

### Prepare a large cloud for future 3D segmentation

```powershell
powershell -ExecutionPolicy Bypass -File .\segmentation\prepare_segmentation.ps1 `
  -Cloud $env:DENSE_PLY -OutputDir .\data\segmentation_cache
```

The segmentation utilities support binary PLY now and LAS/LAZ/COPC LAZ for
future road-scale clouds. They use streaming/chunked processing and stable
`uint64` point IDs; do not load a 100M+ point cloud into one array.

### Fuse 2D class masks to exact sparse 3D labels

After normalising and validating a mask set, use the observation tracks in the
COLMAP sparse model. This emits a labelled sparse PLY with a deterministic
multi-view vote per point:

```powershell
python .\segmentation\fuse_sparse_masks.py `
  --model "$env:SCENE_DIR\sparse\0" `
  --masks .\model_output\masks `
  --output .\runs\segmentation\sparse_segmented.ply
```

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

## Polygon asset, UV, and PBR workflow

The completed 15-tile HD mesh can be cleaned, UV-unwrapped, texture-baked, and
exported with one resumable command. It reuses existing COLMAP, Gaussian, and
mesh results rather than rerunning expensive stages:

```powershell
powershell -ExecutionPolicy Bypass -File .\asset_pipeline\run_asset_workflow.ps1 `
  -SurfaceSource DenseCloud `
  -BakeTextures `
  -PhotoTexture `
  -LabelMap `
  -TextureSize 4096 `
  -TargetFacesPerTile 1000000
```

`-PhotoTexture` builds BaseColor by projecting the original 992 photographs
onto the surface through the COLMAP poses. That is the high-resolution path:
the photos carry 913 million colour samples against the mesh's 23.3 million
vertices. Without it, BaseColor is a vertex-colour bake whose detail is capped
by vertex density and whose defect areas are flat class colours.

`-LabelMap` writes the crack/joint/patching classes to a separate `Label.png`,
so the semantic overlay no longer has to overwrite photographic texture.

**4K per tile already out-resolves the source images by about 1.45x on this
capture; 8K and 16K add file size, not detail.** Raise the texture size only
after recapturing at a higher image resolution. See `asset_pipeline/README.md`
for the measurements, the UV-atlas fill setting that used to discard 97% of
each texture, and the Gaussian-to-surface route.

## Repository hygiene

- `data/`, `runs/`, local dependencies, PLYs, videos, render frames, and
  screenshots are ignored. They must not be committed accidentally.
- Keep code, small configuration, README files, and reproducible scripts in
  Git.
- Generated screenshots (`ScreenCapture_*`, `ScreenCamera_*`) are disposable.
- If a dataset is on another drive, reference it through a parameter or an
  environment variable; do not hard-code a user-specific absolute path.
