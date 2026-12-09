# AI depth prior for Gaussian Splatting

```text
images + COLMAP sparse/0
   |
   |  1. Depth Anything 3, windowed, conditioned on COLMAP poses   (.venv-depth)
   v
raw depth maps + per-pixel confidence
   |
   |  2. per-camera scale and shift, solved on COLMAP sparse tracks (.venv-gsplat311)
   v
metric depth maps in COLMAP world units
   |
   |  3. dense depth loss during training                          (.venv-gsplat311)
   v
Gaussian scene with sharper edges and flatter road surfaces
   |
   |  4. TSDF fusion of rendered 2DGS depth + marching cubes      (.venv-gsplat311)
   v
watertight triangle mesh in COLMAP world coordinates
```

One command runs all four:

```powershell
powershell -ExecutionPolicy Bypass -File .\depth\run_depth_prior.ps1 `
  -Model da3-giant -ProcessRes 1036 -Trainer 3dgs -MaxSteps 30000
```

Add `-SkipTraining` to build and score the prior without training, which is the
right way to inspect a new scene first.

## Why two environments

Depth Anything 3 pins `numpy<2`; the training and meshing environment needs
NumPy 2. Installing DA3 into `.venv-gsplat311` silently downgraded NumPy for the
whole project, so inference lives in its own `.venv-depth` and the stages
communicate only through files.

```powershell
python -m venv .venv-depth
.\.venv-depth\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
.\.venv-depth\Scripts\python.exe -m pip install --no-deps depth-anything-3
.\.venv-depth\Scripts\python.exe -m pip install safetensors huggingface-hub omegaconf einops addict matplotlib `
    "moviepy==1.0.3" opencv-python imageio plyfile typer requests trimesh pycolmap evo "numpy<2"
```

## Stage 2 is the load-bearing stage

A monocular network predicts depth only up to an unknown per-image affine
transform, so its raw output cannot be compared with COLMAP at all. COLMAP's
`points3D.bin` records the exact pixel in every image that observed each sparse
point, and those observations are the only exact depth ground truth here.

Two details decide whether the fit is meaningful:

**Fit in the network's own space.** Depth Anything models of the V2 family emit
affine-invariant *inverse* depth, where the correct model is `1/z = scale * raw
+ shift`. DA3 emits depth directly, so the fit is `z = scale * raw + shift`.
`--raw-kind` selects the space and defaults to what the inference manifest
recorded. Fitting a disparity output in depth space bends the far field badly.

**Score on held-out points.** A two-parameter least-squares fit will always look
good on the points it was fitted to. Each image is fitted with RANSAC plus
Huber-weighted refinement on 70% of its observations and scored on the other
30%. `alignment_report.json` carries the per-image scale, shift, inlier count
and held-out error, and images that fail the thresholds are excluded from the
prior rather than quietly degrading it.

Per-image alignment really is needed. Even with COLMAP poses supplied, the
fitted scale had a relative IQR of about 20% across images at `da3-large`; one
global factor would not have worked.

## Measurements on this scene

32 frames, 992-image road capture at 1280x719, scored as held-out median
absolute relative depth error against COLMAP sparse observations.

### Extrinsics convention: the easiest thing to get silently wrong

| extrinsics passed to DA3 | p50 | p90 | accepted |
|---|---:|---:|---:|
| **world-to-camera (OpenCV)** | **0.92%** | 1.17% | 32/32 |
| none, network solves its own geometry | 1.01% | 1.16% | 32/32 |
| world-to-camera, OpenGL axes | 2.43% | 3.82% | 31/32 |
| camera-to-world (OpenCV) | 2.89% | 4.52% | 30/32 |
| camera-to-world (OpenGL axes) | 2.89% | 4.52% | 30/32 |

The two camera-to-world rows are identical to four decimals, which means the
network rejected those poses and fell back to its own estimate. DA3 wants
**world-to-camera**, which is what COLMAP already stores, and passing it the
other way costs three times the error while appearing to work. `--pose-convention`
keeps all four available so the choice stays measurable.

Camera conditioning done right beats no conditioning, but only slightly on this
scene (0.92% vs 1.01%). Its real value is cross-view consistency, which this
metric does not measure.

### Preset

| preset | p50 | p90 | max | 32 frames | weights |
|---|---:|---:|---:|---:|---|
| da3-base | 1.22% | 1.75% | 2.00% | 19 s | |
| da3-large | 0.92% | 1.17% | 1.28% | 11 s | differs from 1.1 |
| DA3-LARGE-1.1 | 1.11% | 1.30% | 1.42% | 28 s | differs from da3-large |
| **DA3-GIANT-1.1** (default) | **0.78%** | **0.92%** | **1.05%** | 18 s | identical to DA3-GIANT |
| da3-giant | 0.78% | 0.92% | 1.05% | 18 s | identical to 1.1 |

`DA3-GIANT-1.1` scores identically to `da3-giant` because the two repos ship
**byte-identical weights** — same 5,422,814,644 bytes, same SHA256
`1e47a083...`. For GIANT, "1.1" is a repo label, not a different model, so the
default names the 1.1 repo explicitly and nothing changes.

`DA3-LARGE-1.1` is a genuinely different file from `DA3-LARGE` (different
SHA256), and on this scene it is **worse**: 1.11% against 0.92%. Newer is not
automatically better, which is why this table exists. GIANT beats both anyway.

Full 992 frames at GIANT takes roughly 10 minutes.

### Working resolution

| `--process-res` | p50 | p90 | depth map size |
|---|---:|---:|---|
| 504 (upstream default) | 0.89% | 1.28% | 504x280 |
| 756 | 0.78% | 0.92% | 756x420 |
| **1036** | **0.75%** | 0.98% | **1036x588** |

Read this table carefully. Accuracy saturates past 756, because the metric
scores depth at sparse feature points and those sit on texture, not on edges.
Edge sharpness is not measured here and keeps improving with map size, so 1036
is the default: it is close to the 1280x719 native width and gives 1.9x the
pixels of 756 at equal accuracy.

## Stage 3: how the prior reaches the trainer

gsplat's `--depth-loss` already supervises rendered depth at a supplied set of
pixels, and is normally handed the few hundred COLMAP sparse points visible in
the frame. The prior appends samples from the aligned maps to that same set, so
the loss itself is untouched:

| supervision per image | depth samples |
|---|---:|
| COLMAP sparse points only | 4,765 |
| with the prior at 20,000 samples | 24,765 |

`third_party/gsplat` is an untracked clone, so the change is kept as a
reversible patch rather than an edit nobody can review:

```powershell
python gaussian_splatting\patch_gsplat_depth_prior.py --apply    # or --status, --revert
```

The prior itself touches `examples/datasets/colmap.py` only, and both
`simple_trainer.py` and `simple_trainer_2dgs.py` pick it up unchanged because
both build the same `Dataset`. The same patcher also carries the contiguity fix
described further down. Configuration is by environment variable, which `run_depth_prior.ps1`
sets:

| variable | meaning |
|---|---|
| `GSPLAT_DEPTH_PRIOR_DIR` | alignment output directory; unset disables the prior |
| `GSPLAT_DEPTH_PRIOR_SAMPLES` | samples drawn per image per iteration |
| `GSPLAT_DEPTH_PRIOR_MIN_CONF` | drop samples below this network confidence |
| `GSPLAT_DEPTH_PRIOR_KEEP_SPARSE` | `0` to supervise on AI depth alone |
| `GSPLAT_DEPTH_PRIOR_SEED` | fix the sampling RNG |

Two conversions are applied automatically and would ruin the prior if missed:
the trainer normalises world space, so aligned depths are multiplied by the
similarity scale of the parser transform (0.2548 on this scene); and samples are
mapped from the network's map resolution into whatever resolution `--data-factor`
actually loaded.

## Stage 4: mesh extraction

gsplat trains 2D Gaussians and renders their depth but ships no mesh export, so
`gaussian_splatting/mesh_from_2dgs.py` closes the loop: render every training
view's depth, fuse it into a truncated signed distance field on the GPU, and run
marching cubes. Output is written in **COLMAP world coordinates**, so it drops
straight into the existing tiling, cropping and photo-texturing stages.

```powershell
powershell -ExecutionPolicy Bypass -File .\depth
un_depth_prior.ps1 `
  -Model da3-giant -Trainer 2dgs -MaxSteps 30000 -ExtractMesh -MeshTargetGrid 768
```

2D Gaussians are surface elements, so their rendered depth lands on the surface
instead of inside a blob of volume, and fusing many views averages out per-view
noise. Mesh bounds come from the **COLMAP sparse points**, not from the rendered
depth: an undertrained checkpoint reports depths far outside the scene, which
would inflate the grid and coarsen the voxel size for everything. An early test
saw bounds stretch to +40 units on a scene 11 units wide before this changed.

### The resolution ceiling, stated plainly

A dense TSDF grid cannot match the existing per-tile Poisson mesh on this scene:

| approach | cell / voxel size | note |
|---|---:|---|
| Existing Poisson per tile, depth 11 | 0.0015 u | matched to dense point spacing |
| TSDF whole scene, `-MeshTargetGrid 768` | 0.0134 u | 9x coarser |
| TSDF whole scene, `-MeshTargetGrid 384` | 0.0267 u | 8.2M voxels |

Reaching 0.0015 u across the whole 10.3-unit scene would need roughly
6900 x 1400 x 4600 voxels, about 4.4e11 — impossible densely. Even one tile of
the current 4x4 grid needs about 3.8e9, above the 1.2e9 guard. Meshing at that
resolution means `--bounds` over an 8x8 grid, which lands near 9.5e8 per tile.

So choose by what you need: TSDF-from-2DGS for a watertight, smooth surface with
sharp edges at moderate resolution; the existing per-tile Poisson for maximum
raw detail. `--bounds XMIN XMAX YMIN YMAX ZMIN ZMAX` runs one tile at a time
against the tile boxes in `runs/road_mesh_tiles_hd/tiles.json`.

## Two gsplat bugs this pipeline had to fix

Both are carried as reversible patches by
`gaussian_splatting/patch_gsplat_depth_prior.py`, alongside the dataset change.

**2DGS was never compiled.** `rasterization_2dgs` failed at runtime with
`'_OpNamespace' 'gsplat' object has no attribute 'rasterization_2dgs'`. The
sources were all present; the earlier build of this clone simply set
`BUILD_2DGS=0` to save time, and gsplat's module flags are winner-takes-all:
setting any `BUILD_*` to 1 builds **only** the ones set to 1. Fixed by
rebuilding:

```powershell
powershell -ExecutionPolicy Bypass -File .\gaussian_splatting\build_gsplat_modules.ps1
powershell -ExecutionPolicy Bypass -File .\gaussian_splatting\build_gsplat_modules.ps1 -Verify
```

**2DGS backward rejected strided gradients.** With `--depth-loss` on, training
died in the backward pass with `RuntimeError: grad.depths must be contiguous`.
The trainer slices the depth channel out of the render, so its gradient arrives
strided, and the three 2DGS autograd classes hand incoming gradients straight to
their CUDA op. The fix normalises tensor arguments in the single place every op
call passes through, rather than in each class. It cannot change a result: those
kernels require contiguous input regardless, and it copies only where the
alternative was a crash.

## Files

| File | Purpose |
|---|---|
| `run_ai_depth.py` | Stage 1. DA3 inference, windowed and pose-conditioned. |
| `align_depth_to_sparse.py` | Stage 2. Robust per-camera scale and shift, with held-out scoring. |
| `depth_prior.py` | Stage 3. Samples aligned maps for the trainer. |
| `depth_io.py` | Shared `.npz` storage and manifest schema. |
| `run_depth_prior.ps1` | Orchestrates all four stages. |
| `../gaussian_splatting/mesh_from_2dgs.py` | Stage 4. TSDF fusion and marching cubes. |
| `../gaussian_splatting/build_gsplat_modules.ps1` | Rebuild gsplat with the 2DGS kernels. |
| `../gaussian_splatting/patch_gsplat_depth_prior.py` | Reversible gsplat patches (prior + contiguity). |
