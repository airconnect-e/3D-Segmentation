# Gaussian Splatting for RTX PRO 4000

This is the GPU-friendly path for this project:

```
images -> COLMAP sparse model -> gsplat training -> Gaussian PLY + renders
```

It deliberately does **not** use ArtiFixer.  ArtiFixer's 14B diffusion model
does not fit in the 24 GB VRAM of an RTX PRO 4000.  This workflow uses
[gsplat](https://github.com/nerfstudio-project/gsplat), which can initialize
directly from the sparse COLMAP points and trains a standard 3D Gaussian
Splatting scene within that VRAM budget.

## Target machine

- NVIDIA RTX PRO 4000 Blackwell (24 GB VRAM)
- Current NVIDIA driver
- CUDA Toolkit **12.8 or newer** (the full toolkit, including `nvcc`)
- Visual Studio 2022 Build Tools with **Desktop development with C++**
- Python 3.10 or 3.11 and Git

CUDA 12.8 is intentional: it is the first CUDA toolkit that supports the
Blackwell compute capabilities.  Do not use the CUDA 12.4 setup script from
the 3DGRUT fork for this target.

## Install once

Run this from the repository root in a Developer PowerShell for Visual Studio:

```powershell
powershell -ExecutionPolicy Bypass -File .\gaussian_splatting\setup_gsplat.ps1
```

The script creates `.venv-gsplat`, installs the CUDA 12.8 PyTorch build,
clones gsplat into `third_party/gsplat`, and installs the trainer's Python
dependencies.  CUDA extensions are compiled on their first use, so the first
training command can take a few minutes before progress appears.

## Use the supplied scene archive

The included `export/scenes.zip` contains a COLMAP scene.  Extract it once:

```powershell
powershell -ExecutionPolicy Bypass -File .\gaussian_splatting\prepare_scene.ps1 `
  -Archive .\export\scenes.zip -Destination .\data
```

The command prints the directory to pass as `-Scene`; it must contain both
`images/` and `sparse/0/`.

## Train

```powershell
powershell -ExecutionPolicy Bypass -File .\gaussian_splatting\train_rtxpro4000.ps1 `
  -Scene .\data\scenes -Name my_scene
```

The default is the **quality** profile: full-resolution training
(`-DataFactor 1`), MCMC densification up to 2 million Gaussians, and 60,000
steps.  It takes longer but preserves the detail in the 1280x719 COLMAP
images.  If a particularly large scene runs out of memory, retry with
`-DataFactor 2`; higher values mean lower training resolution.

Results are written to `runs/<name>/`:

- `ply/point_cloud_59999.ply` — final Gaussian Splatting asset
- `ckpts/ckpt_59999_rank0.pt` — resume/evaluation checkpoint
- `stats/` and `renders/` — quality metrics and validation renders

## Input data contract

`-Scene` is a COLMAP workspace containing:

```
scene/
  images/
  sparse/0/
    cameras.bin
    images.bin
    points3D.bin
```

The existing `export/colmap_pipeline/run_colmap_pipeline.ps1` produces this
layout from a folder of photographs.  For reliable splats, capture a still
scene with high overlap, diffuse lighting, and no moving people, screens, or
reflections.

## Why this instead of ArtiFixer

ArtiFixer is an enhancement/distillation model on top of a Gaussian
reconstruction, not a small Gaussian renderer.  Its checkpoint is 67.6 GB.
gsplat uses the same useful part for this hardware class: COLMAP-initialized,
CUDA-accelerated Gaussian Splatting with a portable PLY output.
