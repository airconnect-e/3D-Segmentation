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

The script creates `.venv-gsplat311`, installs the CUDA 12.8 PyTorch build,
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

## One object from phone video

For a capture already through `asset_pipeline/run_object_photo_asset.ps1`
(the cabinet capture in `data/box_capture`), train on its undistorted frames
and lay the result over the textured mesh:

```powershell
# images/ links to the undistorted 4K frames; images_2/ holds them at half size.
# --exclude is the mesh run's -Exclude: frames SfM placed in the wrong cabinet.
# --dense adds depth_prior/ (MVS depth maps) and dense_init/ (the fused cloud).
.venv-gsplat311\Scripts\python.exe -I gaussian_splatting\prepare_object_scene.py `
  --undistorted data\box_capture\texture_ws --output data\box_capture\gs_scene_clean --factor 2 `
  --dense data\box_capture\dense `
  "--exclude=^(v07_|v08_|v09_VID_20261027_131848_0000(5[6-9]|6[0-6]|7[89]|8[0-5])_)"

# Pass absolute paths: the script changes into the gsplat directory.
$r = (Get-Location).Path
$env:GSPLAT_DEPTH_PRIOR_DIR = "$r\data\box_capture\gs_scene_clean\depth_prior"
& .\gaussian_splatting\train_rtxpro4000.ps1 -Scene "$r\data\box_capture\gs_scene_clean" `
  -Name box_cabinets_gs_depth_f2 -DataFactor 2 -MaxSteps 30000 -CheckpointEvery 5000 -Strategy default `
  -DenseInitDir "$r\data\box_capture\gs_scene_clean\dense_init" -DenseInitMaxPoints 2000000 -InitScale 1.0 `
  -VenvDir "$r\.venv-gsplat311" -GsplatDir "$r\third_party\gsplat" -RunsDir "$r\runs" `
  -ExtraArgs @('--post-processing', 'bilateral_grid', '--depth-loss', '--depth-lambda', '0.05',
               '--strategy.absgrad', '--strategy.grow-grad2d', '0.0008')

# Whole scene, and the cabinets alone, in the mesh's Y-up export frame.
.venv-gsplat311\Scripts\python.exe -I gaussian_splatting\export_gaussians.py `
  --ply runs\box_cabinets_gs_depth_f2\ply\point_cloud_29999.ply --scene data\box_capture\gs_scene_clean `
  --bake-summary data\box_capture\asset_16384\bake_summary.json `
  --output runs\box_cabinets_gs_depth_f2\scene_yup.ply
.venv-gsplat311\Scripts\python.exe -I gaussian_splatting\export_gaussians.py `
  --ply runs\box_cabinets_gs_depth_f2\ply\point_cloud_29999.ply --scene data\box_capture\gs_scene_clean `
  --crop-json data\box_capture\mesh\object_cloud.json `
  --bake-summary data\box_capture\asset_16384\bake_summary.json `
  --output runs\box_cabinets_gs_depth_f2\cabinets_yup.ply
```

| Run | Frames | Gaussians | Val PSNR / SSIM / LPIPS | 42 frames held out of all |
|---|---:|---:|---|---:|
| `box_cabinets_gs` | 965 | 5.6M | 17.5 dB / 0.71 / 0.44 | 20.6 dB |
| `box_cabinets_gs_clean` | 778 | 7.7M | 20.2 dB / 0.79 / 0.29 | 23.4 dB |
| `box_cabinets_gs_depth_f2` | 778 | 7.0M | 20.2 dB / 0.80 / 0.26 | 23.8 dB |
| `box_cabinets_gs_depth_f1` | 778 | 7.3M | 20.1 dB / 0.79 / 0.33 at 4K | 23.8 dB |
| `box_cabinets_gs_more_f2` | 1,559 | 6.4M | held out, see below | 24.4 dB |
| `box_cabinet_b_gs_f2` | 1,299 | 7.1M | held out, see below | 25.3 dB on the 19 not of cabinet A |
| `box_cabinets_ab_gs_f2` | 1,551 | 7.1M | held out, see below | not scored |

The validation sets differ between the first run and the others (every 8th
frame of each), so the last column compares the frames no run trained on: the
clean run is better than the first on 38 of 42 and in the median of every
clip. On the 19 of those 42 that are not cabinet A close-ups, the depth-prior
and more-frames runs score 23.4 and 24.1 dB; the cabinet-B run has no cabinet
A close-ups and scores 12.0 on the other 23. The runs took 86, 94, 96 min,
4 h 24 min, 3 h 23 min and 3 h 22 min on the RTX PRO 4000 (the second shared
it with a texture bake). The depth-prior export is 1.7 GB for the scene and
1.3 GB (5.60M Gaussians) for the cabinets; the more-frames export is 1.5 GB
and 1.2 GB (5.00M), made with `--scene
C:\3D-segmentation-data\box_capture\more\gs_scene`; the cabinet-B export is
1.7 GB and 1.2 GB (5.26M), made with `--scene ...\more\gs_scene_B`; the AB
export is 1.6 GB and 1.3 GB (5.84M), made with `--scene ...\more\gs_scene_AB`,
and 1.1 GB (4.92M) with the floaters cut. On 2026-11-02 everything but the
AB run's final checkpoint, PLY and exports was deleted to free space: the
earlier runs, the MVS workspace, the extracted frames and the scenes. A rebuild
starts again from `data/box_capture/raw`.

- **Default densification, not MCMC.** MCMC collapsed on this capture: by step
  10,000 all 3M Gaussians were near-transparent, median 222 units from a scene
  about 5 across, and every view rendered flat grey (training loss stuck near
  0.2, the loss of a grey image). MCMC jitters low-opacity Gaussians by their
  own covariance times `lr * noise_lr`; once they had grown to a median scale
  of 0.34, that was tens of units per step. The default strategy reached loss
  0.097 by step 3,000 on the same data. The rasterizer itself checks out:
  autograd agrees with finite differences for means, quats, scales, opacity
  and colour. The MCMC road run `runs/road_scene_3class_5m` also ended at
  16.1 dB validation PSNR (SSIM 0.32), so check renders, not just the loss
  curve, before trusting a run.
- **Leave out misregistered frames.** The first run used every frame and
  rendered grey sheets and doubled rack fronts inside the cabinets. Rendering
  each training frame back from it (`psnr` after a per-image colour fit)
  pointed at clips v07 and v08, at 13.8 and 16.0 dB median against 20-26 for
  the rest, and two runs of v09 whose cameras jump 3.5-4 units between
  neighbouring frames. The v09 runs are misregistered. v07 and v08 are not:
  they lose to the other cabinet's close-ups, which SfM registered in the same
  place (see "Two cabinets" below). A splat
  cannot fit two different photos of one place, so it spreads semi-transparent
  Gaussians in front of the cameras instead.
- **Depth prior and dense init against haze.** The clean run still drew milky
  veils wherever the photos alone left depth open: a frame looking up past the
  cabinet into the sky rendered as flat white (11.7 dB), leaves near the lens
  as a green fog, and from viewpoints between the camera paths a dark blob hid
  half the second cabinet. `--dense` gives the trainer two things from the MVS
  run. First, each frame's geometric depth map (601 of the 778 frames have one;
  they match the sparse points to 0.2% median) goes to `--depth-loss` through
  `depth/depth_prior.py`, 40,000 samples per image per step. Second, training
  starts from 2M fused points as flat discs along their normals. AbsGS
  (`--strategy.absgrad`, `grow-grad2d 0.0008`) splits the large blurred
  Gaussians that signed gradients cancel out on. Depth weight 0.05 put the
  depth term near 10% of the loss at the start; gsplat's 0.01 default is sized
  for a few hundred sparse points per frame. On the val photos the gain is
  modest: 21.2 to 21.6 dB after a per-frame colour fit, LPIPS 0.29 to 0.25,
  better LPIPS on 75 of 98 frames. Away from the photos it is large: that sky
  frame is 19.3 dB, and the blob between the cabinets is gone. A fence a hand's
  width from the lens got worse (22.7 to 20.0 dB). The three changes were
  tested together, not one at a time.
- **Full resolution does not add detail here.** `box_cabinets_gs_depth_f1` is
  the same command at `-DataFactor 1` (3834x2157). Scored against the 4K val
  photos after a colour fit, it is 21.3 dB against 21.0 for the half-size run
  (better on 84 of 98), with the same LPIPS (0.324). 1:1 crops of breaker
  labels and patch cords look the same, and some label text is less legible.
  Both renders are softer than the photos, so training resolution is not what
  limits detail. It took 2.8 times as long and peaked at 12.6 GB.
- **More frames fill thin coverage; they do not sharpen dense coverage.**
  `box_cabinets_gs_more_f2` adds 781 frames from a 6 fps re-extraction (the
  sharpest of every 5 frames, which reproduces each 3 fps frame exactly). They
  were registered into the 778-frame model with its poses and intrinsics fixed
  (`colmap mapper --input_path ... --Mapper.fix_existing_frames 1`), so the
  depth prior and dense init carry over unchanged. v07, v08, v15 and v09's
  misregistered runs stay out. The `--exclude` pattern for those v09 runs
  matches sequence numbers, so it also dropped 10 good new v09 frames. The 98
  old val frames and the 185 new frames beside them are left out of training
  (`--test-every 100000`), which leaves 1,267. The run used 60,000 steps, the
  same ~47 epochs as 30,000 on 680 frames. Both runs were scored on poses from
  the joint COLMAP model, mapped into each run's own normalisation. On the 98
  old val frames after a colour fit, PSNR goes from 21.6 to 22.0 dB (better on
  76), SSIM from 0.805 to 0.807 and LPIPS from 0.254 to 0.252. On all 283
  held-out frames PSNR goes from 21.7 to 22.1 dB, and on the 42 frames no run
  trained on it is better on 36. 1:1 crops of breaker labels and patch cords
  look the same (`data/box_capture/previews/8_gaussian_more_frames_cabinet.jpg`).
  The gain is in thinly covered spots: v09 frame 77, beside a dropped run,
  rendered as a blank grey wall before and now shows the cables (13.3 to
  16.5 dB). The blurry cabinet interior had another cause, below.
- **Two cabinets, each with its own close-ups: build them one at a time.**
  The cabinets carry identical DCDU-12B and Huawei units. Cabinet B has
  Emerson rectifiers above its DCDU and B5 batteries below; cabinet A has an
  empty compartment with an oval vent there. v07 and v08 are close-ups of B;
  v02, v03, v04 and v12 are close-ups of A, and SfM registered them onto B
  through the shared units and identical stickers (false matches 0.67 units
  apart). The two sets share 20 sparse points. Every earlier splat had to fit
  both cabinets in one place, kept A (more frames) and rendered v07/v08 at
  13 dB. Their poses were right: re-registered at 6 fps against 227 frames of
  cabinet B alone (`mapper --Mapper.fix_existing_frames 1`), they land a
  median 0.0015 units from the old poses. `box_cabinet_b_gs_f2` drops A's four
  clips (602 frames) and adds 342 v07/v08 frames, 67 of them held out: 1,058
  training frames, 60,000 steps, dense init without A's frames, depth maps
  only for v07/v08 frames that moved under 0.003 units and 0.1 degrees. At the
  poses of the 67 held-out v07/v08 frames, against `box_cabinets_gs_more_f2`:
  PSNR 13.3 to 24.2 dB, SSIM 0.58 to 0.87, LPIPS 0.73 to 0.26, better on all
  67. Held-out frames of the other clips improve too: 174 frames, 21.4 to
  22.1 dB (better on 144), LPIPS 0.252 to 0.214 (better on 168). In 1:1 crops
  the battery, rectifier and DCDU labels are legible where the old run showed
  A's empty compartment (`data/box_capture/previews/9_gaussian_cabinet_b_closeups.jpg`,
  photo | more frames | cabinet B). Cabinet A came next.
- **Cabinet A moved to its own place: one splat with both.** A's four clips
  are consistent among themselves, so one rigid transform moves them. PnP of
  v02 frames against the far-view sparse points inside A gave a start (27 of
  39 inliers, scale 0.90, not trusted on its own). ICP from it, of the fused
  MVS points only A's clips saw onto the far-view fused points near A, found
  a scale-1 transform that all 16 perturbed starts converged to (fitness 0.24).
  `box_cabinets_ab_gs_f2` is cabinet B's scene plus the 602 moved A frames:
  their images, poses and A-only sparse points, the A-only fused points in the
  dense init, and their depth maps unchanged, since a rigid move keeps
  camera-frame depth. That is 1,551 training frames, with 350 held out (109 of
  them A). On the 109 held-out A frames, each run at its own poses, PSNR goes
  from 23.1 to 24.2 dB, SSIM from 0.842 to 0.852 and LPIPS from 0.248 to 0.239
  against `box_cabinets_gs_more_f2`. That run drew A in B's place, consistent
  with those clips' old poses, so the scores understate the change. The renders
  show it: A's interior, a smear from far views alone, now shows labels and
  patch cords. Cabinet B holds against `box_cabinet_b_gs_f2`: v07/v08 holdout
  24.2 to 24.1 dB, other clips 22.1 to 22.0. The run took 3 h 45 min, counting
  a reboot at step 11,900 (resumed from 9,999).
- **Floaters, for viewing.** The cabinets export of the AB run still showed
  leaves hanging in front of B, a pink haze in front of A, a hedge and sky
  behind, and white fuzz round the cabinets' outlines. `cabinets_clean_yup.ply`
  keeps 4.92M of 5.84M Gaussians. The cuts are made in the cabinets' own axes,
  at yaw 67.5° in the export frame.
  - It clears the empty space in front of, between, behind and above the
    cabinets, and keeps the stands, the ground and both open doors.
  - Outside the two cabinets and their doors it drops green, yellowed and
    sky-blue Gaussians. Inside the cabinets green and blue are wiring, and the
    stainless doors mirror the blue sky.
  - It drops the Gaussians most training views see through. A view counts one
    when the Gaussian's centre lies in front of 0.85 times the nearest
    expected depth within 2 pixels of it, in quarter-size renders of the full
    scene. A Gaussian goes after at least 3 such views that are also more
    than half of the views seeing it.
  - It drops Gaussians whose centre lands on sky in 2 or more photos, since a
    sky pixel's ray met nothing. The sky masks come from Depth Anything 3:
    `DA3NESTED-GIANT-LARGE-1.1`'s metric branch scores sky but the nested
    model does not return it, so the scratch script keeps it by wrapping
    `_handle_sky_regions`. The masks are 504x280, shrunk by a pixel at the
    outlines. 347 of the 1,901 photos show sky. This fixed the white fuzz,
    which was sky seen past the cabinets' edges and drawn just outside them.
    It looked solid to the depth vote and only stood out once the backdrop
    went dark.
  - A's door is mirror-like stainless. The splat draws its reflections as
    Gaussians behind the door, and without them the door's own half-clear
    Gaussians show the backdrop through and the door turns blotchy. An
    earlier cut removed them and ruined the door; the first tour video,
    `15_gaussian_two_cabinets_ab_tour.mp4`, has that fault. Gaussians behind
    the door are kept when the line from some v01 camera, the clip that faced
    the door, crosses the door. The tour shows each one only in frames where
    the door covers it, as a mirror would.
  - Views far from every photo still show haze. Tour 15 was shot from 1-2
    units farther back and higher than any photo, and flew into A through
    empty space at a height no photo was taken from. The tour
    `data/box_capture/previews/16_gaussian_two_cabinets_ab_tour_clean.mp4`
    (50 s, no cuts) keeps the camera near the photos:
    - wide shots and pans at photo height;
    - the approach to A through v01's standpoint, pausing on the door;
    - A's close-ups craned bottom-up from v02, backing out past v02.

    Light fuzz remains on B's door, folded back between the cabinets, which
    the photos only saw edge-on.
- **Resume after a crash.** This machine rebooted (bugcheck 0x20001,
  HYPERVISOR_ERROR) 14,300 steps into the first run. `-Resume
  runs\<name>\ckpts\ckpt_<step>_rank0.pt` with the original arguments continues
  in the same run directory (`--resume` in `simple_trainer.py`): splats,
  bilateral grids and learning-rate schedules come back, Adam moments restart
  from zero because gsplat does not checkpoint them. Use `-CheckpointEvery 5000`
  so a crash costs less.
- **Undistorted input.** `texture_ws` is COLMAP's PINHOLE undistortion of the
  OPENCV model, so gsplat does no per-image remap.
- **Bilateral grid.** The phone re-exposed between dark cabinet interiors and
  sunlit metal (per-frame gains 0.84 to 1.34 in the mesh bake). A per-image
  bilateral grid absorbs that during training, so the splat's own colours are
  not averaged over exposures. The exported PLY is unaffected by it.
- **Export frame.** gsplat trains in a space rotated onto the principal axes of
  the sparse points, where up points nowhere in particular. `export_gaussians.py`
  undoes that and applies the mesh's export transform: centres and scales take
  the similarity, quaternions its rotation, and the degree 1-3 SH coefficients
  a per-band rotation solved on gsplat's own basis.

## Many short clips, one splat each

`clips_to_splats.ps1` turns every video in a folder into its own splat. It
extracts the sharpest frame of every 1/6 s, runs SfM with
`run_colmap_video_pipeline.ps1 -SfmOnly`, undistorts the largest model to
1920 px, and trains 20,000 steps with the default strategy, AbsGS and the
bilateral grid. Each stage skips what already exists, and training resumes
from the last checkpoint, so after a reboot the same command carries on.
`render_clip_tour.py` makes a 22 s landscape video of a splat. The camera
makes one full orbit of the spot the phone kept aiming at, at the phone's
median distance from it, looking 50° down; the phones were held at about
38°. The orbit starts from the photo that looks most squarely at that spot.

```powershell
.\gaussian_splatting\clips_to_splats.ps1 -Clips C:\3D-segmentation-data\road_crack\raw -Work C:\3D-segmentation-data\road_crack
.venv-gsplat311\Scripts\python.exe -I gaussian_splatting\render_clip_tour.py `
  --scene C:\3D-segmentation-data\road_crack\151605\scene `
  --ply runs\road_crack_151605\ply\point_cloud_19999.ply --output data\road_crack\videos\hole_1_151605.mp4 --label "Hole 1"
```

Eight 4K phone clips of cracked concrete road (2026-11-02), 14-23 s each plus
one of 85 s. Every frame of every clip registered, with mean reprojection
errors of 1.01-1.11 px. Validation uses every 8th frame, with no colour fit.

| Clip | Frames | PSNR | SSIM | LPIPS | Gaussians |
|---|---:|---:|---:|---:|---:|
| 151605 | 132 | 20.92 | 0.811 | 0.211 | 5.74M |
| 151720 | 104 | 20.49 | 0.774 | 0.233 | 6.05M |
| 151928 | 132 | 20.65 | 0.719 | 0.271 | 6.52M |
| 152216 | 140 | 20.24 | 0.770 | 0.253 | 6.84M |
| 152251 | 121 | 19.92 | 0.708 | 0.320 | 6.48M |
| 152326 | 87 | 19.49 | 0.743 | 0.252 | 5.95M |
| 152410 | 513 | 20.13 | 0.638 | 0.398 | 8.36M |
| 152618 | 93 | 19.96 | 0.759 | 0.256 | 6.51M |

- **The long clip stops densifying at step 10,000 (`-RefineStopIter 10000`).**
  It crossed 9M Gaussians at step 10,500, and the machine rebooted there twice
  with bugcheck 0x20001 (HYPERVISOR_ERROR, VBS on). The crash came between the
  "duplicated" and "pruned" lines of that refine step. The cabinets' AB run
  died the same way at step 11,900. Steady VRAM was only 13.4 GB at 8.36M
  Gaussians, so the trigger is the densify/prune step, not a full card. The
  capped run is the softest of the eight: it covers several times the road
  with the same number of steps.
- **Orbit steeper than the phone was held.** Only clips 3, 5, 7 and 8 went
  all the way round their crack; the others leave 90-150° unfilmed. At 50°
  down, the unfilmed side shows mostly road surface, which renders cleanly from
  above (a straight-down test kept its colour, with degree-3 SH matching degree
  0), rather than the curbs and plants beyond.
- **Clip 7 walks along the road, so it gets a loop, not a circle.** Its aim
  points cover a strip 10 phone heights long and 1.4 wide. A circle round the
  densest spot showed one patch of it. Framing the whole strip at once meant
  standing 11 phone heights off, where the cracks vanish and roadside floaters
  fill the frame. `--area all --back 2 --pitch 55 --orbit-seconds 30` instead
  runs a stadium-shaped loop down one side of the strip and back up the other.
  It looks at the nearest stretch from twice the phone's viewing distance (3×
  gets wider but brings in more floaters).
- **Clip 7 again, with a depth prior: `road_crack_152410_v2`.** The capped run
  showed haze and floaters in the loop wherever it passed views the phone took
  few photos from.
  - Depth Anything 3 depth maps were made with `depth\run_depth_prior.ps1
    -SkipTraining`. All 513 aligned to the sparse points, with a held-out
    median error of 0.75%.
  - `run_ai_depth.py` used to give 513 frames in windows of 8 a last window of
    one view, and DA3's pose alignment fails on one view. A short last window
    now reaches back for context.
  - Training used `--depth-loss` with weight 0.05 for 40,000 steps.
    `grow-grad2d` 0.001 and densification stopping at step 12,000 slowed the
    growth. It ended at 9.58M Gaussians without a reboot. The depth loss
    spiked into the hundreds for the first ~600 steps, then held near 0.07–0.14.
  - Validation went from 20.13 to 19.43 dB PSNR, SSIM from 0.638 to 0.642,
    and LPIPS from 0.398 to 0.376. Those views are where the phone was; the
    gain is away from them. Rendered at the same loop frames, v2 drops the
    haze and floating streaks v1 had on the sparsely filmed side, and the
    cracks there are sharp.
  - `clean_floaters.py` removes Gaussians most training views see through (a
    centre in front of 0.85 times the rendered depth near its pixel). That was
    5.8% of v1 but only 0.3% of v2: the depth prior keeps most floaters from
    forming. The video uses `runs/road_crack_152410_v2/clean_39999.ply`.
- **The other seven clips, with the same depth prior (`clips_to_splats.ps1
  -DepthPrior`, runs `road_crack_<clip>_v2`).** These are 20,000 steps each,
  with densification stopping at 15,000; none passed 7M Gaussians.
  - Validation matched v1: PSNR is 0.01-0.12 dB lower and SSIM/LPIPS are within
    0.005 (152618: 19.90 / 0.762 / 0.251 against 19.96 / 0.759 / 0.256).
  - As with clip 7, those views lie on the phone's path. These seven have not
    yet been compared side by side away from it.
  - Each run keeps a checkpoint and a PLY every 2,500 steps, about 20 GB for
    20,000 steps and 62 GB for clip 7's 40,000. The last run filled D: at step
    17,500. It resumed once clip 7's non-final ones moved to
    `C:\3D-segmentation-data\road_crack\run_intermediates`.

## Continue to a polygon/PBR asset

A Gaussian PLY is a render representation, not a polygon mesh. After training,
continue with `asset_pipeline/run_asset_workflow.ps1`. The recommended road
geometry source is the oriented COLMAP dense cloud; a Gaussian surface route
is also supported by inferring normals from each Gaussian's smallest scale
axis:

```powershell
powershell -ExecutionPolicy Bypass -File .\asset_pipeline\run_asset_workflow.ps1 `
  -SurfaceSource Gaussian `
  -GaussianPly .\runs\my_scene\ply\point_cloud_59999.ply `
  -MeshRoot .\runs\my_scene_mesh_tiles `
  -AssetRoot .\runs\my_scene_pbr `
  -BakeTextures `
  -TextureSize 4096
```

See `asset_pipeline/README.md` for mesh cleanup, UV, texture-source accuracy,
and 4K/8K/16K memory guidance.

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
