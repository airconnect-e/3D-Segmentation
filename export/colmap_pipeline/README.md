# COLMAP point-cloud pipeline (portable)

Turn a folder of images into a dense 3D point cloud (`fused.ply`) with COLMAP:
**SfM (poses + sparse) → dense MVS → fused point cloud**, then an optional orbit video.

## What's in here
| item | what it is |
|---|---|
| `colmap_bin/` | **COLMAP 4.1 prebuilt Windows-CUDA binary** (`colmap_bin/bin/colmap.exe`). COLMAP is open-source (BSD), NOT my code — see below. |
| `run_colmap_pipeline.ps1` | my pipeline script: images → `fused.ply` (feature→match→map→undistort→patch_match→fusion) |
| `render_orbit.py` | my render script: `.ply` → orbit flythrough frames (Open3D) |

## Requirements
- Windows + **NVIDIA GPU with CUDA** (the binary is the CUDA build; needs a recent NVIDIA driver).
- For `render_orbit.py`: Python + `pip install open3d numpy`, and `ffmpeg` to make the video.
- (Linux/other OS: don't use `colmap_bin/`; install COLMAP from source/package — the scripts' commands are the same.)

## Usage
```powershell
# 1) images -> dense point cloud
powershell -File run_colmap_pipeline.ps1 -Images "C:\my\images" -Out "C:\my\workspace"
#    result: C:\my\workspace\dense\fused.ply   (+ sparse model in \sparse\<id>\)

# 2) (optional) point cloud -> orbit video
python render_orbit.py "C:\my\workspace\dense\fused.ply" frames
ffmpeg -framerate 30 -i frames\f_%05d.png -c:v libx264 -pix_fmt yuv420p flythrough.mp4
```

### Rebuild dense MVS while retaining exact per-image depth maps

When a sparse model already exists, do not rerun feature extraction, matching,
or SfM just to obtain per-image dense visibility. This entry point rebuilds
only the dense stage and retains `stereo/depth_maps/` for later exact
segmentation back-projection:

```powershell
powershell -ExecutionPolicy Bypass -File .\rerun_dense_from_sparse.ps1 `
  -Images ..\..\data\scenes\images `
  -SparseModel ..\..\data\scenes\sparse\0 `
  -Output ..\..\data\scenes\dense_visibility
```

It never overwrites a non-empty output folder.

### Render dense, exact per-image visibility with segmentation labels

After dense MVS and mask normalisation, render the geometric depth map from
each displayed camera. Each frame contains only dense points supplied by that
camera's MVS depth map; crack/joint/patching are coloured red/green/orange.

```powershell
python .\render_dense_visibility_video.py `
  --model ..\..\data\scenes\dense_visibility\sparse `
  --depth-maps ..\..\data\scenes\dense_visibility\stereo\depth_maps `
  --masks ..\..\runs\yolo11m-seg\masks\semantic `
  --output ..\..\runs\dense_visibility.mp4
```

### View sparse cloud and COLMAP cameras without Blender

```powershell
pip install open3d numpy
python view_colmap_scene.py "..\..\data\scenes\sparse\0"
```

The viewer draws a sampled sparse point cloud, the full red camera trajectory,
and blue camera frustums. It accepts the model directory directly, so use
`sparse\0` for COLMAP 4.x output. Add `--summary` to check the model without
opening a window; use `--camera-stride 1` to draw every camera frame.

### Animate poses and points observed by each camera

This uses the existing COLMAP SfM result, so **GLOMAP is not needed**. It moves
a yellow camera frustum through the pose sequence. Green points are the sparse
3D points whose COLMAP track contains the current image: this is the exact
camera-to-point relationship used by SfM.

```powershell
pip install open3d numpy
python animate_colmap_poses.py --model "..\..\data\scenes\sparse\0" --follow-camera
```

It plays all 992 poses at 12 fps by default. It starts in **fog-of-war** mode:
background points stay hidden until the camera sequence observes them. The
default is source-image RGB; add `--color-mode animation` only when a
false-colour reveal-time palette is useful. `Space`
pauses/plays, `N` advances one camera, `R` restarts the fog, `F` toggles the
viewport following the current camera pose, `I`/`O` zooms the following view
in/out, `C` returns to a bird's-eye view, and `U` flips the top/bottom
direction. Add `--follow-camera` to start in the moving first-person view. Use `--fps 4` for a slower inspection,
`--frame-stride 5` for a quicker overview, or `--show-all-points` to disable
fog-of-war.

`fused_dense.ply` is a later fusion output and does not retain an exact
per-point source-camera ID. The background is therefore the sparse cloud; the
animation does not falsely claim a dense point was created by only one image.

To render true RGB samples from the dense PLY instead, add its path:

```powershell
python animate_colmap_poses.py --model "..\..\data\scenes\sparse\0" --dense-ply "..\..\data\fused_dense.ply" --follow-camera
```

This mode uses the actual PLY colours. Its fog-of-war is a camera-FOV
approximation, because dense fusion has discarded the exact source-camera track
for every dense point. A per-pixel z-buffer (the default `--dense-fog-bin 1`)
opens only the nearest sampled surface at each pixel of the actual COLMAP
camera. It also defaults to a `--dense-fog-radius 1.5` scene-unit limit around
the current camera, so points far ahead do not appear just because the camera
can see them. Set the radius to `0` to use pure FOV visibility, or increase it
for a wider map. The green sparse overlay remains exact.

### Render a smooth MP4 instead of watching live

Install FFmpeg and ensure `ffmpeg` is on `PATH` (or run
`pip install imageio-ffmpeg` for the bundled fallback), then render every
COLMAP pose to PNG and encode a 30-fps H.264 video. Rendering can be slow, but
playback is smooth. Keep the Open3D window open and unobscured while frames are
captured.

```powershell
python animate_colmap_poses.py --model "..\..\data\scenes\sparse\0" --dense-ply "..\..\data\fused_dense.ply" --max-points 2000000 --render-video "..\..\runs\colmap_fog.mp4"
```

The matching `colmap_fog_frames/` directory is kept beside the MP4 so the
video can be re-encoded without rendering again. Use `--render-crf 18`
(default) for high quality, or lower it for a larger, higher-quality file.

If rendering completed but encoding did not, reuse its available PNGs without
loading the point cloud again:

```powershell
python animate_colmap_poses.py --model "..\..\data\scenes\sparse\0" --encode-frames "..\..\runs\colmap_fog_frames" --render-video "..\..\runs\colmap_fog.mp4"
```

## Tuning (density / speed / quality)
- `-MaxImageSize 1280` → raise to `1600`/`1920` for a **denser, sharper** cloud (much slower dense MVS).
- `-MinNumPixels 2` → fusion filter. Lower = denser (noisier); COLMAP default is `5`.
- Big scenes / >~1500 images: exhaustive matching gets slow (O(n²)) — switch to
  `sequential_matcher --SequentialMatching.loop_detection 1` (needs a vocab tree).
- **Loop closes cleanly only if the capture returns to the exact start view** (overlap the first frame at the end).

## Notes on the COLMAP model output (4.x format)
`sparse/<id>/` holds: `cameras.*` (intrinsics), **`frames.*` (camera POSES)**, `images.*`
(2D keypoints + tracks), `points3D.*` (3D points + tracks), `rigs.*`.
NOTE: COLMAP **4.x moved poses to `frames.txt`** (rig/frame model) — older COLMAP kept poses in `images.txt`.

## COLMAP itself (open-source)
- Source & docs: https://github.com/colmap/colmap  (license: new BSD)
- Prebuilt binaries: https://github.com/colmap/colmap/releases  (this bundle = `colmap-x64-windows-cuda.zip`, v4.x)
- To modify COLMAP itself, clone/build from the source repo above — `colmap_bin/` here is just the prebuilt exe.
