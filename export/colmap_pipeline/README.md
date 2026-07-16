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
