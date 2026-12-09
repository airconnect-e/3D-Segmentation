# 3D segmentation preparation

These utilities prepare the current COLMAP capture and dense cloud for a
segmentation model that is still training.  They do not download or invoke a
model, so they are safe to run now.

## What is ready now

1. `prepare_cloud_index.py` scans `data/fused_dense.ply` and writes a compact
   per-point spatial-tile index.  Later fusion can load one tile at a time
   instead of attempting to keep all 45.9 million points and labels in VRAM.
2. `validate_mask_set.py` validates the masks produced by the image
   segmentation model against the COLMAP image set before a long 3D fusion
   run.
3. `export_labeled_ply.py` writes the final labelled cloud once fusion has
   produced one class ID per original dense-cloud point.
4. `fuse_sparse_masks.py` performs exact multi-view voting on the COLMAP
   sparse cloud now. It uses the observation tracks stored in `images.bin`;
   this is the provenance-preserving option while dense depth-map provenance
   is unavailable.

## Prepare the dense cloud now

```powershell
powershell -ExecutionPolicy Bypass -File .\segmentation\prepare_segmentation.ps1
```

This reads the 1.24 GB point cloud and writes `data/segmentation_cache/`.
It does not modify the original PLY.  The generated `point_tiles.u32` is about
184 MB because it stores one `uint32` tile ID for every point.

## Expected masks when the model is ready

Put one class-ID PNG per input image in a directory, using the same stem:

```
data/scenes/images/frame_000000.png
model_output/masks/frame_000000.png
```

Each mask must have exactly the source image resolution.  Pixel value is the
class ID (`0` is normally unlabelled/background).  Grayscale PNG masks are
preferred; 16-bit PNG is supported for more than 255 classes.

## Model adapters: YOLO11m-seg and Mask2Former

The fusion stage consumes the class-ID PNG contract above, independent of the
model that created it. The included adapters normalise the two selected models.

### YOLO11m-seg — instance segmentation

Run Ultralytics prediction with `save_txt=True`, then convert its polygon
labels. The adapter writes both a semantic class map and a per-image instance
map. Instance IDs are local to a frame; later 3D fusion will associate them
across views with geometry rather than trusting a 2D ID.

```powershell
python .\segmentation\normalize_yolo11_seg.py `
  --images .\data\scenes\images `
  --labels .\runs\yolo11m-seg\predict\labels `
  --semantic-output .\runs\yolo11m-seg\masks\semantic `
  --instance-output .\runs\yolo11m-seg\masks\instances
```

The default `--class-offset 1` reserves class ID `0` for background, because
YOLO class IDs normally start at zero.

Run a trained checkpoint over the COLMAP image set before normalising it:

```powershell
python .\segmentation\run_yolo11_seg.py `
  --weights .\runs\yolo11m-seg\weights\best.pt `
  --images .\data\scenes\images `
  --output .\runs\yolo11m-seg\predict `
  --device 0
```

### Mask2Former — semantic or panoptic segmentation

Export a raw class-ID map for every image as PNG, or export raw logits / class
IDs as `.npy`. The adapter converts logits to `argmax` class IDs and writes
standard PNG masks:

```powershell
python .\segmentation\normalize_mask2former.py `
  --images .\data\scenes\images `
  --predictions .\runs\mask2former\semantic_raw `
  --output .\runs\mask2former\masks
```

For Mask2Former panoptic output, use its semantic class map here and retain
segment metadata for the later 3D instance-association step. Do not pass a
coloured visualization PNG as a class map.

Validate the model output before fusion:

```powershell
python .\segmentation\validate_mask_set.py `
  --images .\data\scenes\images `
  --masks .\model_output\masks
```

## Fuse masks to the exact sparse COLMAP cloud

This is model-independent because both normalisers emit the common class-ID
PNG contract. Background pixels are ignored by default, so a crack/joint vote
is not erased just because the point has background observations in other
views. The output includes the winning class and its vote count.

```powershell
python .\segmentation\fuse_sparse_masks.py `
  --model .\data\scenes\sparse\0 `
  --masks .\model_output\masks `
  --output .\runs\segmentation\sparse_segmented.ply `
  --summary .\runs\segmentation\sparse_fusion_summary.json
```

The sparse fusion is exact with respect to COLMAP's source-image tracks. A
dense PLY cannot offer the same provenance after stereo fusion; retain COLMAP
`stereo/depth_maps/` when dense, per-view label back-projection is required.

## Final export contract

The later multi-view fusion stage writes `point_labels.npy`, a one-dimensional
NumPy array with exactly 45,932,441 class IDs in the original
`fused_dense.ply` point order.  Export it with a class-color map:

```powershell
python .\segmentation\export_labeled_ply.py `
  --input .\data\fused_dense.ply `
  --labels .\runs\segmentation\point_labels.npy `
  --palette .\runs\segmentation\palette.json `
  --output .\runs\segmentation\fused_dense_segmented.ply
```

`palette.json` maps class IDs to RGB values, for example:

```json
{"0": [50, 50, 50], "1": [230, 80, 80], "2": [80, 180, 90]}
```

Dense fusion remains a separate geometry task: it must use retained COLMAP
depth maps (or another explicit dense visibility source), camera poses, and
the tile index to vote masks without inventing a source camera for a fused PLY
point. It is not model-specific: both included normalisers already produce
the required class-ID mask contract.

## Road-scale point clouds

The preparation step is streaming: it never loads the full cloud into memory
or GPU memory.  It supports the current binary `PLY` input and future `LAS`,
`LAZ`, and `COPC LAZ` inputs.  A `uint64` point ID is the stable identity for
every label, so the same pipeline handles clouds far beyond 100 million points.

For a long road, keep the source in COPC LAZ when possible, use a 1--2 metre
tile size, and process one chunk/tile plus a small spatial halo at a time.  The
generated manifest records every chunk's point-ID range and bounds, allowing a
future fusion worker to skip camera views and tiles that do not overlap.

Example for a future road cloud:

```powershell
powershell -ExecutionPolicy Bypass -File .\segmentation\prepare_segmentation.ps1 `
  -Cloud D:\road\survey.copc.laz `
  -OutputDir D:\road\segmentation_cache `
  -TileSize 2.0
```

Do not merge a road into one in-memory array during fusion.  Labels remain
disk-backed and are written in the original `uint64` point-ID order; final PLY
or LAZ export can then stream through the source once.
