# Surface, UV, texture, and PBR asset workflow

This directory extends the current COLMAP, segmentation, and gsplat pipeline
into a polygon asset that can be used in Blender or another DCC/engine.

```text
COLMAP cameras + sparse model
        |
        +--> COLMAP dense MVS --> oriented RGB cloud (recommended geometry)
        |
        +--> gsplat training --> Gaussian scene PLY
                                  |
                                  +--> smallest-scale Gaussian axes
                                       -> oriented RGB cloud (optional)
        |
        v
overlapping X/Z tiles -> Poisson surface -> crop overlap
        |
        v
RGB + crack/joint/patching labels -> polygon PLY + OBJ tiles
        |
        v
Blender cleanup -> fill small holes -> optional voxel remesh -> decimate
        |
        v
Smart UV -> bake BaseColor / tangent Normal / AO
         -> Roughness / Metallic
        |
        v
OBJ + MTL + GLB + BLEND + 4K/8K/16K texture set
```

## Which surface source to use

`DenseCloud` is the recommended source for this road. COLMAP's fused PLY has
45,806,396 measured points with oriented normals and RGB. It preserves surface
detail more reliably than extracting a surface from generic 3D Gaussians.

`Gaussian` is supported when a dense oriented cloud is unavailable.
`gaussian_to_oriented_ply.py`:

- filters low-opacity Gaussians;
- takes the smallest scale axis as each surface normal;
- orients normals toward the nearest COLMAP camera;
- converts gsplat's normalized coordinates back into COLMAP world space; and
- uses the zero-degree spherical harmonic as view-independent RGB.

Gaussian normals are inferred, not measured. Thin floating splats or
inconsistent Gaussian rotations can therefore produce a poorer Poisson mesh.

## Current scene: reuse the completed HD mesh

The current dense-cloud mesh is already complete at:

```text
runs/road_mesh_tiles_hd/mesh_manifest.json
```

It contains 15 aligned pieces, 23,285,328 vertices, and 46,416,944 triangles.
The master workflow detects and reuses these files; it does not rebuild them.

Preview the actions without writing anything:

```powershell
powershell -ExecutionPolicy Bypass -File .\asset_pipeline\run_asset_workflow.ps1 `
  -SurfaceSource DenseCloud `
  -DryRun
```

Smoke-test cleanup, UV, and baking on the smallest tile:

```powershell
powershell -ExecutionPolicy Bypass -File .\asset_pipeline\run_asset_workflow.ps1 `
  -SurfaceSource DenseCloud `
  -BakeTextures `
  -OnlyTile z02_x01 `
  -TextureSize 1024 `
  -TargetFacesPerTile 10000
```

Run the production 4K asset build sequentially over all tiles:

```powershell
powershell -ExecutionPolicy Bypass -File .\asset_pipeline\run_asset_workflow.ps1 `
  -SurfaceSource DenseCloud `
  -BakeTextures `
  -TextureSize 4096 `
  -TargetFacesPerTile 1000000
```

The workflow is resumable. A tile with a valid `asset_summary.json` is reused.
If a run stops during a tile, the next run renames that incomplete directory to
`tile_<id>.partial.<timestamp>` and restarts only that tile. Blender is started
separately for every tile, so its memory is released before the next
high-resolution tile.

## Gaussian surface route

Use a separate mesh and asset directory. Never reuse a dense-cloud `MeshRoot`
for the Gaussian source:

```powershell
powershell -ExecutionPolicy Bypass -File .\asset_pipeline\run_asset_workflow.ps1 `
  -SurfaceSource Gaussian `
  -GaussianPly .\runs\road_scene_densefixed_5m\ply\point_cloud_19999.ply `
  -MeshRoot .\runs\road_mesh_gaussian_tiles `
  -AssetRoot .\runs\road_asset_gaussian_pbr `
  -BakeTextures `
  -TextureSize 4096
```

For a conventional trained Gaussian scene, start with opacity threshold 0.05.
If memory is limited, set `-MaxGaussianPoints`, but uniform point reduction can
remove thin cracks.

## Cleanup controls

- `-FillHoleSides 32` fills only small boundary loops. It deliberately does
  not close the large outer border of a road tile.
- `-TargetFacesPerTile 1000000` decimates only pieces above the limit.
- `-VoxelSize 0` disables voxel remeshing and preserves the current road
  detail. Enable it only for badly fragmented geometry; voxel remesh changes
  topology and can soften cracks.
- Overlapping point tiles are meshed independently and then cropped by face
  centroid. All outputs remain in the same COLMAP coordinates.

## Texture presets

**4K per tile is already finer than the source photographs. Do not use 8K or
16K on this capture.** Measured on tile `z03_x03` at 4K:

| Quantity | Value |
|---|---:|
| Mesh surface area | 3.4074 u² |
| Texels the UV atlas actually uses | 3,831,635 |
| Texel density | 1,124,509 texels/u² |
| Texel size | 0.00094 u |
| One photo pixel at 1.0 u camera distance | 0.00137 u |

The texel is **1.45x finer than a source pixel**, so the texture is no longer
the limit; the 1280x719 photographs are. An 8K atlas would store the same blur
in four times the space. Raise texture size only after recapturing at a higher
image resolution.

| Preset | Suggested use | Important constraint |
|---|---|---|
| 4K per tile | Default, and the correct choice for this capture | Out-resolves the photos already |
| 8K per tile | Only after a higher-resolution recapture | Run sequentially; large disk usage |
| 16K per tile | Selected hero tile only | Use `-OnlyTile`; several GB RAM per bake |

One 16K atlas for the whole road would waste texels and exceed the practical
memory budget. Per-tile UDIM-style assets preserve much more road detail.

## UV atlas fill: the setting that used to destroy texture resolution

`smart_project` pads **every** island by `island_margin`. A decimated Poisson
road tile produces a very large number of islands, so the old 16 px margin
consumed almost the entire atlas. Measured on tile `z03_x03` at 4K with 300k
faces:

| Angle limit | Island margin | Atlas filled | Usable texels |
|---:|---:|---:|---:|
| 66 deg | 16 px (old default) | **0.67%** | 112,901 |
| 66 deg | 2 px | 16.3% | 2,738,481 |
| 89 deg | 2 px (current default) | **22.8%** | 3,831,635 |
| 89 deg | 1 px | 33.2% | 5,575,864 |

The old defaults threw away 97% of the texture. `unwrap()` now measures the
fill and halves the island margin until it clears `-UvMinFill`, so a tile can
no longer silently collapse. The fill is reported as `uv_fill_fraction` in
`asset_summary.json` — check it.

`-BakeMargin` is clamped to the island margin, because a dilation wider than
the gutter paints over the neighbouring island.

## Detail normal map: relief the geometry never captured

Measured on this scene, fine surface features carry **no resolvable depth**. In
the dense point cloud, distance off the local road plane is:

| | p50 | vs road |
|---|---:|---:|
| crack | 0.00023 u | 1.28x |
| joint | 0.00031 u | 1.72x |
| **plain road (noise floor)** | **0.00018 u** | 1.00x |
| patching | 0.00148 u | **8.2x** |

Cracks and joints sit at the noise floor: they are geometrically flat. This is
not Poisson smoothing them away, because the cloud is flat there too, before any
meshing. One photo pixel covers 0.00137 u on the road and dense points sit
0.00143 u apart, so a few-millimetre crack spans 1-3 pixels, below what
PatchMatch can triangulate. Only patching, at centimetre scale, has real
measured relief.

Baking a normal map from the mesh therefore reproduces that flatness. But a
monocular network infers relief from appearance rather than triangulation, and
measured against the road immediately beside each crack it does see what the
stereo missed:

| high-pass radius | crack | adjacent road | ratio |
|---:|---:|---:|---:|
| 2 px | 0.000360 | 0.000252 | 1.43x |
| 4 px | 0.000552 | 0.000338 | 1.63x |
| **8 px** | 0.000744 | 0.000422 | **1.76x** |
| 12 px | 0.000825 | 0.000471 | 1.75x |

Compare 1.76x against the 1.28x the measured geometry manages. The contrast
peaks near 8 px, which is the default. Note the baseline: comparing crack pixels
with *all* background gives 0.10x and looks like failure, because background
includes foliage and far geometry where any two depth sources disagree. Only the
ring of road right beside each crack is a fair comparison.

### Running it

```powershell
# Once per image set, outside Blender.
.\.venv-gsplat311\Scripts\python.exe asset_pipeline\build_detail_maps.py `
  --aligned-dir runs\depth\depth-anything_DA3-GIANT-1.1_aligned `
  --colmap-depth-dir data\scenes\dense_visibility\stereo\depth_maps `
  --output-dir runs\depth\detail

# Then per tile, as part of the normal bake.
powershell -ExecutionPolicy Bypass -File .\asset_pipeline\run_asset_workflow.ps1 `
  -SurfaceSource DenseCloud -BakeTextures -PhotoTexture `
  -DetailDir runs\depth\detail -TextureSize 4096
```

The residual is the same for every tile, so it is cached once for the whole
image set rather than recomputed in each tile's bake. It needs the aligned AI
depth from `depth/align_depth_to_sparse.py --write-maps` and the retained COLMAP
`stereo/depth_maps`.

The residual is deliberately conservative:

    detail = highpass(aligned AI depth) - highpass(COLMAP geometric depth)

Where both sources agree it is zero and nothing is added. Pixels COLMAP left
empty are zeroed rather than filled, because those holes are mostly sky.

### Two controls that matter

`-DetailStrength 0.5` scales the slope. `-DetailMaxTiltDeg 30` caps the tilt any
single texel may add, and it is not optional: the residual has a long tail, and
unclamped it produced a median tilt of 24 degrees with a 95th percentile of 77,
which reads as violent noise rather than relief. Clamped, the same tile gives a
median of 7.0 degrees with the ceiling at 30. `asset_summary.json` reports
`tilt_deg_p50/p95/max` so the setting stays checkable.

### This relief is inferred, not measured

It is written to its own `Normal_detail.png` and never merged into the geometric
`Normal.png`. Use it for shading, so the surface reads correctly to the eye.
Never report it as a crack depth measurement: the capture cannot resolve that
depth, which is the whole reason this map exists. Recovering real crack depth
needs a closer or higher-resolution capture, not a different algorithm.

## Per-tile output contract

```text
runs/road_asset_pbr/tile_zNN_xNN/
  mesh_textured.obj
  mesh_textured.mtl
  mesh_textured.glb
  asset.blend
  BaseColor.png
  Normal.png
  AO.png
  Roughness.png
  Metallic.png
  Normal_detail.png        # only with -DetailDir; inferred relief, not measured
  asset_summary.json
  blender_stdout.log
  blender_stderr.log
```

`asset_manifest.json` at the asset root lists every completed tile.

## Texture-source accuracy

BaseColor has two sources. Choose with `-PhotoTexture`.

### Photo projection (`-PhotoTexture`) — the high-resolution path

`photo_texture.py` projects the original COLMAP photographs onto the surface.
For every texel it takes the world position and normal out of a Cycles bake,
ranks the frames by how much of the tile they see, rejects back-facing,
off-image and occluded samples, and blends the survivors with a
`cos^n / distance^2` weight so the most perpendicular photo dominates.

Colour samples available to the bake:

| Source | Samples |
|---|---:|
| Mesh vertex RGB (default path) | 23,285,328 |
| 992 photos at 1280x719 | 913,000,000 |

Measured on tile `z03_x03` at 4K with 200 cameras: 93.6% of atlas texels were
photographed directly, mean 24.9 contributing views per texel, and inpainting
carried that to 99.7%.

### Vertex RGB (default)

Uses the input mesh's per-vertex RGB from COLMAP dense fusion. Detail is capped
by vertex density, and crack/joint/patching vertices carry flat palette colours
instead of photographic texture.

### Keeping class colours out of BaseColor

`segmentation/export_labeled_mesh_obj.py` overwrites the RGB of every semantic
vertex with a flat class colour, so a vertex bake paints solid red/green/orange
blobs over exactly the defects that most need visible texture. Two mechanisms
prevent that leaking into a photo-textured BaseColor:

- any texel no camera saw is inpainted from its photographed neighbours rather
  than falling back to the vertex colour (`-PhotoInpaintSteps`);
- `-LabelMap` writes the classes to their own `Label.png`, so the overlay no
  longer has to destroy BaseColor at all.

`Label.png` is a Non-Color image holding the exact palette bytes — background
`(0,0,0)`, crack `(235,65,55)`, joint `(70,205,105)`, patching `(245,165,45)` —
so it can be read back programmatically. Label recovery was verified against
`label_summary.json` on two tiles and matched every class count exactly.

### View selection controls

- `-PhotoMinAngleDeg 85` is the widest surface-to-view angle accepted. A
  forward-facing road capture sees most of the surface at a grazing angle, so
  the previous 78 deg rejected about a fifth of the atlas (77.0% -> 91.2%).
- `-PhotoCosineExponent 8` sharpens view weighting. Lower blurs across views;
  higher risks visible view boundaries.
- `-PhotoMaxCameras 200` caps how many frames are loaded per tile.
- `-PhotoNoOcclusion` skips the depth test. It is faster and raises coverage a
  few points, but can project foreground pixels onto hidden surfaces.

### Coordinate safety

The OBJ importer keeps COLMAP coordinates in object space and puts the axis
conversion in the object matrix, while Cycles reports geometry in Blender world
space. `bake_geometry_maps()` transforms back, and `verify_colmap_space()`
compares the result against the sibling `.ply` before any photo is projected —
a mismatch raises instead of smearing texture across the surface.

### What is still not recovered

Roughness cannot be recovered reliably from ordinary RGB photographs alone.
The workflow writes a road-like constant roughness map and a zero metallic map;
Normal and AO are geometry-derived. `OpenMVS TextureMesh` remains an
alternative external implementation, but it generates its own UV atlas and
would invalidate the Normal/AO maps baked against these UVs.

## Single object from phone video: one 16K atlas

The road workflow above is tiled and bakes each tile in Cycles. One object
filmed on a phone needs neither. `run_object_photo_asset.ps1` builds one mesh
and one photo-projected BaseColor atlas, up to 16384², from a folder of videos:

```powershell
# Stop after SfM and after dense to check registration and choose the crop.
powershell -ExecutionPolicy Bypass -File .\asset_pipeline\run_object_photo_asset.ps1 `
  -Videos data\box_capture\raw -Work data\box_capture -DenseStride 3 -Stop dense

# The dense stage prints a --report of where the surface lies. For a footprint,
# draw the surface from above on prepare_object_mesh.py's a/b grid:
.venv-gsplat311\Scripts\python.exe -I asset_pipeline\prepare_object_mesh.py `
  --input data\box_capture\dense\fused.ply --sparse data\box_capture\sparse\0 `
  --report --report-image top.png

# Then:
powershell -ExecutionPolicy Bypass -File .\asset_pipeline\run_object_photo_asset.ps1 `
  -Videos data\box_capture\raw -Work data\box_capture -DenseStride 3 `
  -CropRadius 6 -CropBelow 5.5 -CropAbove 3.5 -PoissonDepth 11 `
  -Footprint "-4.005,-2.107 2.585,-4.153 2.852,-3.294 4.380,-3.768 5.655,0.338 4.127,0.813 4.512,2.054 -2.077,4.100" `
  -FillHoles 0.3 -TargetFaces 3000000 `
  -Exclude "^(v07_|v08_|v09_VID_20261027_131848_0000(5[6-9]|6[0-6]|7[89]|8[0-5])_)"
```

Every stage is skipped when its output exists, so a run resumes where it
stopped. `-Exclude` names frames SfM put in the wrong place; see below for how
they were found.

| Stage | Tool | Output |
|---|---|---|
| frames | `extract_video_frames_for_colmap.py` | sharpest frame per 1/3 s, native 4K PNG |
| sfm | COLMAP SIFT, sequential + vocab-tree matching, mapper | `sparse/N` |
| dense | `select_dense_sources.py` (stride + coverage references), PatchMatch, fusion | `dense/fused.ply` |
| crop | `prepare_object_mesh.py` on the fused cloud: cylinder + footprint, minus points only excluded frames saw | `mesh/object_cloud.ply` |
| mesh | Poisson at trim 5, then the same crop, distance cull, debris removal, hole fill | `mesh/object.ply` |
| uv | `blender_uv_unwrap.py` | `mesh/object_uv.obj` |
| bake | full-res undistort, `bake_photo_atlas.py` without the excluded frames | `asset_<size>/` |

### Measured on the cabinet capture

15 videos, 4K at 30 fps, 346 s in total, of two telecom cabinets with their
doors open. The 8 still photos in the same folder show the doors closed, a
different scene state, and were left out.

| Quantity | Value |
|---|---:|
| Frames extracted at 3 fps | 1,044 |
| Registered in the largest model | 965 (92%), 1.04 px reprojection |
| Unregistered | last video (overhead cables against sky) and 16 frames of the one before |
| Dense references / sources each | 672 (322 every 3rd frame + 350 for coverage) / 12 |
| PatchMatch photometric + geometric | 38 + 51 min for the 322, 97 min for the 350 added, RTX PRO 4000 |
| Fused points | 9,596,295 (3,641,184 from the stride alone) |
| Misregistered frames excluded | 187: clips v07 and v08, 19 of v09 |
| Fused points only they saw, dropped | 497,707 of 8,421,767 in the footprint |
| Poisson depth 11, trim 5, after footprint, gap cull, cleanup, hole fill | 14,532,043 triangles (3,273 holes closed) |
| Decimated for UV | 3,000,000 triangles (Blender, 3.0 min) |
| Atlas fill at 16K, 4 texel gutter | 35.0% (94.0M texels) |
| Texels photographed directly | 84.7%, mean 10.6 views |
| Bake time, 778 cameras | 14.4 min, sharing the GPU with a splat training run (8.7 min alone for 965) |
| Texel size / median best source pixel | 0.00156 / 0.00103 units |

Renders of each build from the same 8 frames, mean difference from the photos
over the pixels each covers: first build (stride only, trim 8) 34.8 /255,
coverage references + trim 5 + gap cull 31.7, footprint + spacing cap + hole
fill + 3M faces 32.3. The second build is where the second cabinet came back
(31% -> 71% of a close view of it); the third mostly removes things (fence,
shrubs, a blob between the cabinet tops), which these 8 frames barely see.
Excluding the misregistered frames, over 60 other frames with a per-channel
gain fit and only pixels both builds cover: 34.2 -> 31.3 /255, better by over
1/255 on 21 frames and worse on 7 (at most 4.2). The largest gains are where
the ghost rack front stood in front of the real one (a breaker panel: 52.4 ->
28.1).

**Unlike the road, 16K is not oversampled here.** One 16K texel is still 1.52x
coarser than the best 4K frame pixel on the surface, because the camera was
within a metre of the equipment. The road's 1280x719 frames were already
out-resolved at 4K per tile.

### Why each non-obvious step exists

- **Explicit dense sources.** Thinning only the reference lines of
  patch-match.cfg leaves `__auto__` sources drawn from every frame. With
  geometric consistency on, PatchMatch then reads photometric depth maps that
  were never computed, and COLMAP 4.1 crashes (access violation) at the start of
  the geometric pass. `select_dense_sources.py` picks sources only among the
  kept references, ranked by shared sparse points at a triangulation angle of at
  least 2 degrees.
- **Crop before Poisson.** The octree spans the whole input; far fence and
  trees cost the object resolution.
- **Coverage references, not only a stride.** The second cabinet was filmed in
  58 frames from a median 2.5x the distance of the first (209 frames). Every
  3rd frame left it 18 references and 86k fused points against 2.0M, and the
  first mesh lost most of it. `--min-views 10` adds back the frames that see
  0.135-unit cells covered by fewer than 10 references: 350 more, almost all
  from that cabinet's clips. It now has 487k points. Only the added views are
  computed (97 min); existing depth maps are reused.
- **Low trim plus a distance cull, not a high trim.** Poisson's trim is relative
  to sample density, so trim 8 deleted the sparsely filmed cabinet whole while
  keeping the dense one. Trim 5 keeps both but also bridges holes with invented
  blobs. `prepare_object_mesh.py --cloud --max-gap 2` drops every vertex
  farther from the cloud than 2 local point spacings (or 2 median spacings
  where points are denser), which adapts to each part's sampling. 1.5 started
  opening holes in real walls; 3 kept visibly more blobs.
- **A cap on the local spacing.** The gap cull alone kept a blob between the
  cabinet tops, textured with sky: its nearest points were 20x the median
  spacing apart, so 2 local spacings was a wide margin. The sparsest real wall
  (the second cabinet) was under 3x. `--spacing-cap 4` counts no point as
  sparser than 4 median spacings, which removed the blob and most lumps around
  cable bundles.
- **A footprint, and look at the sides before drawing it.** The cylinder also
  kept the chain-link fence behind the cabinets and shrubs to one side. The
  first rectangle drawn from the top view also cut away the second cabinet's
  door, which stood open 1.5 units out to the side; from above an open door is
  a thin line. The polygon in the command above has a bay for it.
- **Misregistered clips.** The cabinets are one make, and SfM placed 187
  close-up frames inside the wrong one: all of clips v07 and v08 (rack
  interiors filmed from a hand's breadth) and two runs of v09 (frames 56-66
  and 78-85). The v09 runs show as camera jumps of 3.5-4 units between frames
  1/3 s apart, against a median step of 0.13. v07 and v08 move smoothly, but
  the scene seen from their poses is not what they filmed: a Gaussian splat
  trained on every frame reproduced them at 13.8 and 16.0 dB median against
  20-26 for the clips filmed from farther back, training frames included.
  497,707 fused points (5.9% of the cropped cloud) were seen by those frames
  and no other, a second copy of the rack fronts standing in front of the
  real ones. `-Exclude` drops those points before Poisson and those frames
  from the bake. The whole-clip case is not caught by a jump test; render
  each frame against a model and look at the worst clips. Later found: v07
  and v08 are placed right. The clips in the wrong cabinet are v02, v03, v04
  and v12, close-ups of the other cabinet registered onto this one, and v07/v08
  rendered badly because the model held that cabinet there. See "Two
  cabinets" in `gaussian_splatting/README.md`. This mesh still has that
  overlay.
- **MVS occluders made no measurable difference.** `bake_photo_atlas.py --mvs`
  also tests each camera against its own PatchMatch depth map, for occluders
  the mesh lost. On this capture it changed 1.4% of texels by more than 5/255
  and the renders not at all (36.55 vs 36.57/255 over 59 frames, gain
  corrected). The driver still passes it; it costs 15 s.
- **Hole fill in Python.** Open3D's `fill_holes` (VTK) crashed with an access
  violation on the 11M-triangle mesh. `prepare_object_mesh.py --fill-holes`
  traces boundary loops itself and closes each one whose bounding sphere is
  within the radius with a fan from its centroid.
- **3M faces for UV, not 1M.** Decimating 12.7M Poisson triangles to 1M kept 8%
  of them and was the limit on geometric detail; texture density stayed
  similar because the footprint also removed ground.
- **Up axis.** The mean camera "up" was 12 degrees off gravity on this capture
  (more frames looked down at equipment than up). A plane through the camera
  centres was 34 degrees off. `upright.py` refines the camera estimate to the
  direction that makes the most surface level or plumb (30% -> 42% of the fused
  cloud).
- **Blender for UVs, not xatlas.** xatlas-python 0.0.11 segfaults on Windows
  from about 80k faces, whatever the thread stack size.
- **Exposure.** Phone video re-exposes between a dark cabinet interior and
  sunlit metal. The third bake pass gives each frame a per-channel gain against
  the first blend: p5/p50/p95 = 0.85 / 0.99 / 1.33 here. It is a ratio of
  weighted sums. A least-squares slope through the origin is biased low by
  sampling noise and darkened a test atlas by 11%.

### Output

```text
asset_16384/
  model.glb          3M triangles + 16K JPEG BaseColor, double-sided (140 MB)
  model.obj/.mtl     same mesh, references BaseColor.png
  BaseColor.png      16384x16384, lossless
  BaseColor.jpg      16384x16384, q95 (the copy embedded in the GLB)
  bake_summary.json  coverage, texel density, gains, export transform
```

The export frame is Y-up with the ground at y=0 and centred in X/Z. Units are
COLMAP's arbitrary scale, not metres. `export_transform_from_colmap` maps the
reconstruction into it. Some viewers, WebGL among them, cap textures below 16K;
downscale BaseColor for those.

### Known limits of this capture

- Polished metal inside the cabinets reflected the sun. PatchMatch cannot
  match specular, textureless surfaces, so parts of the interior ceiling are
  missing or blobby.
- Plain white exterior panels carry too little texture for MVS and still have
  holes, fewer than before. Their texture is blotchy: occluders missing from
  the mesh (leaves near the lens, the open doors where they have holes) project
  onto the panel behind them.
- Bundles of thin cables merge into single surfaces.
- The rack fronts are rebuilt from the wider clips only, since v07 and v08 are
  excluded, and some detail went with them: a five-fan unit that the build
  with those clips showed is now a dark smear (4.2/255 worse on that view).
  Registering the two clips correctly, e.g. as their own model aligned by
  hand, would be the way to get it back.
- 19% of island texels no camera saw (undersides, gaps) are filled from their
  neighbours, not photographed.
