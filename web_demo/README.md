# Road crack web demo

A three.js page ([GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D) 0.4.7) showing the
eight road-crack splats, one per phone clip, chosen with `?hole=1` to `?hole=8`, and the inside of each
telecom cabinet with `?cabinet=a` and `?cabinet=b`.

```powershell
cd web_demo
npm install                      # three + @mkkellogg/gaussian-splats-3d
.\build_all.ps1                  # runs\...\sharp.ply -> splats\hole_<n>_v2.ksplat + .json (pre-Difix, below)
..\.venv-gsplat311\Scripts\python.exe -m http.server 8765 --bind 127.0.0.1
# open http://127.0.0.1:8765/?hole=1
```

## What each hole goes through

1. **`gaussian_splatting/export_web_splat.py`**
   - Moves the splat so the road is y = 0 with +y up, the crack is at the
     origin, and the phone's opening view looks along -z.
   - Scales it so the phone was held 1.5 high, about metres.
   - Keeps only degree-0 colour. On this road, degree-3 renders looked the
     same, and degree-0 colour is 14 of the 59 values per Gaussian.
2. **`make_ksplat.mjs`**
   - Writes GaussianSplats3D's `.ksplat` at compression level 1. Centres,
     scales and rotations become 16-bit values within 5-unit blocks, so
     centres land within about 0.08 mm. Colour is 8-bit.
   - Every Gaussian is kept, apart from those below 1/255 opacity.
   - Hole 7's 7.3M Gaussians go from 1.6 GB to 110 MB.

Each hole is built from its final training PLY: the depth-prior run `road_crack_<clip>_v2` once it has
finished, otherwise the first run. Before export, two steps cut whatever came out blurred.

1. **`clean_floaters.py --every 1 --min-views 10 --max-distance 1.5 --max-footprint 2`** removes
   floaters and anything the photos did not see sharply. A Gaussian is kept only if:
   - at least ten photos see it unoccluded;
   - one of those photos is within 1.5× the typical viewing distance;
   - its best photo resolves it within 2× the median footprint. The footprint is one pixel's size on the
     surface, slant included.
2. **`export_web_splat.py --crop 0.6 --max-height 0.2`** keeps only road within 0.6 phone heights of
   where some photo's optical axis met it, and no more than 0.2 phone heights off the road.
   - Before this crop, zoomed-out views of hole 7 showed grainy haze along the edges and a floating scrap.
   - The cracks inside the crop were unchanged.

Together they drop 20-45% of the Gaussians. What is left is a clean patch of road, with the black
background showing round it.

**Every hole is the Difix3D+ version** (`splats/hole_<n>`, 68-102 MB), made the default on 2026-11-05: hole
6 first, the other seven that evening. Since 2026-11-06 it is the version with the top views below. It uses
the recipe that cabinet B's section below describes, under the same non-commercial licence.
- The plain v2 builds are `hole_<n>_v2`, which open with, for example, `?hole=6&src=splats/hole_6_v2`.
- The Difix versions without the top views are `hole_<n>_difix` (`?hole=6&src=splats/hole_6_difix`).
- `build_all.ps1` writes those `_v2` files, so a rebuild cannot overwrite the Difix versions.
- **Views.** The novel views are drawn inside the web crop. Each round turns 48 photo cameras 15°, 30° and
  45° about their aim points. Each round also adds an orbit of the crack every 30°, at 35° and 55° of
  elevation, and covers the side the phone never filmed.
- **Result.** Medians over the held-out photos (every 8th), web crop only, with a per-photo colour fit:

  | Hole | Photos | PSNR v2 → Difix (dB) | LPIPS v2 → Difix |
  |---|---|---|---|
  | 1 | 17 | 24.00 → 23.81 | 0.112 → 0.110 |
  | 2 | 13 | 23.95 → 23.88 | 0.097 → 0.095 |
  | 3 | 17 | 23.61 → 23.77 | 0.167 → 0.165 |
  | 4 | 18 | 23.42 → 23.28 | 0.161 → 0.160 |
  | 5 | 16 | 22.27 → 22.23 | 0.203 → 0.204 |
  | 6 | 11 | 22.15 → 22.20 | 0.168 → 0.164 |
  | 7 | 65 | 21.61 → 21.64 | 0.321 → 0.316 |
  | 8 | 12 | 21.73 → 21.82 | 0.145 → 0.150 |

  - Every change is within 0.2 dB and 0.005 LPIPS. From the angles the phone used, the two look alike: the
    road was already clean there. Hole 8's worst photo (LPIPS +0.008) differs only by faint, even grain.
  - Crops at 1:1 show the same cracks before and after on every hole, with none added and none lost.
  - Seen from low and from the far side, the furry fringe and white spikes at the patch edge smooth out,
    most clearly on holes 3, 5 and 7.
- **Sheets.** `data/road_crack/previews/hole_<n>_difix_orbit.jpg` and `hole_<n>_difix_cracks_1to1.jpg`.
- **Top views.** The phone looked down only 30-63°, and the rounds above stop at 55°.
  - A second pass (2026-11-06) continues each hole's Difix fine-tune for three more rounds from above the
    hole: 68°, 79° and then straight down. Each round has 16 centres spread over where the photos aimed, seen
    from 4 sides at the phones' distance and at 0.6 of it. The side views stay in the training mix.
  - Hole 7 went first; all eight are now the default. The side-view-only versions are `hole_<n>_difix`.
  - Medians over the same held-out photos, side-view Difix → with top views:

    | Hole | PSNR (dB) | LPIPS | Photos better (PSNR / LPIPS) |
    |---|---|---|---|
    | 1 | 23.81 → 23.85 | 0.111 → 0.111 | 13 / 12 of 17 |
    | 2 | 23.84 → 24.06 | 0.096 → 0.097 | 10 / 9 of 13 |
    | 3 | 23.74 → 23.56 | 0.168 → 0.171 | 12 / 8 of 17 |
    | 4 | 23.25 → 23.32 | 0.164 → 0.162 | 14 / 13 of 18 |
    | 5 | 22.13 → 22.15 | 0.209 → 0.210 | 9 / 6 of 16 |
    | 6 | 22.18 → 22.12 | 0.167 → 0.169 | 3 / 5 of 11 |
    | 7 | 21.65 → 21.67 | 0.316 → 0.311 | 44 / 65 of 65 |
    | 8 | 21.78 → 21.82 | 0.155 → 0.152 | 5 / 9 of 12 |

  - Every change is within 0.22 dB and 0.005 LPIPS. The held-out photos are oblique, so they barely test the
    new angles. Crops of them at 1:1 look the same before and after on every hole.
  - From above, at 1:1, every hole has the same cracks with crisper edges and more contrast, and none were
    added. Hole 6's pale patches on the concrete, which are real, come out with slightly jagged edges. The
    slabs' brush-stroke texture stays: the phone never saw that detail from above.
  - Sheets: `previews/hole_<n>_topviews_top.jpg` (from above at 1.6× and 1.0× the phones' distance),
    `_top_1to1.jpg`, `_cracks_1to1.jpg` (held-out photos) and `_orbit.jpg`.
- **4K pilot, hole 2** (2026-11-06, 105 MB). Since 2026-11-09 it is the web's `hole_2`; the top-view
  version it grew from is `hole_2_top`. The other holes stay at 1080p, by the user's choice. The clips are
  4K, but every splat above trained on 1080p frames, so close-ups blur.
  - Starting from the web's hole 2, 12000 steps train on random 1920×1080 tiles of the 4K frames, densifying
    to 5.46M Gaussians (capped: other programs held 9 GB of the card).
  - Then close views from above are cut into 1024×576 tiles. Difix repairs each one, guided by the 4K photo
    that sees it best, reprojected through the rendered depth. 3000 more steps train with these.
  - On the 13 held-out photos at 4K: PSNR 21.80 → 23.28 dB and LPIPS 0.167 → 0.125, better on all 13.
  - At 1:1 the cracks match and the concrete's grain is finer, closer to the photos' grey mottle.
  - The crop's edge band is left out of the 4K loss. In it, 695 Gaussians grew into large opaque spikes and
    about 3,000 drifted off the road. Seen low, they showed as streaks round the patch, and neither
    `clean_floaters.py` nor the crop caught them. The build drops them: longest axis over 0.03 phone heights
    while opacity > 0.3, or over 0.01 phone heights from every Gaussian of `hole_2`.
  - Sheets: `previews/hole_2_4k_*.jpg`.

## Crack highlight (button "ไฮไลต์รอยแตก", key C, `&cracks=1`)

Each hole's cracks can be tinted red on the splat and switched off again. DeepCrack
(`D:/DeepCrack/export/crack_detector`, ConvNeXt-Small) finds them in the photos. `crack_labels.py` then carries
them onto the Gaussians.

```powershell
..\.venv-gsplat311\Scripts\python.exe -I crack_labels.py --scene C:\3D-segmentation-data\road_crack\151720\scene `
  --ply C:\3D-segmentation-data\difix\road_151720\hole_2_4k_cut.ply --ksplat splats\hole_2.ksplat
```

- **Detection:** every 1080p photo of the clip gets the mean of DeepCrack's probability maps at full and half
  size.
  - At full size alone, dark rough patches turn into blobs.
  - At half size alone, hairline cracks are missed.
- **Transfer:** a Gaussian's score is the share of crack probability under its weight in the renders of all
  the photos. The weights are gradients of the render, so a Gaussian hidden behind others counts as little as
  it shows.
  - Gaussians scoring over 0.35 are marked; those barely seen (summed weight < 1) are not.
  - The renders use the web PLY in its own frame, through `export_web_splat.web_frame`.
- **Output:** `splats/hole_<n>.cracks.bin`, the marked splats' indices (uint32) in the viewer's order, 0.4-1.5
  MB per hole.
  - `make_ksplat.mjs` regroups splats, so `ksplat_centers.mjs` lists the .ksplat's centres and the labels are
    matched by position.
  - **Rebuilding a hole's .ksplat invalidates its .cracks.bin**: run `crack_labels.py` again.
- **The page** (`index.html`) loads the file if it exists and tints those splats' colours in the viewer's own
  data texture: 80% towards (255, 40, 40). It costs nothing while off. Cabinets have no file and no button.

| Hole | PLY | Marked |
|---|---|---|
| 1 | `difix\road_151605\hole_1_top.ply` | 226k (6.2%) |
| 2 | `difix\road_151720\hole_2_4k_cut.ply` | 204k (4.2%) |
| 3 | `difix\road_151928\hole_3_top.ply` | 222k (5.6%) |
| 4 | `difix\road_152216\hole_4_top.ply` | 341k (7.1%) |
| 5 | `difix\road_152251\hole_5_top.ply` | 96k (2.3%) |
| 6 | `difix\road_152326\hole_6_top.ply` | 199k (4.7%) |
| 7 | `difix\road_152410\hole_7_top.ply` | 380k (6.1%) |
| 8 | `difix\road_152618\hole_8_top.ply` | 135k (3.2%) |

- On the sheets (`data/road_crack/previews/hole_<n>_cracks.jpg`, DeepCrack on a photo beside the marked splat
  from the same pose), the marks follow the detector's lines.
- The detector also marks the slabs' sawn joints and kerb edges, which are straight dark grooves.
- At a crack's ends and on fine hairlines the marks are thinner or patchier than on the photos.

## Inside the two cabinets (`?cabinet=a`, `?cabinet=b`)

```powershell
..\.venv-gsplat311\Scripts\python.exe -I crop_cabinets.py ..\runs\box_cabinets_ab_gs_f2\cabinets_clean_yup.ply `
  ..\runs\box_cabinets_ab_gs_f2 splats
foreach ($c in 'a', 'b') {
  node --max-old-space-size=24000 make_ksplat.mjs ..\runs\box_cabinets_ab_gs_f2\cabinet_${c}_inside_yup.ply splats\cabinet_$c.ksplat 1 2
}
```

1. **`crop_cabinets.py`** starts from the floater-cleaned export of `box_cabinets_ab_gs_f2`. It cuts the
   space inside each cabinet's walls, one model per cabinet.
   - It keeps the equipment and the back panel it is mounted on.
   - It drops the doors, side walls, roof, base and front frame.
   - Cabinet A keeps 1.24M Gaussians and cabinet B 0.94M.
   - B's equipment sits at s 1.55–2.2 and below y 7.5. That is deeper than the back wall the far views
     suggest (1.9). A first crop ended at 1.88 and cut off the Emerson rectifier shelf at the top.
   - The empty space in front of B's equipment held only faint haze: 3% of its Gaussians, median opacity
     0.11 against 0.96. B's crop therefore starts at s 1.45.
   - Both crops were checked against the uncropped splat and the video frames at each close-up clip's
     photo poses.
2. **`make_ksplat.mjs ... 1 2`** keeps view-dependent colour up to degree 2, the format's limit.
   - At the photo poses, base colour alone differs from the full degree-3 render by about 25 dB PSNR, and
     degree 2 by about 30 dB. On the road, base colour alone looked the same.
   - More than half the Gaussians sit below 1/255 opacity, and the converter drops them. Renders with and
     without them are identical, since gsplat's rasterizer skips them too. They are left over from after
     densification stopped.
   - What draws takes 72 bytes per Gaussian at level 1: 40 MB for A (0.55M) and 27 MB for B (0.38M).

**Both cabinets are retrained at 4K.** The AB run trained on half-4K frames across the whole two-cabinet
scene. Each cabinet's inside was retrained alone from the raw video at full 4K (3834x2157). B went first
as a pilot.
- **Frames:** the AB model's frames of each cabinet's close-up clips, with the AB run's held-out frames
  still held out. B used 453 frames from v05-v08, 89 held out; A used 602 from v02, v03, v04 and v12,
  109 held out.
- **SfM:** a fresh OPENCV run, which registered 448 of B's frames at 0.98 px and all of A's at 1.03 px.
- **Training:** a DA3 depth prior and 30,000 steps at 4K. Each took about 4 h and ended near 3.0M
  Gaussians.
- **Alignment:** onto the AB export frame by a similarity on the shared frames' camera centres. The
  median residual was 0.0023 units for B and 0.0019 for A; one A frame the two SfM runs disagree on was
  left out of the fit. The same crop boxes therefore apply.

Held-out frames, scored at full 4K inside each crop after a per-frame colour fit:

| Cabinet | Frames | Half-4K AB run (PSNR / LPIPS) | 4K retrain (PSNR / LPIPS) | 4K better on |
|---|---:|---|---|---|
| B | 86 | 20.9 dB / 0.123 | 25.7 dB / 0.082 | PSNR 86, LPIPS 85 |
| A | 109 | 17.6 dB / 0.211 | 24.6 dB / 0.119 | PSNR 109, LPIPS 109 |

The held-out poses come from the 4K runs' own SfM, which may favour them by a pixel or so. The 1:1 crops
show the gain is real, though:
- `data/box_capture/previews/17_cabinet_b_inside_4k_vs_half4k.jpg`: the fuse table ("Non-PRIORITY",
  "F1"-"F7", "32A") and the qualification card's date are legible in the 4K retrain, as in the photo. The
  half-4K model smears them.
- `data/box_capture/previews/18_cabinet_a_inside_4k_vs_half4k.jpg`: the same holds for the cable tags
  ("3G 900", "DC-RRU1").

The 4K retrains are `splats/cabinet_b_4k.ksplat` (1.69M Gaussians that draw, 122 MB) and
`splats/cabinet_a_4k.ksplat` (2.08M, 150 MB). Both cabinets' pages now load Difix versions of them
(below). The half-4K versions stay as `splats/cabinet_<a|b>_half4k`.
They load with, for example, `?cabinet=a&src=splats/cabinet_a_half4k`.

**Cabinet B's sides are repaired with Difix3D+** (`splats/cabinet_b`, 111 MB), made the default on
2026-11-05. The 4K retrain before it is `cabinet_b_4k`, which opens with
`?cabinet=b&src=splats/cabinet_b_4k`.
- **Licence.** [Difix3D+](https://github.com/nv-tlabs/Difix3D) is under the NVIDIA License, which allows
  research and evaluation only. Its SD-Turbo base carries the Stability AI Community License. Check this
  before the page is used commercially.
- **The gap.** The video frames sit within about 23° either side of B's opening view. Past that, the 4K
  splat's crop edges break into shards and streaks.
- **Method.** Starting from the 4K run's final checkpoint, three rounds of:
  - rendering novel views of the crop's Gaussians alone, on black. The photo cameras are turned 12°, 24°
    and 36° about their look-at points, plus orbit views at 25-45°;
  - repairing each view with Difix, guided by its source photo cut to the crop;
  - 2,000 more training steps, the original run's settings unchanged. A repaired view is drawn on 30% of
    steps at a fifth of a real frame's weight. Beyond the drawn area its target is black, so nothing can
    spread into the background.
- **Result.**
  - On the 86 held-out 4K frames it scores PSNR 25.94 against 25.60 dB, with LPIPS level at 0.082.
  - Turned 45-60°, the shards are gone and the edges read as smooth surfaces.
  - Difix works at about 1024x576, so the repaired sides are smooth, not sharp. What they show at those
    angles is the model's guess.
  - Its JSON allows ±45° left and right and ±30° up and down.
- **Cabinet A** went through the same recipe and is the default since 2026-11-05 (`splats/cabinet_a`, 138
  MB). The 4K retrain before it is `cabinet_a_4k`.
  - On the 109 held-out 4K frames it scores PSNR 24.80 against 24.68 dB, and LPIPS 0.117 against 0.121.
  - Left of the opening view, the shards are gone at 30-45°.
  - Right of it, a brown clump of cable stays at 45-60°, fainter than before. Its JSON therefore allows only
    ±40° left and right, against B's ±45°.
- **Earlier attempt.**
  - It scored only near the drawn area and kept the photos' backgrounds. Gaussians bloated into a grey glow
    in the background, and Difix copied the fence behind the cabinet into the black.

The opening camera looks straight in at mid height. Every photo looked in through the front, and the walls
hid the inside from the sides. Each JSON's `limits` therefore keep the orbit within 30° left or right and
20° up or down of the opening view, and within 1.5 times its distance. Turned farther, the sides show haze.

## Rendering: antialiasing and supersampling

Zoomed out past the photos' scale, Gaussians shrink below a pixel. Rendered plainly, each still spreads to
the 0.3-pixel blur it was trained with, so label text and thin cables wash out. The page uses two fixes:

- **The viewer's `antialiased` compensation.** Small Gaussians fade instead of spreading.
- **Supersampling.** The page renders at `ss` times the screen's pixel density, and the browser shrinks
  the result. `index.html` overrides `window.devicePixelRatio` before the viewer reads it, and raises
  `maxScreenSpaceSplatSize` to match so close-up splats are not clipped.

Fidelity at the cabinets' opening views, against a plain 8x render shrunk:

| ss | 1 | 2 | 3 | 4 | 6 |
|---|---:|---:|---:|---:|---:|
| antialiased | 29-30 dB | 37-38 dB | 41-42 dB | 42-43 dB | 43-44 dB |
| plain | | 28-30 dB | 33-35 dB | 37-39 dB | |

Draw time per frame, measured in headless Edge with a 1576x808 canvas:

| GPU | Scene | ss 1 | ss 2 | ss 3 | ss 4 |
|---|---|---:|---:|---:|---:|
| RTX PRO 4000 | hole 7 (6.3M) | 3.7 ms | 4.8 ms | 6.0 ms | 8.1 ms (10.6 at 1920x1080) |
| Intel graphics | hole 7 (6.3M) | 32 ms | 75 ms | 146 ms | 241 ms |
| Intel graphics | cabinet A (0.55M) | 11 ms | 18 ms | 34 ms | 51 ms |

The gain stops after 4x, so `?ss=` is capped at 4. It is also capped at WebGL's largest drawing buffer,
16,384 pixels wide.

The page reads the GPU's name from `WEBGL_debug_renderer_info` and picks a default:
- **Discrete GPU:** the most that keeps the drawing buffer near 32M pixels. That is 4x for a 1920x1080
  screen, 3x at 2560x1440 and 2x at 4K.
- **Integrated GPU:** 2x for scenes under 1.5M Gaussians, otherwise 1x.

The corner of the page shows the factor and the GPU in use. On a machine with both GPUs, Windows may run
the browser on the integrated one. Windows' Graphics settings can set the browser to "High performance".

These were scored in gsplat at photo poses, against the photo-resolution render shrunk by area
averaging. At 4x zoomed out:

| Cabinet | Plain | Antialiased | Antialiased + 2x |
|---|---:|---:|---:|
| B | 33.4 dB | 39.3 dB | 47.7 dB |
| A | 24.5 dB | 31.0 dB | 38.9 dB |

At photo resolution, antialiasing changes almost nothing (38-49 dB).

On the page's opening views, the reference was the source rendered at 4x and shrunk:

| Page setting | PSNR |
|---|---:|
| plain | 22-23 dB |
| antialiased | 28-29 dB |
| both fixes | 32-33 dB |

The `.ksplat` itself costs little. Against the uncompressed PLY under the same settings, the page scores
38-41 dB, with the same amount of detail.

`screenshot.py` drives headless Edge over the DevTools protocol. It waits for `window.splatReady`,
then saves a PNG, and `--orbit DEG` drags the view round first.

The page is served without cross-origin isolation headers, so the viewer runs with
`sharedMemoryForWorkers: false`. A server that sends COOP/COEP can turn it back on for faster sorting.
