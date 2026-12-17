# Road in 2D: top view, ruler and map

The whole pipeline from clip to web, its inputs and what is still missing: [PIPELINE_3D.md](PIPELINE_3D.md) (in Thai).

The 2D part of the road walk: the five walk clips' road seen from straight
above, with the cracks found on it, as

- **a zoomable top view** (`ortho/viewer/index.html`): the whole road at
  3 mm a pixel, a crack layer, the sections marked, and a ruler (click A and
  B for the length);
- **a map page** (`gpsmap/index.html`): each road as a line on a street map,
  blue where there are few or no cracks, orange and red where there are many.
  A click on a line opens the top view of that stretch as an upright strip;
  the mouse wheel moves along the road.
- **a road viewer** (`viewer/index.html`): the roads cut into 5 m panels,
  each the full width of the road. A panel's cracks are counted, measured
  and graded by width. The page has a map with severity lines and pins, the
  panel's top view with its cracks coloured by grade, a card with max width,
  chainage, coordinates, counts, length and M+H m/m², and a repair list.

## Open the pages (no build needed)

The built pages and their pictures are in `web/` (107 MB, 4,885 files).
Double-click one of these in Chrome or Edge. No server is needed.

- `web/gpsmap/index.html`: the map
- `web/ortho/viewer/index.html`: the top view with the ruler
- `web/viewer/index.html`: the road viewer

Keep `web/` as it is: the map and the road viewer read their pictures from `web/ortho/viewer/photo/`.
The pages need an internet connection for the map tiles and their libraries.
`web/gpsmap/walk.gpx` and `road.geojson` are the walk paths and the road lines,
for GIS apps.

`gps_map.html` and `ortho_viewer.html` in this folder are templates
(`__CONFIG__` is filled in by the scripts), so they do not open on their own.
The empty areas of the top view have no picture files on purpose, so the
browser logs a few "file not found" errors there.

To update `web/`, rebuild with the steps below. Then copy over
`ortho/viewer/{index.html,photo,crack}` and
`gpsmap/{index.html,crack_map,road.geojson,walk.gpx}`.

```text
walk frames ──► crack_prob_frames.py ──► per-frame crack probability
     │                                          │
     └─ road model, road-map.json, road surface ┴► ortho_road.py ──► orthophoto tiles
                                                                          │
                                       ortho_pyramid.py ◄─────────────────┘
                                             │
                    ortho/viewer/ (pyramid + top view page)
                                             │
             gps_map.py ──► gpsmap/road.geojson ──► geo_align.py ──► geo-align.json
                  ▲                                                      │
                  └──────────────── gps_map.py --align ◄─────────────────┘
                                             │
                                  gpsmap/ (map page)
```

## Rebuilding: the data is not in Git

Only the finished pages are in Git (`web/`). The scripts read and write a data
folder outside the repository (on the machine that made them,
`D:\3D-segmentation-data\road_walk`). It holds the frames, the road model, the
point clouds and the 757 MB of orthophoto tiles. Set the folder for the shell
first:

```powershell
$env:ROAD_WALK = "D:\path\to\road_walk"
Set-Location $env:ROAD_WALK
$py = "$env:PROJECT_ROOT\.venv-depth\Scripts\python.exe"   # numpy, scipy, cv2, torch, pycolmap, requests
$src = "$env:PROJECT_ROOT\road_2d"
```

What the data folder must already hold (made by the 3D steps of the road walk,
whose scripts are not in this folder):

| Path | What it is |
|---|---|
| `frames/`, `frames_manifest.csv` | the walk clips' frames and which clip and time each came from |
| `colmap/zip/ba2/` | the road model: the SfM of the five walk clips |
| `map/road-map.json` | the road model in metres on the Earth: `model_to_map`, origin lat/lon, sections (`locate_sections.py`) |
| `map/road_surface_full.ply` | the road surface points (`export_road_surface.py`) |
| `map/road_full.ply` | the road's full point cloud in the map frame (`export_road_cloud.py`) |

The map frame is x east, y up, z south, in metres.

## Steps

```powershell
# 1. crack probability for every frame (the crack_detector_1class_best model of the Road Crack 3D Segmentation repo)
$env:CRACK_DETECTOR_PACKAGE = "D:\path\to\Road Crack 3D Segmentation\models\deepcrack\crack_detector_1class_best"
& $py -I $src\crack_prob_frames.py frames ortho/crack_prob

# 2. the orthophoto, in 2048 px tiles at 3 mm a pixel
& $py -I $src\ortho_road.py --road colmap/zip/ba2 --map map/road-map.json --surface map/road_surface_full.ply `
    --cloud map/road_full.ply --frames frames --prob ortho/crack_prob --manifest frames_manifest.csv `
    --gains ortho/gains.json --out ortho/tiles --tile 2048

# 3. the zoomable top view with the crack layer and the ruler
& $py -I $src\ortho_pyramid.py ortho/tiles ortho/viewer --map map/road-map.json
#    only the cracks and their pyramid again (the photo pyramid stays), e.g. after changing --dark-k:
& $py -I $src\ortho_pyramid.py ortho/tiles ortho/viewer --map map/road-map.json --only-cracks
#    only the page again, after editing ortho_viewer.html:
& $py -I $src\ortho_pyramid.py ortho/tiles ortho/viewer --map map/road-map.json --viewer-only

# 4. the map page: first without a correction, fit the road to the streets, then again with it
& $py -I $src\gps_map.py --road colmap/zip/ba2 --map map/road-map.json --manifest frames_manifest.csv `
    --pyramid ortho/viewer --out gpsmap
& $py -I $src\geo_align.py --map map/road-map.json --walks gpsmap/road.geojson --cache map/streets `
    --out map/geo-align.json
& $py -I $src\gps_map.py --road colmap/zip/ba2 --map map/road-map.json --manifest frames_manifest.csv `
    --pyramid ortho/viewer --out gpsmap --align map/geo-align.json

# 5. the road viewer: 5 m panels, cracks counted, measured and graded (numpy + opencv; about 2 minutes)
& $py -I $src\road_viewer.py --gpsmap gpsmap --pyramid ortho/viewer --out viewer
#    from the built pages in this repository:
#    python -I road_2d\road_viewer.py --gpsmap road_2d\web\gpsmap --pyramid road_2d\web\ortho\viewer --out road_2d\web\viewer

# 6. optional, after 5: fill the road's gaps (parked cars, no view) with LaMa, as a layer the viewer can turn off
#    its own environment: python -m venv .venv-inpaint; .venv-inpaint\Scripts\pip install numpy opencv-python-headless onnxruntime
#    the model (208 MB): https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx, in _vendor\lama\
.venv-inpaint\Scripts\python.exe -I road_2d\inpaint_road.py --viewer road_2d\web\viewer --pyramid road_2d\web\ortho\viewer `
    --model _vendor\lama\lama_fp32.onnx
#    (on the CPU about 10 s a window; step 5 run again keeps the fill on the page while web\viewer\fill\ is there)

# 7. optional, after 5: a package for road_webapp (its docs/data-format.md): one run per road line, one section per
#    5 m panel with its straightened full-width image (3 mm a pixel), crack layer and every crack measured
#    (about 2.5 minutes, 76 MB). Upload it as an admin on road_webapp's import page. --fill puts LaMa's fill in the images.
python -I road_2d\export_package.py --viewer road_2d\web\viewer --pyramid road_2d\web\ortho\viewer `
    --out road_2d\package\road2d_package.zip

# 8. optional, after 5: rain water from road_3d's shallow-water model as map layers ("น้ำฝน (จำลอง)" on the map,
#    "น้ำฝน" under the top view) and the perspective clips as camera pins. <rain> is rain_sim.py's output with the
#    drains found in the video. The model runs on the GPU (about 6 minutes for 3 rates); the page reads
#    web\viewer\rain\rain.js when it is there, so step 5 run again keeps the layers.
.venv-gsplat311\Scripts\python.exe -I road_3d\rain_layers.py <rain> --rates 5,30,60 --minutes 30 --after 30
.venv-gsplat311\Scripts\python.exe -I road_3d\rain_web.py <rain> road_2d\web\viewer --clip <rain>\street_B_3d.mp4
```

In the package the section images run along the road from the top down (so road_webapp's strip joins
them in order), which turns them half round from the road viewer's: the road's right side is on the
image's left. The grades are the road viewer's (bands_mm 10 and 75); patching and joints are not
detected in this data, so every section reports none.

The road band: per road line, the page shows the picture between the road's
two edges only, as a straight band (in each metre, how far the picture
reaches each side, the 4th and 96th percentiles; their median along the
line; `--edge-pct`). Cracks outside it, on kerbs, walls and pavements, are
not counted. Inside it, where the road was not seen, the page shows a grey
hatch, or LaMa's fill once step 6 has run. The fill is made up: it continues
the surface around it, so the cracks are still counted from the crack layer,
which has none there.

Junctions: the page finds where the road lines meet (their centre lines within 6 m). Where a line ends
at a junction with one way on, or one about straight on (a corner, a road running on), the strip scrolls
on into the next line without a break, turning the picture the other way up when that line runs the
other way. Where roads cross or branch, the picture opens out to show the crossing road, and a button
on each side the other road leaves ("↰ Line 4") turns onto it.

The road viewer grades each crack by its width (ASTM D6433's linear cracking:
L up to 10 mm, M up to 75 mm, H above; `--medium-mm` and `--high-mm` change
them). The width is measured on the crack mask at 3 mm a pixel: twice the
distance from the crack's centre line to its edge, averaged over about 3 cm
of the line, and a crack's width is the 90th percentile of that. The mask is
wider than the crack's real opening (it comes from the probability's
hysteresis), so widths read high, and a crack one pixel wide reads 3 mm.
A crack is the centre-line pixels joined within about a centimetre in a
panel; one crack across two panels counts in both. "M+H m/m²" is the length
of M and H cracks per square metre of road drawn in the panel. "Unsurveyed"
asks OpenStreetMap's Overpass API for the streets nearby when it is pressed,
and draws the ones more than 12 m from every road line.

`ortho_viewer.html`, `gps_map.html` and `road_viewer.html` are the pages' templates: the scripts
fill in the numbers and write `index.html`. Keep each template next to its
script.

Both pages open straight from the folder (`file://`), with no server. They
load their libraries from CDNs: OpenSeadragon 4.1.1 from cdnjs, and Leaflet
1.9.4 from unpkg with SRI hashes. The map tiles are Esri's World_Street_Map and
World_Imagery. OpenStreetMap's and CARTO's tile servers refuse pages opened
from `file://`.

## What the numbers rest on

- **Scale.** The metres come from the phone being carried 1.5 m above the
  road. Fitting the road to the streets with a free scale gives 1.0032, so
  lengths measured with the ruler are good to about 0.3%.
- **Place on the Earth.** `road-map.json`'s position came from the phone's
  GPS fixes (about 11 m), which left the road turned and off by metres.
  `geo_align.py` fits a shift and a turn to OpenStreetMap's street lines and
  Esri's roads; the current fit is dx +1.33 m, dz −0.32 m and a turn of
  −5.62°. Distance from the walks to OSM's street lines: median 2.31 m before,
  0.31 m after (97.5% within 2 m).
- **Crack width.** The detector paints a band about 2.5 times as wide as the
  crack in each frame. It was taught on datasets that draw cracks wide.
  Blending the frames makes the band about 3 times the crack: a median of
  24 mm against a dark line of about 8 mm. `ortho_pyramid.py` therefore keeps
  only the pixels in that band that are darker than the sound road around it.
  That brought the crack area from 22.3 m² down to 12.2 m², out of 3,046 m² of
  road. The detector's wide region is still reported in `pyramid.json`
  (`detector_region_m2`), and `--no-narrow` brings it back.
- **Crack colours on the map.** Crack area found within 5 m of the line, per
  metre of road, averaged over 3 m. Thresholds: under 50 cm²/m blue,
  50–500 cm²/m orange, 500 cm²/m and over red. 50 cm² is about 60 cm of an
  8 mm crack in a metre of road. With them, 54% of the road's length has
  cracks and 13% many. These thresholds measure the amount of cracking. They
  are not the Department of Highways' severity levels, which go by crack width.

## Known limits

- The detector also marks some slab joints as cracks, so some orange stretches
  are joints.
- Where the surface is broken up (a network of cracks, spalling), the crack
  layer stays wider than single cracks are, because the broken surface is dark
  too. Faint hairline cracks can come out in pieces.
- The strip view straightens the road along its line, so the edges of curved
  stretches are slightly distorted.
- `geo_align.py` downloads OpenStreetMap ways (Overpass API) and Esri tiles
  once into `--cache`. The other scripts work offline.
