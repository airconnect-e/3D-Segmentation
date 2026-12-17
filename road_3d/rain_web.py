"""The rain layers and the perspective clips onto the road viewer (road_2d/web/viewer): writes <viewer>/rain/ with

  - water_<id>.png: per layer the water depth in the colour classes of the clips (rain_swe.py --depth-colors),
    5 cm a pixel, north up: resampled into the frame the viewer puts on the street map (the map frame turned and
    shifted by the viewer's geo-alignment), so the page lays it on the map as a plain image overlay and on its top
    view with one affine transform. No colour under the lowest class.
  - <clip>.mp4 + <clip>.jpg (poster) for each clip given, with where it was taken from (<clip>.json from
    rain_view3d.py);
  - rain.js: window.RAIN = {...}, which the page reads if it is there (the layers, their numbers, the drains with
    their peak inflow per rain rate, the clips). Map-frame metres only, no lat/lon: the page turns them into places.

Layers: per rain rate the deepest water over the event (rain_layers.py's hmax), and per --after-rates an "after the
rain" layer (rain_layers.py's after) with only the water from --after-min-mm up, noting the other rates that leave the
same water behind.

usage: rain_web.py <rain folder: rain_grid.npz, rain_result.json, layers/> <viewer folder>
         [--clip <rain folder>/street_B_3d.mp4 ...] [--after-rates 5,60] [--after-min-mm 5] [--px 0.05]
"""
import argparse, json, shutil
from pathlib import Path
import numpy as np, cv2
from PIL import Image

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("rain", type=Path)
ap.add_argument("viewer", type=Path, help="road_2d/web/viewer (its index.html holds the geo-alignment)")
ap.add_argument("--clip", type=Path, action="append", default=[], help="a rain_view3d.py clip (.mp4, with its .json)")
ap.add_argument("--after-rates", default="5,60", help="the rain rates whose after-the-rain water is shown, a layer each")
ap.add_argument("--after-min-mm", type=float, default=5.0, help="after the rain, show water this deep and deeper")
ap.add_argument("--same-iou", type=float, default=0.95, help="after-the-rain water this alike (IoU) counts as the same")
ap.add_argument("--px", type=float, default=0.05, help="metres a pixel")
args = ap.parse_args()
out = args.viewer / "rain"
out.mkdir(exist_ok=True)

# the viewer's map frame -> the frame on the street map (east, south; metres), as its toLatLng() ------------------------
h_ = (args.viewer / "index.html").read_text(encoding="utf-8")
i_ = h_.index("const C = ") + len("const C = ")
VC = json.JSONDecoder().raw_decode(h_[i_:])[0]
al = VC.get("align") or {"centre": [0, 0], "dx": 0, "dz": 0, "turn_deg": 0, "scale": 1}
c0, c1 = al["centre"]; sc = al["scale"]
ct, st = np.cos(np.radians(al["turn_deg"])), np.sin(np.radians(al["turn_deg"]))


def to_geo(x, z):
    qx, qz = x - c0, z - c1
    return c0 + sc * (ct * qx - st * qz) + al["dx"], c1 + sc * (st * qx + ct * qz) + al["dz"]


def from_geo(x1, z1):
    qx, qz = (x1 - c0 - al["dx"]) / sc, (z1 - c1 - al["dz"]) / sc
    return c0 + ct * qx + st * qz, c1 - st * qx + ct * qz


g_ = np.load(args.rain / "rain_grid.npz")
res, x0, z0 = float(g_["res"]), float(g_["x0"]), float(g_["z0"])
mask = g_["mask"].astype(np.float32)
H, W = mask.shape
rr, cc = np.nonzero(mask)
gx, gz = to_geo(x0 + (cc + .5) * res, z0 + (rr + .5) * res)
P = args.px
gx0, gz0 = np.floor((gx.min() - 0.5) / P) * P, np.floor((gz.min() - 0.5) / P) * P
OW, OH = int(np.ceil((gx.max() + 0.5 - gx0) / P)), int(np.ceil((gz.max() + 0.5 - gz0) / P))
ii, jj = np.meshgrid(np.arange(OW, dtype=np.float64), np.arange(OH, dtype=np.float64))
mx, mz = from_geo(gx0 + (ii + .5) * P, gz0 + (jj + .5) * P)
map_c = ((mx - x0) / res - .5).astype(np.float32)
map_r = ((mz - z0) / res - .5).astype(np.float32)
del ii, jj, mx, mz
remap = lambda a: cv2.remap(a, map_c, map_r, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
on_road = remap(mask)
print(f"layer images {OW}x{OH} at {P * 100:g} cm, map frame turned {al['turn_deg']:.2f} deg", flush=True)

EDGES = np.array([0.0005, 0.002, 0.005, 0.01, 0.02, 0.03])  # m, as rain_swe.py / rain_view3d.py
COLS = ["#cfefff", "#7cc8ff", "#2e86ff", "#1d3fcf", "#8a2be2", "#ff2d95"]
ALPHA = [120, 175, 210, 230, 240, 245]


def write_png(depth, path, min_class=0):
    """depth: metres on the 10 cm grid -> classes on the north-up grid, as a palette PNG (index 0 clear)"""
    d = remap((depth * mask).astype(np.float32)) / np.maximum(on_road, 1e-6)  # kerb water is not thinned by the edge
    k = np.digitize(d, EDGES)  # 0: under the lowest class, 1..6 the classes
    k[(on_road < 0.5) | (k <= min_class)] = 0
    im = Image.fromarray(k.astype(np.uint8), "P")
    pal = [0, 0, 0] + [int(c[i:i + 2], 16) for c in COLS for i in (1, 3, 5)]
    im.putpalette(pal + [0] * (768 - len(pal)))
    im.info["transparency"] = bytes([0] + ALPHA)
    im.save(path, optimize=True, transparency=bytes([0] + ALPHA))
    return k


layers_json = json.loads((args.rain / "layers" / "rain_layers.json").read_text(encoding="utf-8"))
arr = np.load(args.rain / "layers" / "rain_layers.npz")
result = json.loads((args.rain / "rain_result.json").read_text(encoding="utf-8"))
road_m2 = layers_json["road_m2"]
cell = res * res
layers = []
for run in layers_json["runs"]:
    key, rate = run["key"], run["rate_mm_h"]
    hm = arr[f"hmax_{key}"].astype(np.float32)
    write_png(hm, out / f"water_r{key}.png")
    m_ = mask > 0
    layers.append({"id": f"r{key}", "kind": "max", "rate": rate, "img": f"rain/water_r{key}.png",
                   "wet_m2": round(float((hm[m_] >= 0.0005).sum()) * cell, 1),
                   "deep_m2": round(float((hm[m_] >= 0.01).sum()) * cell, 1),
                   "max_cm": round(float(hm[m_].max()) * 100, 1)})
    print(f"  {rate:g} mm/h, deepest over the event: wet {layers[-1]['wet_m2']} m2, 1 cm+ {layers[-1]['deep_m2']} m2", flush=True)
min_class = int(np.digitize(args.after_min_mm / 1000 - 1e-9, EDGES))  # the classes below --after-min-mm are left out
m_ = mask > 0
pools = {r["rate_mm_h"]: arr[f"after_{r['key']}"].astype(np.float32)[m_] >= args.after_min_mm / 1000 for r in layers_json["runs"]}
for ar in sorted(float(r) for r in args.after_rates.split(",")):
    akey = f"{ar:g}".replace(".", "p")
    ha = arr[f"after_{akey}"].astype(np.float32)
    write_png(ha, out / f"water_after{akey}.png", min_class=min_class)
    # the rates that leave the same water behind (the hollows fill up: past some rate the picture no longer changes)
    same = sorted(r for r, p in pools.items() if (p & pools[ar]).sum() >= args.same_iou * max((p | pools[ar]).sum(), 1))
    layers.append({"id": f"after{akey}", "kind": "after", "rate": ar, "rates": same, "img": f"rain/water_after{akey}.png",
                   "min_mm": args.after_min_mm,
                   "pool_m2": round(float((ha[m_] >= args.after_min_mm / 1000).sum()) * cell, 1),
                   "deep_m2": round(float((ha[m_] >= 0.01).sum()) * cell, 1),
                   "max_cm": round(float(ha[m_].max()) * 100, 1)})
    print(f"  after the rain ({ar:g} mm/h, the same from {same}): {layers[-1]['pool_m2']} m2 at {args.after_min_mm:g} mm+", flush=True)

# drains (the grates found in the video; street ends are the edge of the model, not drains) ---------------------------
peaks = {r["key"]: {o["id"]: o for o in r["outlets"]} for r in layers_json["runs"]}
drains = []
for o in result["outlets"]:
    if o["kind"] != "grate":
        continue
    drains.append({"id": o["id"], "xz": [round(o["x"], 2), round(o["z"], 2)],
                   "peak": {f"r{k}": round(p[o["id"]]["peak_l_min"], 1) for k, p in peaks.items()}})

# clips ----------------------------------------------------------------------------------------------------------------
clips = []
for mp4 in args.clip:
    meta = json.loads(mp4.with_suffix(".json").read_text(encoding="utf-8"))
    shutil.copy2(mp4, out / mp4.name)
    poster = mp4.with_name(mp4.stem + "_real.png")
    if poster.exists():
        cv2.imwrite(str(out / (mp4.stem + ".jpg")), cv2.imread(str(poster)), [cv2.IMWRITE_JPEG_QUALITY, 85])
    clips.append({"video": f"rain/{mp4.name}", "poster": f"rain/{mp4.stem}.jpg" if poster.exists() else None,
                  **{k: meta[k] for k in ("label", "cam", "look", "fov_deg", "cam_height_m", "rain_minutes", "after_minutes")},
                  "rate": result["rain_mm_h"]})
    print(f"  clip {mp4.name}: camera at {meta['cam']}", flush=True)

RAIN = {
    "note": "rain_web.py from rain_layers.py: " + layers_json["note"],
    "geo": {"x": round(float(gx0), 4), "z": round(float(gz0), 4), "px": P, "w": OW, "h": OH},
    "classes": [{"mm": float(e * 1000), "color": c} for e, c in zip(EDGES, COLS)],
    "minutes": layers_json["minutes"], "after_minutes": layers_json["after_minutes"],
    "runoff": layers_json["runoff_coefficient"], "road_m2": road_m2,
    "layers": layers, "drains": drains, "clips": clips,
}
(out / "rain.js").write_text("// written by road_3d/rain_web.py\nwindow.RAIN = "
                             + json.dumps(RAIN, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
print("written:", out, flush=True)
