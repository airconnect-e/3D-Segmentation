"""Put the road on a real map: the five walk clips' paths in GPS coordinates, a line along each road, the road's
outline and the sections, as one page (Leaflet) with a GPX and a GeoJSON of it. A click on a road's line opens the
top-view picture (ortho_pyramid.py's pyramid) of that road, straightened along the line into an upright strip.

    python -I gps_map.py --road colmap/zip/ba2 --map map/road-map.json --manifest frames_manifest.csv
                         --pyramid ortho/viewer --out gpsmap

- The map frame of road-map.json (x east, y up, z south, metres) gives lat/lon by its own formula; a camera's
  centre c in the road model is M[:3, :3] c + M[:3, 3] there, M = model_to_map.
- A clip's path is its frames' camera centres in order, split where frames are missing for more than --gap metres.
  Times: the clip's name is when recording started, local time (--utc-offset hours), plus the frame's time.
- The outline: where the top-view picture has road, from its pyramid level at about 5 cm, smoothed by --smooth and
  simplified to --simplify. The page draws it filled, as a map draws a road.
- <out>/crack_map/: the crack pyramid halved by the maximum instead of the mean, so cracks stay seen zoomed out.
- Positions on the Earth are only as good as road-map.json's GPS fit (the phone's fixes, about 11 m); the shapes and
  distances within the road are much better.
- <out>/index.html shows the picture by reading the pyramid in <pyramid>, so the two folders stay side by side
  (the page refers to it by a relative path).
"""
import argparse, csv, json, math, os, re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from scipy import ndimage
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("--road", type=Path, required=True)
ap.add_argument("--map", type=Path, required=True)
ap.add_argument("--manifest", type=Path, required=True)
ap.add_argument("--pyramid", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--gap", type=float, default=3.0)
ap.add_argument("--simplify", type=float, default=0.08, help="metres")
ap.add_argument("--smooth", type=float, default=0.2, help="the outline's smoothing, metres (gaussian sigma)")
ap.add_argument("--utc-offset", type=float, default=7.0)
ap.add_argument("--align", type=Path, help="geo-align.json from geo_align.py: the road's place on the Earth fitted to the streets")
args = ap.parse_args()

doc = json.loads(args.map.read_text(encoding="utf-8"))
pyr = json.loads((args.pyramid / "pyramid.json").read_text(encoding="utf-8"))
R = doc["earth_radius_m"]; lat0, lon0 = doc["origin"]["lat"], doc["origin"]["lon"]
coslat = math.cos(math.radians(lat0))
M = np.array(doc["model_to_map"])


A = json.loads(args.align.read_text(encoding="utf-8")) if args.align else None
if A:
    t = math.radians(A["turn_deg"]); ct, st = math.cos(t), math.sin(t)
    print(f"aligned to the streets: dx {A['dx']:+.2f} m, dz {A['dz']:+.2f} m, turn {A['turn_deg']:+.2f} deg", flush=True)


def latlon(x, z):
    if A:  # the correction, in the map frame, before road-map.json's formula
        qx, qz = x - A["centre"][0], z - A["centre"][1]
        x = A["centre"][0] + A["scale"] * (ct * qx - st * qz) + A["dx"]
        z = A["centre"][1] + A["scale"] * (st * qx + ct * qz) + A["dz"]
    return lat0 + math.degrees(-z / R), lon0 + math.degrees(x / (R * coslat))


# ---- the paths
times = {}
with args.manifest.open(encoding="utf-8") as f:
    for row in csv.DictReader(f):
        times[row["image"]] = (row["source_video"], float(row["timestamp_seconds"]))
road = pycolmap.Reconstruction(str(args.road))
by_clip = {}
for im in road.images.values():
    if im.has_pose and im.name in times:
        clip, t = times[im.name]
        by_clip.setdefault(clip, []).append((t, M[:3, :3] @ im.projection_center() + M[:3, 3]))
tz = timezone(timedelta(hours=args.utc_offset))
COLOURS = ["#4cc9ff", "#ff5fd2", "#a6ff4d", "#ff9f1c", "#b49bff"]
features, clips, gpx_trk = [], [], []
for k, clip in enumerate(sorted(by_clip)):
    pts = sorted(by_clip[clip], key=lambda p: p[0])
    m = re.search(r"(\d{8})_(\d{6})", clip)
    start = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=tz)
    segs, seg, length = [], [], 0.0
    for i, (t, p) in enumerate(pts):
        if seg:
            step = math.hypot(p[0] - pts[i - 1][1][0], p[2] - pts[i - 1][1][2])
            if step > args.gap:
                segs.append(seg); seg = []
            else:
                length += step
        seg.append((t, p))
    segs.append(seg)
    segs = [s for s in segs if len(s) > 1]
    n = k + 1
    lines = [[[round(v, 7) for v in latlon(p[0], p[2])[::-1]] for t, p in s] for s in segs]  # GeoJSON: lon, lat
    info = {"n": n, "clip": clip, "colour": COLOURS[k % len(COLOURS)], "length_m": round(length, 1),
            "start": (start + timedelta(seconds=pts[0][0])).strftime("%H:%M:%S"),
            "seconds": round(pts[-1][0] - pts[0][0], 1), "frames": len(pts)}
    clips.append(info)
    features.append({"type": "Feature", "properties": {"kind": "walk", **info},
                     "geometry": {"type": "MultiLineString", "coordinates": lines}})
    trk = [f'  <trk>\n    <name>คลิป {n} ({clip.rsplit(".", 1)[0]})</name>']
    for s in segs:
        trk.append("    <trkseg>")
        for t, p in s:
            la, lo = latlon(p[0], p[2])
            when = (start + timedelta(seconds=t)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            trk.append(f'      <trkpt lat="{la:.7f}" lon="{lo:.7f}"><time>{when}</time></trkpt>')
        trk.append("    </trkseg>")
    trk.append("  </trk>")
    gpx_trk.append("\n".join(trk))
print("paths:", ", ".join(f"{c['n']}: {c['length_m']} m" for c in clips), flush=True)

# ---- the road lines: one a clip, along the road it walked (out and back made one), every STEP metres in the
# map frame before any --align; forward is the way the walk set off. The page draws these on the map and, along
# them, the top-view picture straightened into a strip.
STEP = 0.25
road_lines = []
for k, clip in enumerate(sorted(by_clip)):
    xz = np.array([[p[0], p[2]] for _, p in sorted(by_clip[clip], key=lambda q: q[0])])
    c = xz.mean(0)
    a = np.linalg.svd(xz - c, full_matrices=False)[2][0]
    u = (xz - c) @ a
    if abs(u[0] - u.max()) < abs(u[0] - u.min()):
        a = -a; u = -u
    b = np.array([-a[1], a[0]]); v = (xz - c) @ b
    # across the road: the median of each metre along it, smoothed over a few metres
    edges = np.arange(u.min(), u.max() + 1.0, 1.0)
    which = np.digitize(u, edges) - 1
    full = [i for i in range(len(edges) - 1) if (which == i).any()]
    ub = np.array([u[which == i].mean() for i in full])
    vb = ndimage.gaussian_filter1d(np.array([np.median(v[which == i]) for i in full]), 3, mode="nearest")
    pts2 = c + ub[:, None] * a + vb[:, None] * b
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(pts2, axis=0).T))]
    arc = np.arange(0, run[-1], STEP)
    line = np.stack([np.interp(arc, run, pts2[:, 0]), np.interp(arc, run, pts2[:, 1])], -1)
    tang = np.gradient(line, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    near = []
    for key, sec in doc["sections"].items():
        q = np.array([sec["x"], sec["z"]]); i = int(np.argmin(np.hypot(*(line - q).T)))
        d = q - line[i]; fw = tang[i]; side = np.array([-fw[1], fw[0]])
        if abs(d @ side) < 6 and np.hypot(*d) < 6:
            near.append({"n": int(key), "s": round(i * STEP + float(d @ fw), 2), "t": round(float(d @ side), 2)})
    road_lines.append({"n": k + 1, "clip": clip, "colour": COLOURS[k % len(COLOURS)], "length_m": round(float(arc[-1]), 1),
                       "step": STEP, "xz": line.round(3).tolist(), "sections": near})
    features.append({"type": "Feature", "properties": {"kind": "line", "n": k + 1, "clip": clip,
                                                       "length_m": round(float(arc[-1]), 1)},
                     "geometry": {"type": "LineString",
                                  "coordinates": [[round(v_, 7) for v_ in latlon(x, z)[::-1]] for x, z in line[::4]]}})
print("road lines:", ", ".join(f"{l['n']}: {l['length_m']} m ({len(l['sections'])} sections)" for l in road_lines), flush=True)

# ---- cracks along the lines: the crack area in each metre of each line, from the full-resolution crack mask
# (ortho_pyramid.py's crack_full/), counted in cells of 4 x 4 pixels (1.2 cm at 3 mm). A cell counts once, for the
# nearest line, if that is within 5 m. The page colours the lines by it.
FT, B = pyr.get("crack_full_tile", 2048), 4
fpx = pyr["res_m"] * B
xs, zs, ws = [], [], []
for p in (args.pyramid / "crack_full").glob("*.png"):
    tc, tr = map(int, p.stem.split("_"))
    m_ = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0
    if not m_.any():
        continue
    m_ = np.pad(m_, ((0, -m_.shape[0] % B), (0, -m_.shape[1] % B)))
    share = m_.reshape(m_.shape[0] // B, B, m_.shape[1] // B, B).mean(axis=(1, 3))
    vv, uu = np.nonzero(share)
    xs.append(pyr["x0"] + (tc * FT / B + uu + 0.5) * fpx); zs.append(pyr["z0"] + (tr * FT / B + vv + 0.5) * fpx)
    ws.append(share[vv, uu])
cx_ = np.c_[np.concatenate(xs), np.concatenate(zs)]; cw_ = np.concatenate(ws)
lv = "full"
owner_line = np.concatenate([np.full(len(l["xz"]), i) for i, l in enumerate(road_lines)])
owner_j = np.concatenate([np.arange(len(l["xz"])) for l in road_lines])
dist_, idx_ = cKDTree(np.concatenate([np.array(l["xz"]) for l in road_lines])).query(cx_)
near_ = dist_ <= 5.0
for i, l in enumerate(road_lines):
    sel = near_ & (owner_line[idx_] == i)
    area = np.zeros(int(math.ceil(l["length_m"])) + 1)
    np.add.at(area, np.minimum(len(area) - 1, (owner_j[idx_[sel]] * STEP).astype(int)), cw_[sel] * fpx * fpx * 1e4)
    l["crack_cm2"] = [int(round(v)) for v in area]  # cm2 in each metre along the line
for f_ in features:
    if f_["properties"]["kind"] == "line":
        f_["properties"]["crack_cm2_per_m"] = road_lines[f_["properties"]["n"] - 1]["crack_cm2"]
print(f"cracks along the lines: {cw_[near_].sum() * fpx * fpx:.2f} of {cw_.sum() * fpx * fpx:.2f} m2, from level {lv} "
      f"({fpx * 100:.1f} cm)", flush=True)

# ---- the sections
wpt = []
for k, s in sorted(doc["sections"].items(), key=lambda kv: int(kv[0])):
    la, lo = latlon(s["x"], s["z"])
    features.append({"type": "Feature", "properties": {"kind": "section", "n": int(k), "clip": s["clip"],
                                                       "approximate": bool(s.get("approximate"))},
                     "geometry": {"type": "Point", "coordinates": [round(lo, 7), round(la, 7)]}})
    wpt.append(f'  <wpt lat="{la:.7f}" lon="{lo:.7f}"><name>หลุม {k}</name></wpt>')

# ---- the outline, from the pyramid level nearest 5 cm a pixel
W, H, res, levels, S = pyr["width"], pyr["height"], pyr["res_m"], pyr["levels"], pyr["tile"]
drop = max(0, min(levels - 1, round(math.log2(0.05 / res))))
L, f = levels - 1 - drop, 2 ** drop
lw, lh = math.ceil(W / f), math.ceil(H / f)
alpha = np.zeros((lh, lw), np.uint8)
for p in (args.pyramid / "photo" / str(L)).glob("*.webp"):
    x, y = map(int, p.stem.split("_"))
    a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)[..., 3]
    alpha[y * S:y * S + a.shape[0], x * S:x * S + a.shape[1]] = a
px = res * f
# smooth: the picture's edge is ragged where the views ended, a map's edge is not
mask = (cv2.GaussianBlur((alpha > 127).astype(np.float32), (0, 0), args.smooth / px) > 0.5).astype(np.uint8)
contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
polys = []
if hier is not None:
    def ring(c):
        c = cv2.approxPolyDP(c, args.simplify / px, True)[:, 0, :]
        r = [[round(v, 7) for v in latlon(pyr["x0"] + (u + 0.5) * px, pyr["z0"] + (v + 0.5) * px)[::-1]] for u, v in c]
        return r + r[:1]
    for i, c in enumerate(contours):
        if hier[0][i][3] != -1 or cv2.contourArea(c) * px * px < 2.0:
            continue  # holes are taken with their outer ring; specks are left out
        rings = [ring(c)]
        j = hier[0][i][2]
        while j != -1:
            if cv2.contourArea(contours[j]) * px * px >= 1.0:
                rings.append(ring(contours[j]))
            j = hier[0][j][0]
        if all(len(r) >= 4 for r in rings):
            polys.append(rings)
features.append({"type": "Feature", "properties": {"kind": "road", "area_m2": pyr["road_drawn_m2"]},
                 "geometry": {"type": "MultiPolygon", "coordinates": polys}})
print(f"outline: {len(polys)} parts, {sum(len(r) for p in polys for r in p)} points, from level {L} ({px * 100:.1f} cm)", flush=True)

# ---- the files
geo = {"type": "FeatureCollection", "name": "road_walk", "aligned": A is not None,
       "note": ("Positions fitted to the streets of OpenStreetMap and Esri's street map (geo-align.json), which differ "
                "from each other by 1-2 m" if A else "Positions from road-map.json's fit to the phone's GPS fixes (about 11 m)")
               + "; shapes and distances within the road are good to centimetres, scale assuming the phone 1.5 m above the road.",
       "features": features}
gpx = ('<?xml version="1.0" encoding="UTF-8"?>\n'
       '<gpx version="1.1" creator="road_walk gps_map.py" xmlns="http://www.topografix.com/GPX/1/1">\n'
       + "\n".join(wpt) + "\n" + "\n".join(gpx_trk) + "\n</gpx>\n")
args.out.mkdir(parents=True, exist_ok=True)
(args.out / "road.geojson").write_text(json.dumps(geo, ensure_ascii=False), encoding="utf-8")
(args.out / "walk.gpx").write_text(gpx, encoding="utf-8")

# ---- the cracks for the map: the crack pyramid again, but halved by the most of each 2 x 2 rather than the mean,
# so that a crack stays on the map when it is narrower than a pixel there
RED = (59, 59, 255, 255)  # BGRA, the page's red
top = levels - 1
current = {}
for p in (args.pyramid / "crack" / str(top)).glob("*.webp"):
    x, y = map(int, p.stem.split("_"))
    current[(x, y)] = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)[..., 3]
lw, lh = W, H
for level in range(top, -1, -1):
    d = args.out / "crack_map" / str(level); d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("*.webp"):
        old.unlink()
    # from about 10 cm a pixel, a crack is drawn a pixel wider each side: seen with the whole road in view
    bold = res * 2 ** (top - level) >= 0.09
    for (x, y), a in current.items():
        if bold:
            a = cv2.dilate(a, np.ones((3, 3), np.uint8))
        img = np.zeros(a.shape + (4,), np.uint8); img[a > 0] = RED
        cv2.imwrite(str(d / f"{x}_{y}.webp"), img, [cv2.IMWRITE_WEBP_QUALITY, 101])
    if level == 0:
        break
    nw, nh = (lw + 1) // 2, (lh + 1) // 2
    nxt = {}
    for (x, y) in {(x // 2, y // 2) for (x, y) in current}:
        tw, th = min(S, nw - x * S), min(S, nh - y * S)
        quad = np.zeros((th * 2, tw * 2), np.uint8)
        for dx in (0, 1):
            for dy in (0, 1):
                c = current.get((2 * x + dx, 2 * y + dy))
                if c is not None:
                    quad[dy * S:dy * S + c.shape[0], dx * S:dx * S + c.shape[1]] = c
        small = quad.reshape(th, 2, tw, 2).max(axis=(1, 3))
        if small.any():
            nxt[(x, y)] = small
    current, lw, lh = nxt, nw, nh
print("crack map: done", flush=True)

# the pictures' pyramids, as the page reads them: where they are, their size, their place on the map, which tiles exist
rel = lambda p: Path(os.path.relpath(p.resolve(), args.out.resolve())).as_posix() + "/"
have, roots = {}, {"photo": args.pyramid / "photo", "crack": args.out / "crack_map"}
for kind, root in roots.items():
    have[kind] = {}
    for d in root.iterdir():
        if d.is_dir():
            have[kind][d.name] = sorted(p.stem for p in d.glob("*.webp"))
corners = [latlon(pyr["x0"] + i * W * res, pyr["z0"] + j * H * res) for i in (0, 1) for j in (0, 1)]
n, w = max(c[0] for c in corners), min(c[1] for c in corners)
s_, e = min(c[0] for c in corners), max(c[1] for c in corners)
config = {
    "origin": doc["origin"], "R": R, "x0": pyr["x0"], "z0": pyr["z0"], "res": res, "width": W, "height": H,
    "levels": levels, "tile": S, "bounds": [[s_, w], [n, e]],
    "align": {k: A[k] for k in ("centre", "dx", "dz", "turn_deg", "scale")} if A else None,
    "roots": {kind: rel(root) for kind, root in roots.items()}, "have": have, "clips": clips,
    "lines": road_lines, "geojson": geo, "gpx": gpx,
    "walk_m": round(sum(c["length_m"] for c in clips)), "road_m2": round(pyr["road_drawn_m2"]),
    "crack_m2": pyr["crack_m2"],
}
html = (Path(__file__).with_name("gps_map.html").read_text(encoding="utf-8")
        .replace("__CONFIG__", json.dumps(config, ensure_ascii=False, separators=(",", ":"))))
(args.out / "index.html").write_text(html, encoding="utf-8")
(args.out / "config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")  # for road_viewer.py
print("written:", args.out / "index.html", f"({len(html) / 1e6:.1f} MB)", flush=True)
