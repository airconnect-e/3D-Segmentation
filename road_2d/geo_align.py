"""Put the road on the streets: fit its place on the Earth (a shift and a turn about the walks' middle, and a scale
that is only reported) to the street lines of OpenStreetMap and the roads of Esri's street map, and write the
correction for gps_map.py.

    python -I geo_align.py --map map/road-map.json --walks gpsmap/road.geojson --cache map/streets
                           --out map/geo-align.json

road-map.json's place on the Earth came from the phone's GPS fixes (four decimals, about 11 m), which left the road
turned a few degrees and off by metres. The streets are better than that, and the walks follow the streets.

- The walks: gpsmap/road.geojson made WITHOUT a correction (gps_map.py with no --align), a point every metre.
- OpenStreetMap's ways tagged highway (not footways or paths), from the Overpass API; Esri's World_Street_Map
  tiles at z19, whose roads are white. Both are kept in --cache, fetched once.
- The fit: mean distance of the walk points to OSM's nearest street line plus their mean distance to Esri's
  nearest road, each capped at 6 m; a grid of turns and shifts, then Nelder-Mead. The two maps differ by a metre
  or two from each other: the fit keeps to OSM's lines while staying inside Esri's roads.
- The scale is fitted too and reported, not applied: road-map.json's metres rest on the phone 1.5 m above the
  road, and the streets are a check on that.
"""
import argparse, json, math, time
from pathlib import Path

import cv2
import numpy as np
import requests
from scipy import ndimage, optimize

ap = argparse.ArgumentParser()
ap.add_argument("--map", type=Path, required=True)
ap.add_argument("--walks", type=Path, required=True)
ap.add_argument("--cache", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--picture", type=Path, help="a picture of the fit")
args = ap.parse_args()

doc = json.loads(args.map.read_text(encoding="utf-8"))
geo = json.loads(args.walks.read_text(encoding="utf-8"))
if geo.get("aligned"):
    raise SystemExit("the walks are already corrected: make them again with gps_map.py without --align, then fit")
R = doc["earth_radius_m"]; lat0, lon0 = doc["origin"]["lat"], doc["origin"]["lon"]
coslat = math.cos(math.radians(lat0))


def to_map(lon, lat):
    return math.radians(lon - lon0) * R * coslat, -math.radians(lat - lat0) * R


pts = []
for f in geo["features"]:
    if f["properties"]["kind"] != "walk":
        continue
    for line in f["geometry"]["coordinates"]:
        last = None
        for lon, lat in line:
            p = to_map(lon, lat)
            if last is None or math.dist(p, last) >= 1.0:
                pts.append(p); last = p
P = np.array(pts); centre = P.mean(0)

# ---- the streets, fetched once
args.cache.mkdir(parents=True, exist_ok=True)
lons = [c[0] for f in geo["features"] if f["properties"]["kind"] == "walk" for l in f["geometry"]["coordinates"] for c in l]
lats = [c[1] for f in geo["features"] if f["properties"]["kind"] == "walk" for l in f["geometry"]["coordinates"] for c in l]
m = 0.0007  # about 75 m
S, N, W, E = min(lats) - m, max(lats) + m, min(lons) - m, max(lons) + m
UA = {"User-Agent": "road-map-align/1.0 (one-off script)"}
ways_file = args.cache / "osm_ways.json"
if not ways_file.exists():
    q = f'[out:json][timeout:25];way["highway"]({S},{W},{N},{E});out geom;'
    r = requests.post("https://overpass-api.de/api/interpreter", data={"data": q}, headers=UA, timeout=60)
    r.raise_for_status(); ways_file.write_text(json.dumps(r.json()["elements"]), encoding="utf-8")
ways = json.loads(ways_file.read_text(encoding="utf-8"))
Z = 19; n = 2 ** Z
tile = lambda lat, lon: (int((lon + 180) / 360 * n),
                         int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n))
(x0t, y0t), (x1t, y1t) = tile(N, W), tile(S, E)
for y in range(y0t, y1t + 1):
    for x in range(x0t, x1t + 1):
        p = args.cache / f"esri_{Z}_{x}_{y}.jpg"
        if not p.exists():
            r = requests.get(f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{Z}/{y}/{x}",
                             headers=UA, timeout=30)
            r.raise_for_status(); p.write_bytes(r.content); time.sleep(0.1)

# ---- both as distance maps on one raster, 10 cm a pixel
RES = 0.1
lo = P.min(0) - 80; hi = P.max(0) + 80
Wd, Hd = int((hi[0] - lo[0]) / RES) + 1, int((hi[1] - lo[1]) / RES) + 1
to_px = lambda xz: np.stack([(xz[:, 0] - lo[0]) / RES, (xz[:, 1] - lo[1]) / RES], -1)
osm = np.zeros((Hd, Wd), np.uint8)
for w in ways:
    if w["tags"].get("highway") in ("footway", "path", "steps", "cycleway", "pedestrian", "corridor"):
        continue
    xz = np.array([to_map(g["lon"], g["lat"]) for g in w["geometry"]])
    cv2.polylines(osm, [np.round(to_px(xz)).astype(np.int32)], False, 1, 1)
mosaic = np.zeros(((y1t - y0t + 1) * 256, (x1t - x0t + 1) * 256, 3), np.uint8)
for y in range(y0t, y1t + 1):
    for x in range(x0t, x1t + 1):
        mosaic[(y - y0t) * 256:(y - y0t + 1) * 256, (x - x0t) * 256:(x - x0t + 1) * 256] = cv2.imread(str(args.cache / f"esri_{Z}_{x}_{y}.jpg"))
white = (mosaic.min(-1) >= 248).astype(np.uint8)
gx, gy = np.meshgrid(np.arange(Wd) * RES + lo[0], np.arange(Hd) * RES + lo[1])
glon = lon0 + np.degrees(gx / (R * coslat)); glat = lat0 + np.degrees(-gy / R)
mx = ((glon + 180) / 360 * n - x0t) * 256
my = ((1 - np.log(np.tan(np.radians(glat)) + 1 / np.cos(np.radians(glat))) / np.pi) / 2 * n - y0t) * 256
esri = cv2.remap(white, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_NEAREST, borderValue=0)
d_osm = ndimage.distance_transform_edt(osm == 0) * RES
d_esri = ndimage.distance_transform_edt(esri == 0) * RES
CAP = 6.0


def moved(prm, Q=P):
    dx, dz, deg, s = prm
    t = math.radians(deg); c, si = math.cos(t), math.sin(t)
    q = Q - centre
    return centre + s * np.stack([c * q[:, 0] - si * q[:, 1], si * q[:, 0] + c * q[:, 1]], -1) + [dx, dz]


def dist(prm, dmap, order=1):
    px = to_px(moved(prm))
    return ndimage.map_coordinates(dmap, [px[:, 1], px[:, 0]], order=order, mode="constant", cval=CAP)


def loss(prm):
    return np.minimum(dist(prm, d_osm), CAP).mean() + np.minimum(dist(prm, d_esri), CAP).mean()


best = (1e9, None)
for deg in np.arange(-10, 10.01, 0.5):
    for dx in np.arange(-25, 25.01, 1.0):
        q = moved((dx, 0, deg, 1.0))
        dz = np.arange(-25, 25.01, 1.0)
        px = (q[None, :, 0] - lo[0]) / RES + 0 * dz[:, None]; pz = (q[None, :, 1] + dz[:, None] - lo[1]) / RES
        lo_ = (np.minimum(ndimage.map_coordinates(d_osm, [pz.ravel(), px.ravel()], order=0, mode="constant", cval=CAP), CAP)
               + np.minimum(ndimage.map_coordinates(d_esri, [pz.ravel(), px.ravel()], order=0, mode="constant", cval=CAP), CAP))
        l = lo_.reshape(pz.shape).mean(1)
        i = int(l.argmin())
        if l[i] < best[0]:
            best = (l[i], (dx, dz[i], deg))
x0 = np.array(best[1], float)
fit = optimize.minimize(lambda p: loss((*p, 1.0)), x0, method="Nelder-Mead",
                        options={"initial_simplex": [x0, x0 + [0.5, 0, 0], x0 + [0, 0.5, 0], x0 + [0, 0, 0.3]],
                                 "xatol": 0.005, "fatol": 1e-5, "maxiter": 4000})
x1 = np.array([*fit.x, 1.0])
scaled = optimize.minimize(lambda p: loss(p), x1, method="Nelder-Mead",
                           options={"initial_simplex": [x1, x1 + [0.5, 0, 0, 0], x1 + [0, 0.5, 0, 0], x1 + [0, 0, 0.3, 0],
                                                        x1 + [0, 0, 0, 0.01]], "xatol": 0.001, "fatol": 1e-6, "maxiter": 6000})
prm = (*fit.x, 1.0)
report = {}
for name, dmap in (("osm_line", d_osm), ("esri_road", d_esri)):
    b, a, s_ = dist((0, 0, 0, 1), dmap), dist(prm, dmap), dist(scaled.x, dmap)
    report[name] = {"median_before_m": round(float(np.median(b)), 2), "median_after_m": round(float(np.median(a)), 2),
                    "within_2m_before": round(float(np.mean(b < 2)), 3), "within_2m_after": round(float(np.mean(a < 2)), 3),
                    "median_with_scale_m": round(float(np.median(s_)), 2)}
    print(f"{name}: median {report[name]['median_before_m']} -> {report[name]['median_after_m']} m, "
          f"within 2 m {report[name]['within_2m_before']:.0%} -> {report[name]['within_2m_after']:.0%}", flush=True)
out = {
    "note": "A correction of road-map.json's place on the Earth, fitted to the streets (geo_align.py). A map point p "
            "(x, z) goes to centre + scale * Rot(turn) (p - centre) + (dx, dz), Rot(t) = [[cos t, -sin t], [sin t, "
            "cos t]] on (x, z), and that through road-map.json's formula to lat/lon. The scale is 1: the fitted one is "
            "only reported.",
    "centre": [round(float(v), 3) for v in centre], "dx": round(float(fit.x[0]), 3), "dz": round(float(fit.x[1]), 3),
    "turn_deg": round(float(fit.x[2]), 3), "scale": 1.0, "scale_if_fitted": round(float(scaled.x[3]), 4),
    "fit": report, "walk_points": len(P),
    "reference": "OpenStreetMap ways (Overpass API) and Esri World_Street_Map z19, fetched "
                 + time.strftime("%Y-%m-%d", time.localtime(ways_file.stat().st_mtime)),
}
args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(f"correction: dx {out['dx']:+.2f} m, dz {out['dz']:+.2f} m, turn {out['turn_deg']:+.2f} deg; "
      f"scale if fitted {out['scale_if_fitted']}", flush=True)

if args.picture:
    img = np.full((Hd, Wd, 3), 255, np.uint8)
    img[esri > 0] = (200, 225, 245)
    img[cv2.dilate(osm, np.ones((5, 5), np.uint8)) > 0] = (90, 90, 90)
    for p_, col in (((0, 0, 0, 1), (0, 0, 230)), (prm, (0, 170, 0))):
        for x, y in np.round(to_px(moved(p_))).astype(int):
            cv2.circle(img, (x, y), 4, col, -1)
    k = int(80 / RES) - 150
    cv2.imwrite(str(args.picture), cv2.resize(img[k:Hd - k, k:Wd - k], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
