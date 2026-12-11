"""The road viewer's 5 m panels as a package for road_webapp: one run per road line, made by section.

    python -I export_package.py --viewer web/viewer --pyramid web/ortho/viewer --out road2d_package.zip [--fill]

road_webapp (github.com/airconnect-e/road_webapp) takes runs exported by PIPE-LINE-ROAD as a zip of manifest.json and
images (its docs/data-format.md). A run there "made by section" (layout "sections", schema 1-draft) is a drive cut into
stretches of road, each with its GPS path, its crack counts, every crack measured, and an image with a crack layer; the
web shows a section like one scan: a point on the map, a card with its image, and the run's images as one strip.

Here each road line of road_viewer.py is a run and each of its 5 m panels a section:

- the image: the panel straightened along the line, the road band's full width, 3 mm a pixel (--res), from the photo
  pyramid at its finest level. Rows run along the line (row 0 at the panel's start), so the sections stack in order
  in the web's strip; that turns the picture half round from the road viewer's (forward up), so the road's right
  is on the image's left. Where the road was not seen it is grey, or LaMa's fill with --fill (made up: it says so
  nowhere in road_webapp, so it is off unless asked for);
- the crack layer: road_viewer.py's graded crack layer, in PIPE-LINE-ROAD's colours (low green, mid yellow, high red);
- the numbers: road_viewer.py's, crack by crack (its index.html must come from a road_viewer.py that writes them,
  panels[].list); grades by width, low up to --medium-mm, high above --high-mm, sent as bands_mm;
- positions: the line in lat/lon through gps_map.py's fit onto the streets (align);
- times: the clip's start plus the time walked to the panel, the walk taken as even (the frames' own times are not
  kept here).

Patching and joints are not detected in this data: every section says none of them.
"""
import argparse, json, math, sys, zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--viewer", type=Path, required=True, help="road_viewer.py's --out (its index.html and crack_sev/)")
ap.add_argument("--pyramid", type=Path, required=True, help="ortho_pyramid.py's output: photo/")
ap.add_argument("--out", type=Path, required=True, help="the zip to write")
ap.add_argument("--res", type=float, default=0.003, help="metres a pixel of the section images")
ap.add_argument("--fill", action="store_true", help="LaMa's fill where the road was not seen (inpaint_road.py)")
ap.add_argument("--preview-px", type=int, default=256, help="width of each section's preview")
ap.add_argument("--quality", type=int, default=88, help="JPEG quality of the section images")
ap.add_argument("--tz", default="+07:00", help="the clips' time zone")
args = ap.parse_args()

page = (args.viewer / "index.html").read_text(encoding="utf-8")
k = page.index("const C = ") + len("const C = ")
C = json.JSONDecoder().raw_decode(page[k:])[0]
if any("list" not in p for p in C["panels"]):
    sys.exit("index.html has no crack list per panel: run road_viewer.py again first")
if args.fill and "fill" not in C["roots"]:
    sys.exit("--fill: the page has no fill layer (run inpaint_road.py)")

S, top, RES0 = C["tile"], C["levels"] - 1, C["res"]
x0, z0 = C["x0"], C["z0"]
GRADE = {"L": "low", "M": "mid", "H": "high"}
LAYER = {"low": (60, 180, 75, 235), "mid": (250, 204, 21, 235), "high": (229, 72, 77, 235)}  # RGBA, PIPE-LINE-ROAD's

# ---- the map frame (x east, z south, metres) to lat/lon, through the fit onto the streets (as the pages do)
RAD = math.pi / 180
al = C.get("align") or {"centre": [0, 0], "dx": 0, "dz": 0, "turn_deg": 0, "scale": 1}
ct, st, coslat = math.cos(al["turn_deg"] * RAD), math.sin(al["turn_deg"] * RAD), math.cos(C["origin"]["lat"] * RAD)


def latlon(x, z):
    qx, qz = x - al["centre"][0], z - al["centre"][1]
    x1 = al["centre"][0] + al["scale"] * (ct * qx - st * qz) + al["dx"]
    z1 = al["centre"][1] + al["scale"] * (st * qx + ct * qz) + al["dz"]
    return [round(C["origin"]["lat"] - z1 / C["R"] / RAD, 7), round(C["origin"]["lon"] + x1 / (C["R"] * coslat) / RAD, 7)]


# ---- along a line: position and forward direction at arc length s (as the road viewer page)
class Line:
    def __init__(self, l):
        self.n, self.step, self.length = l["n"], l["step"], l["length_m"]
        self.xz = np.array(l["xz"], float)
        t = np.gradient(self.xz, axis=0)
        self.T = t / np.linalg.norm(t, axis=1, keepdims=True)

    def at(self, s):
        """Points and unit forward vectors at arc lengths s (an array), carried on straight past the ends."""
        s = np.asarray(s, float)
        last = len(self.xz) - 1
        f = np.clip(s / self.step, 0, last)
        j = np.minimum(np.floor(f).astype(int), max(0, last - 1))
        r = (f - j)[..., None]
        b = np.minimum(j + 1, last)
        p = self.xz[j] + (self.xz[b] - self.xz[j]) * r
        T = self.T[j] + (self.T[b] - self.T[j]) * r
        T /= np.linalg.norm(T, axis=-1, keepdims=True)
        over = (s - np.clip(s, 0, last * self.step))[..., None]
        return p + T * over, T


# ---- a pyramid level's pixels at map points, sampled from its tiles
class Tiles:
    def __init__(self, root: Path, have: list[str]):
        self.root, self.have, self.cache = root, set(have), {}

    def tile(self, tx, ty):
        key = (tx, ty)
        if key not in self.cache:
            a = None
            if f"{tx}_{ty}" in self.have:
                a = cv2.imread(str(self.root / f"{tx}_{ty}.webp"), cv2.IMREAD_UNCHANGED)
                if a is not None and a.shape[2] == 3:
                    a = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
            if len(self.cache) > 400:
                self.cache.clear()
            self.cache[key] = a
        return self.cache[key]

    def sample(self, X, Z, nearest=False):
        """BGRA at map points X, Z (2D arrays), transparent where there is no tile."""
        u, v = (X - x0) / RES0 - 0.5, (Z - z0) / RES0 - 0.5
        u0, v0 = int(math.floor(u.min())) - 2, int(math.floor(v.min())) - 2
        u1, v1 = int(math.ceil(u.max())) + 3, int(math.ceil(v.max())) + 3
        mosaic = np.zeros((v1 - v0, u1 - u0, 4), np.uint8)
        for ty in range(v0 // S, (v1 - 1) // S + 1):
            for tx in range(u0 // S, (u1 - 1) // S + 1):
                a = self.tile(tx, ty)
                if a is None:
                    continue
                ox, oy = tx * S - u0, ty * S - v0
                ys, xs = max(0, -oy), max(0, -ox)
                ye, xe = min(a.shape[0], mosaic.shape[0] - oy), min(a.shape[1], mosaic.shape[1] - ox)
                if ye > ys and xe > xs:
                    mosaic[oy + ys:oy + ye, ox + xs:ox + xe] = a[ys:ye, xs:xe]
        return cv2.remap(mosaic, (u - u0).astype(np.float32), (v - v0).astype(np.float32),
                         cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def root_of(name):
    return (args.viewer / C["roots"][name]).resolve() / str(top)


photo = Tiles(root_of("photo"), C["have"]["photo"][str(top)])
sev = Tiles(root_of("crack"), C["have"]["crack"][str(top)])
fill = Tiles(root_of("fill"), C["have"]["fill"][str(top)]) if args.fill else None
# road_viewer.py's crack colours (BGR) -> grade 1 low, 2 mid, 3 high
SEV_BGR = {(75, 180, 60): 1, (21, 204, 250): 2, (77, 72, 229): 3}


def jpeg(bgr, q):
    return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def png(rgba):
    return cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_PNG_COMPRESSION, 9])[1].tobytes()


def section_images(line: Line, p: dict):
    """The panel straightened: rows along the line from s0, columns across from the right edge t1 to the left t0."""
    r = args.res
    h, w = max(1, round((p["s1"] - p["s0"]) / r)), max(1, round((p["t1"] - p["t0"]) / r))
    s = p["s0"] + (np.arange(h) + 0.5) * r
    t = p["t1"] - (np.arange(w) + 0.5) * r
    P, T = line.at(s)
    N = np.stack([-T[:, 1], T[:, 0]], axis=1)  # to the right of forward, as road_viewer.py measures across
    X = P[:, 0:1] + N[:, 0:1] * t[None, :]
    Z = P[:, 1:2] + N[:, 1:2] * t[None, :]
    ph = photo.sample(X, Z)
    a = ph[..., 3:4].astype(np.float32) / 255
    ground = np.full(ph.shape[:2] + (3,), 128, np.float32)  # not seen: grey
    if fill is not None:
        fl = fill.sample(X, Z)
        fa = fl[..., 3:4].astype(np.float32) / 255
        ground = fl[..., :3] * fa + ground * (1 - fa)
    img = np.clip(ph[..., :3] * a + ground * (1 - a), 0, 255).astype(np.uint8)
    cs = sev.sample(X, Z, nearest=True)
    g = np.zeros(cs.shape[:2], np.uint8)
    on = cs[..., 3] > 0
    for bgr, gi in SEV_BGR.items():
        g[on & (np.abs(cs[..., :3].astype(int) - bgr).sum(axis=2) < 30)] = gi
    layer = np.zeros(g.shape + (4,), np.uint8)
    for gi, name in ((1, "low"), (2, "mid"), (3, "high")):
        layer[g == gi] = LAYER[name]
    return img, layer, w, h


def preview(img, layer, width):
    a = layer[..., 3:4].astype(np.float32) / 255
    over = img.astype(np.float32) * (1 - a) + layer[..., 2::-1].astype(np.float32) * a  # RGBA -> BGR
    h = max(1, round(img.shape[0] * width / img.shape[1]))
    # grow the cracks before shrinking, so thin ones stay seen
    k = max(1, round(img.shape[1] / width))
    lay = cv2.dilate((layer[..., 3] > 0).astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    grown = cv2.dilate(layer, np.ones((k, k), np.uint8))
    over[lay] = grown[lay][:, 2::-1]
    return jpeg(cv2.resize(over.astype(np.uint8), (width, h), interpolation=cv2.INTER_AREA), 80)


# ---- the runs
date = C["dates"][0] if C["dates"] else None
runs, images = [], 0
with zipfile.ZipFile(args.out, "w", zipfile.ZIP_STORED) as zf:
    for li, l in enumerate(C["lines"]):
        line = Line(l)
        clip = next((c for c in C["clips"] if c["n"] == l["n"]), None)
        day = date or "20000101"
        start = None
        if clip and clip.get("start"):
            start = datetime.strptime(f"{day} {clip['start']}", "%Y%m%d %H:%M:%S").replace(
                tzinfo=timezone(timedelta(hours=int(args.tz[:3]), minutes=int(args.tz[0] + args.tz[4:]))))
        secs = (clip or {}).get("seconds") or 0
        when = lambda s: (start + timedelta(seconds=secs * min(1.0, max(0.0, s / line.length)))).isoformat() if start else None  # noqa: E731
        run_id = f"road2d-{day}-line{l['n']}"
        track = [latlon(*xy) for xy in line.at(np.arange(0, line.length + 1e-6, 1.0))[0]]
        sections, groups = [], []
        pans = [p for p in C["panels"] if p["line"] == li]
        for j, p in enumerate(pans):
            img, layer, w, h = section_images(line, p)
            folder = f"sections/{run_id}/{p['id']}"
            zf.writestr(f"{folder}/image.jpg", jpeg(img, args.quality))
            zf.writestr(f"{folder}/crack.png", png(layer))
            zf.writestr(f"{folder}/preview.jpg", preview(img, layer, args.preview_px))
            images += 3
            ss = np.arange(p["s0"], p["s1"] + 1e-6, 0.5)
            if ss[-1] < p["s1"] - 1e-6:
                ss = np.r_[ss, p["s1"]]
            path = [latlon(*xy) for xy in line.at(ss)[0]]
            cracks = []
            for ci, (gl, length, w90, wmed, wmax, bb, mx) in enumerate(p["list"], 1):
                bs0, bs1, bt0, bt1 = bb
                (cp,), (cT,) = line.at([(bs0 + bs1) / 2])
                tm = (bt0 + bt1) / 2  # the box's middle, across: N = (-T_z, T_x)
                lat, lon = latlon(cp[0] - cT[1] * tm, cp[1] + cT[0] * tm)
                x = int(round((p["t1"] - bt1) / args.res)); y = int(round((bs0 - p["s0"]) / args.res))
                cracks.append({
                    "id": ci, "group": None, "grade": GRADE[gl], "graded_on_mm": w90, "borderline": False,
                    "median_width_mm": wmed, "p95_width_mm": None, "max_width_mm": wmax, "width_reliable": True,
                    "length_mm": round(length * 1000, 1),
                    "bbox": [max(0, x), max(0, y), max(1, int(round((bt1 - bt0) / args.res)) + 1), max(1, int(round((bs1 - bs0) / args.res)) + 1)],
                    "max_point": [int(round((p["t1"] - mx[1]) / args.res)), int(round((mx[0] - p["s0"]) / args.res))],
                    "scan": None, "lat": lat, "lon": lon,
                })
            n = {g: sum(c["grade"] == g for c in cracks) for g in ("low", "mid", "high")}
            worst = "high" if n["high"] else "mid" if n["mid"] else "low" if n["low"] else "none"
            sections.append({
                "id": p["id"], "status": "damaged" if cracks else "clean", "abuts_previous": j > 0,
                "started_at": when(p["s0"]), "ended_at": when(p["s1"]),
                "path": path, "width_px": w, "height_px": h, "length_m": round(p["s1"] - p["s0"], 2),
                "mm_per_pixel": {"x": args.res * 1000, "y": args.res * 1000},
                "crack": {"n": len(cracks), **n, "worst": worst, "max_width_mm": max([c["graded_on_mm"] for c in cracks], default=0.0),
                          "length_mm": round(sum(c["length_mm"] for c in cracks), 1)},
                "patching": {"n": 0, "area_cm2": 0.0}, "joint": {"n": 0, "damaged": None},
                "cracks": cracks, "patches": [],
                "preview": f"{folder}/preview.jpg",
                "view": {"image": f"{folder}/image.jpg", "width": w, "height": h, "layers": {"crack": f"{folder}/crack.png"}},
                # not in PIPE-LINE-ROAD's export: where the panel lies on the road line and the road it holds
                "road2d": {"line": l["n"], "s0": p["s0"], "s1": p["s1"], "t0": p["t0"], "t1": p["t1"], "road_m2": p["road_m2"],
                           "mh_length_m": p["mh_length_m"], "filled": bool(args.fill)},
            })
            print(f"\r{run_id}: {j + 1}/{len(pans)}", end="", flush=True)
        print(flush=True)
        done = sections
        length = lambda st_: round(sum(s["length_m"] for s in done if s["status"] == st_), 1)  # noqa: E731
        by_grade = {g: sum(s["crack"][g] for s in done) for g in ("low", "mid", "high")}
        runs.append({
            "id": run_id, "layout": "sections",
            "name": f"เดินสำรวจ {day[6:]}-{day[4:6]}-{day[:4]} · เส้น {l['n']}" if date else f"เส้น {l['n']}",
            "started_at": when(0) or f"{datetime.now(timezone.utc).isoformat()}",
            "ended_at": when(line.length) or f"{datetime.now(timezone.utc).isoformat()}",
            "camera": "phone-walk-1.5m", "model": "deepcrack crack_detector_1class_best (narrowed), road_2d orthophoto",
            "bands_mm": [C["medium_mm"], C["high_mm"]], "grade_by": "p90-width (road_2d road_viewer.py)",
            "summary": {"sections": len(sections), "damaged": sum(s["status"] == "damaged" for s in sections),
                        "clean": sum(s["status"] == "clean" for s in sections), "failed": 0, "not_inspected_scans": 0,
                        "length_m": {"inspected": round(length("damaged") + length("clean"), 1),
                                     "damaged": length("damaged"), "clean": length("clean")},
                        "crack_groups": 0, "crack_groups_by_grade": {g: 0 for g in ("low", "mid", "high")},
                        "cracks_by_grade": by_grade},
            "quality": {"source": "road_2d orthophoto (3D road model, 5 walk clips)", "clip": l.get("clip"),
                        "road_band_m": [p["t0"], p["t1"]] if pans else None, "fill": "LaMa" if args.fill else None},
            "track": track, "sections": sections, "not_inspected": [], "crack_groups": [],
        })
    manifest = {"schema_version": "1-draft", "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "runs": runs}
    zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False), compress_type=zipfile.ZIP_DEFLATED)

n_sec = sum(len(r["sections"]) for r in runs)
print(f"written: {args.out} ({args.out.stat().st_size / 1e6:.1f} MB): {len(runs)} runs, {n_sec} sections, {images} images", flush=True)
