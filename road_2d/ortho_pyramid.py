"""Turn ortho_road.py's tiles into a zoomable picture, an overview, and the crack map.

    python -I ortho_pyramid.py <tiles folder> <out folder> [--thr 0.16] [--low 0.10] [--min-area-cm2 2]
                               [--dark-k 1.5] [--dark-min 10] [--no-narrow] [--overview-step 8]
                               [--map road-map.json] [--only-cracks] [--viewer-only]

- cracks, in two steps. Per tile, with a margin borrowed from the neighbours so that a crack crossing a border is
  judged whole.
  1. where: the blended probability passes --low and its region reaches --thr somewhere (hysteresis, as
     edge_crack_video.py does) and covers at least --min-area-cm2. The detector paints a band about 2.5 times as
     wide as the crack (it was taught on datasets that draw cracks wide), and blending several frames widens it a
     little more, so this region is about 3 times the crack.
  2. the crack itself, inside that region: the pixels darker than the sound road around the region, by more than
     --dark-k times that road's own spread and at least --dark-min grey levels (the sound road: the road outside
     the region, averaged at 3.6 cm, or 12 or 36 cm where there is none that near). Gaps of a pixel are closed,
     and pieces under 1.1 cm2 dropped. --no-narrow keeps step 1 alone, as before.
- <out>/crack_full/<col>_<row>.png: the crack mask at full resolution, per orthophoto tile.
- <out>/photo/<level>/<x>_<y>.webp and <out>/crack/<level>/<x>_<y>.webp: a Deep Zoom pyramid of 512 px tiles
  (level 0 is 1 x 1 px, the last is full resolution), the crack layer red and transparent elsewhere; tiles with
  nothing in them are not written. The photo is halved by the mean; the crack layer by the most of each 2 x 2, so
  that a crack narrower than a pixel stays seen as a thin line when zoomed out. --only-cracks rebuilds the cracks
  and their pyramid and leaves the photo pyramid as it is.
- <out>/overview.jpg and <out>/overview_cracks.jpg: the whole road at --overview-step times the resolution.
- <out>/pyramid.json: the sizes, levels and resolution; <out>/index.html: a viewer (OpenSeadragon), which
  works from the folder as it is (file://) or served.
"""
import argparse, json, math
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

ap = argparse.ArgumentParser()
ap.add_argument("tiles", type=Path); ap.add_argument("out", type=Path)
ap.add_argument("--thr", type=float, default=0.16)
ap.add_argument("--low", type=float, default=0.10)
ap.add_argument("--min-area-cm2", type=float, default=2.0)
ap.add_argument("--dark-k", type=float, default=1.5, help="a crack pixel is darker than the sound road by this many of its spreads")
ap.add_argument("--dark-min", type=float, default=10.0, help="... and by at least this many grey levels")
ap.add_argument("--no-narrow", action="store_true", help="keep the detector's region as the crack (the wide mask of before)")
ap.add_argument("--overview-step", type=int, default=8)
ap.add_argument("--quality", type=int, default=88)
ap.add_argument("--map", type=Path, help="road-map.json: the sections are marked in the viewer")
ap.add_argument("--skip-pyramid", action="store_true")
ap.add_argument("--only-cracks", action="store_true", help="rebuild the cracks and their pyramid; keep the photo pyramid")
ap.add_argument("--viewer-only", action="store_true",
                help="only write index.html again, from <out>/pyramid.json (after the viewer template changed)")
args = ap.parse_args()

meta = json.loads((args.tiles / "ortho.json").read_text(encoding="utf-8"))
W, H, T, res = meta["width"], meta["height"], meta["tile"], meta["res_m"]
tiles = {(t["col"], t["row"]): t for t in meta["tiles"]}
BG = (24, 22, 26)
min_px = args.min_area_cm2 / 1e4 / (res * res)
S = 512  # the pyramid's tile size
levels = math.ceil(math.log2(max(W, H))) + 1


def write_viewer(crack_m2, road_m2):
    sections = []
    if args.map:
        doc = json.loads(args.map.read_text(encoding="utf-8"))
        for k, v in doc.get("sections", {}).items():
            sections.append({"n": int(k), "x": (v["x"] - meta["x0"]) / res, "y": (v["z"] - meta["z0"]) / res})
    html = (Path(__file__).with_name("ortho_viewer.html").read_text(encoding="utf-8")
            .replace("__CONFIG__", json.dumps({"width": W, "height": H, "tile": S, "levels": levels, "res": res,
                                               "sections": sections, "crack_m2": crack_m2, "road_m2": road_m2})))
    (args.out / "index.html").write_text(html, encoding="utf-8")
    print("viewer:", args.out / "index.html", flush=True)


if args.viewer_only:
    done = json.loads((args.out / "pyramid.json").read_text(encoding="utf-8"))
    write_viewer(done["crack_m2"], round(done["road_drawn_m2"]))
    raise SystemExit


def load(col, row, kind):
    p = args.tiles / f"{col:03d}_{row:03d}{kind}.png"
    return cv2.imread(str(p), cv2.IMREAD_UNCHANGED) if p.exists() else None


def narrow(region, bgr, road):
    """The crack itself inside the detector's region: darker than the sound road around it (see the top)."""
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sound = (road & ~cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)).astype(np.float32)
    bg = np.zeros_like(grey); sd = np.zeros_like(grey); have = np.zeros(grey.shape, bool)
    for cm in (3.6, 12, 36):  # the nearest sound road there is
        sig = cm / 100 / res
        w = cv2.GaussianBlur(sound, (0, 0), sig)
        m = cv2.GaussianBlur(grey * sound, (0, 0), sig) / np.maximum(w, 1e-6)
        v = cv2.GaussianBlur(grey * grey * sound, (0, 0), sig) / np.maximum(w, 1e-6) - m * m
        use = ~have & (w > 0.05)
        bg[use] = m[use]; sd[use] = np.sqrt(np.maximum(v[use], 0)); have |= use
    crack = region & have & (grey < bg - np.maximum(args.dark_min, args.dark_k * sd))
    crack = cv2.morphologyEx(crack.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool) & region
    lab, k = ndimage.label(crack, structure=np.ones((3, 3)))
    if k:
        size = ndimage.sum(crack, lab, range(1, k + 1))
        crack = np.concatenate([[False], size >= 1.1e-4 / (res * res)])[lab]
    return crack


# ---- crack masks, tile by tile with a margin
MARG = 384
crack_dir = args.out / "crack_full"; crack_dir.mkdir(parents=True, exist_ok=True)
total_px = crack_px = region_px = 0
for (col, row), t in tiles.items():
    big = np.zeros((t["h"] + 2 * MARG, t["w"] + 2 * MARG), np.uint8)
    road = np.zeros_like(big)
    photo = np.zeros(big.shape + (3,), np.uint8)
    for dc in (-1, 0, 1):
        for dr in (-1, 0, 1):
            nb = tiles.get((col + dc, row + dr))
            if not nb:
                continue
            p = load(col + dc, row + dr, ".crack"); a = load(col + dc, row + dr, "")
            # where the neighbour lands in the big array
            x0 = MARG + dc * T if dc >= 0 else MARG - nb["w"]
            y0 = MARG + dr * T if dr >= 0 else MARG - nb["h"]
            xs0, ys0 = max(0, x0), max(0, y0)
            xs1, ys1 = min(big.shape[1], x0 + nb["w"]), min(big.shape[0], y0 + nb["h"])
            if xs1 <= xs0 or ys1 <= ys0:
                continue
            big[ys0:ys1, xs0:xs1] = p[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0]
            road[ys0:ys1, xs0:xs1] = a[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0, 3]
            photo[ys0:ys1, xs0:xs1] = a[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0, :3]
    weak = (big > args.low * 255) & (road > 0)
    lab, k = ndimage.label(weak, structure=np.ones((3, 3)))
    if k:
        strong = ndimage.maximum(big, lab, range(1, k + 1)) > args.thr * 255
        size = ndimage.sum(weak, lab, range(1, k + 1))
        keep = np.concatenate([[False], strong & (size >= min_px)])
        region = keep[lab]
    else:
        region = np.zeros_like(weak)
    mask = region if args.no_narrow or not region.any() else narrow(region, photo, road > 0)
    region = region[MARG:MARG + t["h"], MARG:MARG + t["w"]]
    mask = mask[MARG:MARG + t["h"], MARG:MARG + t["w"]]
    cv2.imwrite(str(crack_dir / f"{col:03d}_{row:03d}.png"), mask.astype(np.uint8) * 255)
    a = load(col, row, "")[..., 3] > 0
    total_px += int(a.sum()); crack_px += int((mask & a).sum()); region_px += int((region & a).sum())
print(f"cracks: {crack_px * res * res:.2f} m2 of {total_px * res * res:.0f} m2 of road drawn "
      f"({100 * crack_px / max(total_px, 1):.2f}%); the detector's region {region_px * res * res:.2f} m2", flush=True)


def full_region(x0, y0, w, h, kind):
    """BGRA of the full-resolution picture over a region: kind 'photo' or 'crack'."""
    out = np.zeros((h, w, 4), np.uint8)
    for col in range(x0 // T, (x0 + w - 1) // T + 1):
        for row in range(y0 // T, (y0 + h - 1) // T + 1):
            t = tiles.get((col, row))
            if not t:
                continue
            if kind == "photo":
                img = load(col, row, "")
            else:
                m = cv2.imread(str(crack_dir / f"{col:03d}_{row:03d}.png"), cv2.IMREAD_GRAYSCALE)
                img = np.zeros((t["h"], t["w"], 4), np.uint8); img[m > 0] = (40, 40, 255, 255)
            tx0, ty0 = col * T, row * T
            sx0, sy0 = max(x0, tx0), max(y0, ty0)
            sx1, sy1 = min(x0 + w, tx0 + t["w"]), min(y0 + h, ty0 + t["h"])
            if sx1 > sx0 and sy1 > sy0:
                out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0 - ty0:sy1 - ty0, sx0 - tx0:sx1 - tx0]
    return out


def shrink(img):
    """Half size, alpha-aware (premultiplied)."""
    a = img[..., 3:4].astype(np.float32) / 255
    pre = np.concatenate([img[..., :3].astype(np.float32) * a, a * 255], -1)
    h, w = img.shape[:2]
    pre = cv2.resize(pre, ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)
    al = pre[..., 3:4] / 255
    rgb = np.where(al > 1e-3, pre[..., :3] / np.maximum(al, 1e-3), 0)
    return np.concatenate([rgb, pre[..., 3:4]], -1).clip(0, 255).round().astype(np.uint8)


# ---- the Deep Zoom pyramid
for kind in (() if args.skip_pyramid else ("crack",) if args.only_cracks else ("photo", "crack")):
    top = levels - 1
    lw, lh = W, H
    current = {}  # (x, y) -> tile image at the current level
    nx, ny = math.ceil(lw / S), math.ceil(lh / S)
    d = args.out / kind / str(top); d.mkdir(parents=True, exist_ok=True)
    for y in range(ny):
        for x in range(nx):
            if not any((c, r) in tiles for c in range(x * S // T, ((x + 1) * S - 1) // T + 1) for r in range(y * S // T, ((y + 1) * S - 1) // T + 1)):
                continue
            img = full_region(x * S, y * S, min(S, lw - x * S), min(S, lh - y * S), kind)
            if img[..., 3].any():
                current[(x, y)] = img
    for level in range(top, -1, -1):
        d = args.out / kind / str(level); d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.webp"):  # a tile that is empty now must not stay from an earlier run
            old.unlink()
        for (x, y), img in current.items():
            if kind == "photo":
                cv2.imwrite(str(d / f"{x}_{y}.webp"), img, [cv2.IMWRITE_WEBP_QUALITY, args.quality])
            else:
                cv2.imwrite(str(d / f"{x}_{y}.webp"), img, [cv2.IMWRITE_WEBP_QUALITY, 101])
        if level == 0:
            break
        nw, nh = (lw + 1) // 2, (lh + 1) // 2
        nxt = {}
        for (x, y) in {(x // 2, y // 2) for (x, y) in current}:
            tw, th = min(S, nw - x * S), min(S, nh - y * S)
            quad = np.zeros((th * 2, tw * 2, 4), np.uint8)
            for dx in (0, 1):
                for dy in (0, 1):
                    c = current.get((2 * x + dx, 2 * y + dy))
                    if c is not None:
                        quad[dy * S:dy * S + c.shape[0], dx * S:dx * S + c.shape[1]] = c
            if kind == "photo":
                small = shrink(quad)[:th, :tw]
            else:  # the most of each 2 x 2: a thin crack stays a line
                small = quad.reshape(th, 2, tw, 2, 4).max(axis=(1, 3))
            if small[..., 3].any():
                nxt[(x, y)] = small
        current, lw, lh = nxt, nw, nh
    print(f"{kind}: {levels} levels", flush=True)

# ---- overviews
step = args.overview_step
ow, oh = math.ceil(W / step), math.ceil(H / step)
over = np.zeros((oh, ow, 4), np.uint8); over_c = np.zeros((oh, ow), np.uint8)
for (col, row), t in tiles.items():
    img = load(col, row, "")
    m = cv2.imread(str(crack_dir / f"{col:03d}_{row:03d}.png"), cv2.IMREAD_GRAYSCALE)
    sw, sh = math.ceil(t["w"] / step), math.ceil(t["h"] / step)
    a = img[..., 3:4].astype(np.float32) / 255
    pre = np.concatenate([img[..., :3] * a, a * 255], -1)
    pre = cv2.resize(pre, (sw, sh), interpolation=cv2.INTER_AREA)
    al = pre[..., 3:4] / 255
    small = np.concatenate([np.where(al > 1e-3, pre[..., :3] / np.maximum(al, 1e-3), 0), pre[..., 3:4]], -1)
    mc = cv2.resize(cv2.dilate(m, np.ones((step // 2 + 1, step // 2 + 1), np.uint8)), (sw, sh), interpolation=cv2.INTER_AREA)
    y0, x0 = t["v0"] // step, t["u0"] // step
    hh, ww = min(sh, oh - y0), min(sw, ow - x0)
    over[y0:y0 + hh, x0:x0 + ww] = small[:hh, :ww].clip(0, 255).round().astype(np.uint8)
    over_c[y0:y0 + hh, x0:x0 + ww] = mc[:hh, :ww]
a = over[..., 3:4].astype(np.float32) / 255
flat = (over[..., :3] * a + np.array(BG, np.float32) * (1 - a)).astype(np.uint8)
cv2.imwrite(str(args.out / "overview.jpg"), flat, [cv2.IMWRITE_JPEG_QUALITY, 90])
cm = (over_c.astype(np.float32) / 255)[..., None] * 0.85
red = (flat * (1 - cm) + np.array((40, 40, 255), np.float32) * cm).astype(np.uint8)
cv2.imwrite(str(args.out / "overview_cracks.jpg"), red, [cv2.IMWRITE_JPEG_QUALITY, 90])
(args.out / "pyramid.json").write_text(json.dumps({
    "width": W, "height": H, "tile": S, "levels": levels, "res_m": res, "x0": meta["x0"], "z0": meta["z0"],
    "crack_m2": round(crack_px * res * res, 2), "road_drawn_m2": round(total_px * res * res, 1),
    "detector_region_m2": round(region_px * res * res, 2), "crack_full_tile": T,
    "thr": args.thr, "low": args.low, "min_area_cm2": args.min_area_cm2,
    "narrow": None if args.no_narrow else {"dark_k": args.dark_k, "dark_min": args.dark_min}}, indent=1), encoding="utf-8")
print(f"overview {ow} x {oh}; written to {args.out}", flush=True)

# ---- the viewer
write_viewer(round(crack_px * res * res, 2), round(total_px * res * res))
