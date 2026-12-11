"""The road viewer page: the walked roads on a map, cut into panels along each road, each panel the whole width of
the road from above, with its cracks counted, measured and graded.

    python -I road_viewer.py --gpsmap gpsmap --pyramid ortho/viewer --out viewer

- Reads gps_map.py's page (<gpsmap>/config.json, or the config inside <gpsmap>/index.html) for the road lines and
  the picture's place on the map, and ortho_pyramid.py's crack layer at full resolution (3 mm a pixel).
- Per tile of the crack layer, with a margin from its neighbours: the crack's centre line (thinned, Zhang-Suen),
  its width there (twice the distance to the crack's edge, less a pixel, averaged over 9 px along the line), and
  its grade by that width: L up to --medium-mm, M up to --high-mm, H above.
- The road band: per line, a straight band between the road's two edges (where the picture reaches across, the
  --edge-pct percentile each side, its median along the line). The page shows the picture inside it only, and only
  cracks inside it count: kerbs, walls and pavements are left out.
- Panels: --panel metres along each road line, the full width of the band. Each crack pixel counts for the nearest
  line within --reach metres. In a panel, centre-line pixels within about a centimetre of each other make one
  crack; a crack's width is the 90th percentile of its widths, its grade by that.
- <out>/crack_sev/<level>/<x>_<y>.webp: the crack layer coloured by grade (L green, M orange, H red), halved by
  the highest grade so cracks stay seen zoomed out.
- <out>/index.html: the page (road_viewer.html filled in). It reads the photo pyramid from <pyramid>, so the
  folders stay side by side as they were made.
- Widths come from a 3 mm picture: a crack one pixel wide reads 3 mm whatever its true width, so L is "one
  pixel". The picture's metres rest on the phone held 1.5 m above the road (about 0.3%).
"""
import argparse, json, math, os, re
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--gpsmap", type=Path, required=True, help="gps_map.py's --out")
ap.add_argument("--pyramid", type=Path, required=True, help="ortho_pyramid.py's output: photo/ and crack/")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--panel", type=float, default=5.0, help="panel length along the road, metres")
ap.add_argument("--medium-mm", type=float, default=10.0, help="wider than this is M (ASTM D6433: 10 mm)")
ap.add_argument("--high-mm", type=float, default=75.0, help="wider than this is H (ASTM D6433: 75 mm)")
ap.add_argument("--reach", type=float, default=7.0, help="metres from a road line that still count for it")
ap.add_argument("--edge-pct", type=float, default=4.0, help="the road band's edges: this percentile of the picture across")
args = ap.parse_args()


def load_config(d: Path) -> dict:
    j = d / "config.json"
    if j.exists():
        return json.loads(j.read_text(encoding="utf-8"))
    h = (d / "index.html").read_text(encoding="utf-8")
    i = h.index("const C = ") + len("const C = ")
    return json.JSONDecoder().raw_decode(h[i:])[0]


C = load_config(args.gpsmap)
S, top, res, W, H = C["tile"], C["levels"] - 1, C["res"], C["width"], C["height"]
x0, z0 = C["x0"], C["z0"]
MED, HIGH = args.medium_mm, args.high_mm
grade = lambda w: 1 + (w > MED) + (w > HIGH)  # 1 L, 2 M, 3 H

# ---- thinning (Zhang-Suen) by look-up table: the 8 neighbours as a code, P2 (north) bit 0, clockwise
W8 = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], np.float32)


def zs_table(step: int) -> np.ndarray:
    t = np.zeros(256, np.uint8)
    for c in range(256):
        p = [(c >> k) & 1 for k in range(8)]
        P2, P3, P4, P5, P6, P7, P8, P9 = p
        B = sum(p)
        A = sum(1 for k in range(8) if p[k] == 0 and p[(k + 1) % 8] == 1)
        ok = (P2 * P4 * P6 == 0 and P4 * P6 * P8 == 0) if step == 0 else (P2 * P4 * P8 == 0 and P2 * P6 * P8 == 0)
        t[c] = 2 <= B <= 6 and A == 1 and ok
    return t


TABLES = [zs_table(0), zs_table(1)]


def thin(m: np.ndarray) -> np.ndarray:
    m = m.copy()
    while True:
        changed = False
        for t in TABLES:
            code = cv2.filter2D(m, cv2.CV_32F, W8, borderType=cv2.BORDER_CONSTANT).astype(np.uint8)
            d = (m == 1) & (t[code] == 1)
            if d.any():
                m[d] = 0
                changed = True
        if not changed:
            return m


# ---- pass 1: per crack tile, the centre line, its width and grade; every crack pixel takes its nearest centre
# line pixel's grade
crack = {}
for p in (args.pyramid / "crack" / str(top)).glob("*.webp"):
    tx, ty = map(int, p.stem.split("_"))
    crack[(tx, ty)] = (cv2.imread(str(p), cv2.IMREAD_UNCHANGED)[..., 3] > 127).astype(np.uint8)
print(f"crack tiles: {len(crack)} at level {top}", flush=True)

M = 48
N4 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32)
ND = np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]], np.float32)
sev_top, U, V, WMM, LEN = {}, [], [], [], []
for (tx, ty), core in crack.items():
    if not core.any():
        continue
    h, w = core.shape
    reg = np.zeros((S + 2 * M, S + 2 * M), np.uint8)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            a = crack.get((tx + dx, ty + dy))
            if a is None:
                continue
            oy, ox = M + dy * S, M + dx * S
            ys, xs = max(0, -oy), max(0, -ox)
            ye, xe = min(a.shape[0], reg.shape[0] - oy), min(a.shape[1], reg.shape[1] - ox)
            if ye > ys and xe > xs:
                reg[oy + ys:oy + ye, ox + xs:ox + xe] = a[ys:ye, xs:xe]
    sk = thin(reg)
    dt = cv2.distanceTransform(reg, cv2.DIST_L2, 5)
    skf = sk.astype(np.float32)
    wpx = np.where(sk == 1, np.maximum(1.0, 2 * dt - 1), 0).astype(np.float32)
    num = cv2.boxFilter(wpx, -1, (9, 9), normalize=False, borderType=cv2.BORDER_CONSTANT)
    den = cv2.boxFilter(skf, -1, (9, 9), normalize=False, borderType=cv2.BORDER_CONSTANT)
    wmm = np.where(sk == 1, num / np.maximum(den, 1), 0) * res * 1000
    gsk = np.where(sk == 1, 1 + (wmm > MED) + (wmm > HIGH), 0).astype(np.uint8)
    sev = np.zeros_like(reg)
    if sk.any():
        _, lab = cv2.distanceTransformWithLabels(1 - sk, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        look = np.zeros(int(lab.max()) + 1, np.uint8)
        look[lab[sk == 1]] = gsk[sk == 1]
        sev = np.where(reg == 1, look[lab], 0).astype(np.uint8)
    sev_top[(tx, ty)] = sev[M:M + h, M:M + w]
    # the centre line in the core: where, how wide, how much length each pixel stands for
    n4 = cv2.filter2D(skf, -1, N4, borderType=cv2.BORDER_CONSTANT)
    nd = cv2.filter2D(skf, -1, ND, borderType=cv2.BORDER_CONSTANT)
    ln = np.where(n4 + nd > 0, (n4 + nd * math.sqrt(2)) / 2, 1.0)
    cs = sk[M:M + h, M:M + w] == 1
    vv, uu = np.nonzero(cs)
    U.append(tx * S + uu); V.append(ty * S + vv)
    WMM.append(wmm[M:M + h, M:M + w][cs]); LEN.append(ln[M:M + h, M:M + w][cs] * res)
U, V, WMM, LEN = (np.concatenate(a) for a in (U, V, WMM, LEN))
print(f"centre lines: {len(U):,} px, {LEN.sum():.1f} m", flush=True)

# ---- the nearest road line point, through a 5 cm grid of labels
lines = C["lines"]
P, owner, jidx, T = [], [], [], []
for i, l in enumerate(lines):
    xz = np.array(l["xz"])
    t = np.gradient(xz, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    P.append(xz); T.append(t); owner.append(np.full(len(xz), i)); jidx.append(np.arange(len(xz)))
P, T, owner, jidx = (np.concatenate(a) for a in (P, T, owner, jidx))
G = 0.05
gw, gh = int(math.ceil(W * res / G)) + 1, int(math.ceil(H * res / G)) + 1
gx = np.clip(((P[:, 0] - x0) / G).astype(int), 0, gw - 1)
gz = np.clip(((P[:, 1] - z0) / G).astype(int), 0, gh - 1)
seed = np.ones((gh, gw), np.uint8)
seed[gz, gx] = 0
gdist, glab = cv2.distanceTransformWithLabels(seed, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
to_pt = np.full(int(glab.max()) + 1, -1)
to_pt[glab[gz, gx]] = np.arange(len(P))


def assign(x, z):
    """Nearest line, arc length along it, offset across it (to the right of forward), and whether within reach."""
    cx = np.clip(((x - x0) / G).astype(int), 0, gw - 1)
    cz = np.clip(((z - z0) / G).astype(int), 0, gh - 1)
    k = to_pt[glab[cz, cx]]
    ok = (gdist[cz, cx] * G <= args.reach) & (k >= 0)
    k = np.where(k >= 0, k, 0)
    dx, dz = x - P[k, 0], z - P[k, 1]
    tx, tz = T[k, 0], T[k, 1]
    li = owner[k]
    step = np.array([l["step"] for l in lines])[li]
    length = np.array([l["length_m"] for l in lines])[li]
    s = np.clip(jidx[k] * step + dx * tx + dz * tz, 0, length - 1e-6)
    across = -tz * dx + tx * dz  # N = (-T_z, T_x): to the right of forward, as the page draws it
    return li, s, across, ok


PL = args.panel
n_pan = [max(1, int(math.ceil(l["length_m"] / PL))) for l in lines]
base = np.r_[0, np.cumsum(n_pan)]

# ---- road area and width per panel, from the photo's alpha at about 5 cm a pixel
drop = max(0, min(top, round(math.log2(0.05 / res))))
lvl, f = top - drop, 2 ** drop
px = res * f
RX, RZ = [], []
for p in (args.pyramid / "photo" / str(lvl)).glob("*.webp"):
    tx, ty = map(int, p.stem.split("_"))
    a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)[..., 3]
    vv, uu = np.nonzero(a > 127)
    RX.append(x0 + (tx * S + uu + 0.5) * px); RZ.append(z0 + (ty * S + vv + 0.5) * px)
RX, RZ = np.concatenate(RX), np.concatenate(RZ)
li, s, across, ok = assign(RX, RZ)
# the road's two edges along each line, as one straight band: in each metre along the line, how far the picture
# reaches to each side (its --edge-pct and 100 - --edge-pct percentiles across), the median of those over the line.
# The picture's own edge is ragged where the views ended and takes in kerbs and walls; the band does not.
edges = []
for i, l in enumerate(lines):
    m = ok & (li == i)
    b, a = s[m].astype(int), across[m]
    lo, hi = [], []
    for k in np.unique(b):
        aa = a[b == k]
        if len(aa) * px * px > 0.5:  # half a square metre of road drawn in that metre
            lo.append(np.percentile(aa, args.edge_pct)); hi.append(np.percentile(aa, 100 - args.edge_pct))
    edges.append((round(float(np.median(lo)), 2), round(float(np.median(hi)), 2)) if lo else (-3.0, 3.0))
EL, ER = np.array([e[0] for e in edges]), np.array([e[1] for e in edges])
inside = lambda li_, t: (t >= EL[li_]) & (t <= ER[li_])
print("road bands:", ", ".join(f"{l['n']}: {e[0]:+.2f} to {e[1]:+.2f} m ({e[1] - e[0]:.1f} m)" for l, e in zip(lines, edges)), flush=True)
ok &= inside(li, across)
pid = base[li] + np.minimum(np.array(n_pan)[li] - 1, (s // PL).astype(int))
road_m2 = np.bincount(pid[ok], minlength=base[-1]) * px * px
print(f"road: {road_m2.sum():.0f} m2 of {len(RX) * px * px:.0f} m2 drawn is within the bands", flush=True)

# ---- the cracks per panel, within the road's band
cx_ = x0 + (U + 0.5) * res
cz_ = z0 + (V + 0.5) * res
cli, cs_, cacross, cok = assign(cx_, cz_)
cok &= inside(cli, cacross)
cpid = base[cli] + np.minimum(np.array(n_pan)[cli] - 1, (cs_ // PL).astype(int))
print(f"centre lines within reach: {LEN[cok].sum():.1f} of {LEN.sum():.1f} m", flush=True)
order = np.argsort(cpid, kind="stable")
starts = np.searchsorted(cpid[order], np.arange(base[-1] + 1))
panels = []
for i, l in enumerate(lines):
    xz = np.array(l["xz"])
    for k in range(n_pan[i]):
        g = base[i] + k
        s0, s1 = k * PL, min(l["length_m"], (k + 1) * PL)
        sel = order[starts[g]:starts[g + 1]]
        sel = sel[cok[sel]]
        t0, t1 = edges[i]
        rec = {"id": f"c{l['n']}_p{k + 1:03d}", "line": i, "k": k, "s0": round(s0, 2), "s1": round(s1, 2),
               "t0": round(float(t0), 2), "t1": round(float(t1), 2), "road_m2": round(float(road_m2[g]), 2),
               "cracks": 0, "H": 0, "M": 0, "L": 0, "length_m": 0.0, "mh_length_m": 0.0, "area_cm2": 0,
               "max_mm": 0.0, "sev": 0, "list": []}
        mid = xz[min(len(xz) - 1, int(round((s0 + s1) / 2 / l["step"])))]
        at = [float(mid[0]), float(mid[1])]
        if len(sel):
            # one crack: centre-line pixels joined at 6 mm a cell, with the next cell
            u2, v2 = U[sel] // 2, V[sel] // 2
            uo, vo = u2.min(), v2.min()
            grid = np.zeros((v2.max() - vo + 1, u2.max() - uo + 1), np.uint8)
            grid[v2 - vo, u2 - uo] = 1
            grid = cv2.dilate(grid, np.ones((3, 3), np.uint8))
            n, lab = cv2.connectedComponents(grid, connectivity=8)
            cid = lab[v2 - vo, u2 - uo]
            best, best_at = 0, None
            for c in np.unique(cid):
                m = cid == c
                length = float(LEN[sel][m].sum())
                if length < 0.05:
                    continue  # specks
                wc = float(np.percentile(WMM[sel][m], 90))
                gr = grade(wc)
                rec["cracks"] += 1
                rec["HML"[3 - gr]] += 1
                rec["length_m"] += length
                rec["mh_length_m"] += length if gr >= 2 else 0.0
                rec["area_cm2"] += float((WMM[sel][m] * LEN[sel][m]).sum()) * 10  # mm x m -> cm2
                rec["max_mm"] = max(rec["max_mm"], wc)
                # the crack itself, for export_package.py: grade, length m, widths mm (p90 graded on, median, max),
                # its box along/across the line (s0, s1, t0, t1, m) and where it is widest (s, t)
                ss, tt, ww = cs_[sel][m], cacross[sel][m], WMM[sel][m]
                j = int(np.argmax(ww))
                rec["list"].append(["LMH"[gr - 1], round(length, 3), round(wc, 1), round(float(np.median(ww)), 1),
                                    round(float(ww[j]), 1), [round(float(v), 3) for v in (ss.min(), ss.max(), tt.min(), tt.max())],
                                    [round(float(ss[j]), 3), round(float(tt[j]), 3)]])
                key = (gr, length)
                if best_at is None or key > best:
                    best, best_at = key, [float(cx_[sel][m].mean()), float(cz_[sel][m].mean())]
                rec["sev"] = max(rec["sev"], gr)
            if best_at:
                at = best_at
        rec["at"] = [round(at[0], 3), round(at[1], 3)]
        for kk in ("length_m", "mh_length_m", "max_mm"):
            rec[kk] = round(rec[kk], 2 if kk != "max_mm" else 1)
        rec["area_cm2"] = int(round(rec["area_cm2"]))
        rec["density"] = round(rec["mh_length_m"] / rec["road_m2"], 3) if rec["road_m2"] > 0.5 else 0.0
        panels.append(rec)
tot = {g: sum(p[g] for p in panels) for g in "HML"}
print(f"panels: {len(panels)} of {PL} m; cracks H {tot['H']}, M {tot['M']}, L {tot['L']}; "
      f"panels graded H {sum(p['sev'] == 3 for p in panels)}, M {sum(p['sev'] == 2 for p in panels)}", flush=True)

# ---- the crack layer coloured by grade, halved by the highest grade
# road_webapp's crack layer colours (PIPE-LINE-ROAD export_package.py LAYER_COLOUR): low green, mid yellow, high red
COL = np.array([[0, 0, 0, 0], [75, 180, 60, 255], [21, 204, 250, 255], [77, 72, 229, 255]], np.uint8)  # BGRA
cur, lw, lh = sev_top, W, H
for level in range(top, -1, -1):
    d = args.out / "crack_sev" / str(level)
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("*.webp"):
        old.unlink()
    bold = res * 2 ** (top - level) >= 0.09
    for (x, y), a in cur.items():
        if bold:
            a = cv2.dilate(a, np.ones((3, 3), np.uint8))
        cv2.imwrite(str(d / f"{x}_{y}.webp"), COL[a], [cv2.IMWRITE_WEBP_QUALITY, 101])
    if level == 0:
        break
    nw, nh = (lw + 1) // 2, (lh + 1) // 2
    nxt = {}
    for (x, y) in {(x // 2, y // 2) for (x, y) in cur}:
        tw, th = min(S, nw - x * S), min(S, nh - y * S)
        quad = np.zeros((th * 2, tw * 2), np.uint8)
        for dx in (0, 1):
            for dy in (0, 1):
                c = cur.get((2 * x + dx, 2 * y + dy))
                if c is not None:
                    quad[dy * S:dy * S + c.shape[0], dx * S:dx * S + c.shape[1]] = c
        small = quad.reshape(th, 2, tw, 2).max(axis=(1, 3))
        if small.any():
            nxt[(x, y)] = small
    cur, lw, lh = nxt, nw, nh
print("graded crack layer: done", flush=True)

# ---- the page
rel = lambda p: Path(os.path.relpath(p.resolve(), args.out.resolve())).as_posix() + "/"
roots = {"photo": args.pyramid / "photo", "crack": args.out / "crack_sev"}
have = {k: {d.name: sorted(q.stem for q in d.glob("*.webp")) for d in r.iterdir() if d.is_dir()} for k, r in roots.items()}
dates = sorted({m.group(1) for c in C["clips"] if (m := re.search(r"(\d{8})", c["clip"]))})
config = {k: C[k] for k in ("origin", "R", "x0", "z0", "res", "width", "height", "levels", "tile", "bounds", "align",
                            "clips", "walk_m", "road_m2", "crack_m2")}
config.update({
    "roots": {k: rel(r) for k, r in roots.items()}, "have": have,
    "lines": [{**{k: l[k] for k in ("n", "clip", "length_m", "step", "xz", "sections")}, "edge": e} for l, e in zip(lines, edges)],
    "panels": panels, "panel_m": PL, "medium_mm": MED, "high_mm": HIGH, "dates": dates,
})
# LaMa's fill (inpaint_road.py) stays on the page when it is rebuilt, as long as its tiles are still there
if (args.out / "index.html").exists() and (args.out / "fill").is_dir():
    old = load_config(args.out)
    if "fill" in old.get("roots", {}):
        config["roots"]["fill"] = old["roots"]["fill"]
        config["have"]["fill"] = old["have"]["fill"]
        config["fill_m2"] = old.get("fill_m2")
        print("LaMa fill layer kept from the page before", flush=True)
html = (Path(__file__).with_name("road_viewer.html").read_text(encoding="utf-8")
        .replace("__CONFIG__", json.dumps(config, ensure_ascii=False, separators=(",", ":"))))
(args.out / "index.html").write_text(html, encoding="utf-8")
print("written:", args.out / "index.html", f"({len(html) / 1e6:.1f} MB)", flush=True)
