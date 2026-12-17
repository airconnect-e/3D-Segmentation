"""Rain on the road surface: where the water runs, where it pools, and how much reaches each outlet. A demo of what
the road point cloud can do; the heights' limits are in README.md (slopes along the streets are not reliable yet).

1. Height: road_surface_full.ply in the map frame, measured along the true vertical (--tilt-east/--tilt-south: the
   model's slope error found from vertical lines in the frames), on a --res grid; holes up to car size filled, smoothed.
2. Outlets, --edges:
   all   every edge of the mapped surface lets water out, in --segment metre pieces (side gutters catch it all);
   ends  only where the mapped streets stop (the water runs on beyond the map). The sides are kerbs and the water runs
         along them to the inlets: grates from --outlets ([{"x":..,"z":..,"r":..,"name":..}], map frame) and/or
         --assumed-inlets M (demo only: an inlet at the lowest kerb point of every M metres, until the grates are known).
3. Priority flood from the outlets: every cell gets the outlet it drains to, the cell it drains into, and the level the
   water stands at once the hollows are full (pools). Flow accumulation follows the drainage tree.
4. Inflow per outlet = runoff coefficient x rain intensity x catchment area (rational method, steady rain).

Outputs in <out>: rain_result.json, rain_map.png (catchments, flow lines, pools, outlets), rain_zoom.png (the busiest
outlet up close, with flow arrows), rain_flow.mp4 (raindrops following the flow), rain_flow_<res>.ply/.bin (the road as
points coloured like rain_map, map frame), rain_grid.npz (the grids, for rain_closeup.py).

usage: rain_sim.py <road_surface_full.ply> <road-map.json> <out> [--edges all|ends] [--assumed-inlets 15] [--outlets grates.json]
"""
import argparse, heapq, json, math, shutil, subprocess
from pathlib import Path
import numpy as np, cv2
from scipy import ndimage

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("ply", type=Path); ap.add_argument("map", type=Path); ap.add_argument("out", type=Path)
ap.add_argument("--res", type=float, default=0.1, help="grid cell, metres")
ap.add_argument("--tilt-east", type=float, default=-0.16, help="model slope error toward east, %% (gravity_fit.py)")
ap.add_argument("--tilt-south", type=float, default=-1.06, help="model slope error toward south, %%")
ap.add_argument("--smooth", type=float, default=1.5, help="Gaussian sigma, cells")
ap.add_argument("--fill-holes", type=float, default=30.0, help="unmapped holes smaller than this (m2) are road")
ap.add_argument("--edges", choices=["all", "ends"], default="all", help="which edges let water out (see above)")
ap.add_argument("--segment", type=float, default=5.0, help="--edges all: edge outlet length, metres")
ap.add_argument("--outlets", type=Path, help="grates or other inlets as JSON, map frame")
ap.add_argument("--assumed-inlets", type=float, default=0.0, metavar="M", help="demo only: assumed inlet every M metres of kerb")
ap.add_argument("--rain-mm-h", type=float, default=60.0)
ap.add_argument("--runoff", type=float, default=0.9, help="runoff coefficient (concrete ~0.9)")
ap.add_argument("--pond-mm", type=float, default=3.0, help="water deeper than this counts as a pool")
ap.add_argument("--video-seconds", type=float, default=20.0)
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
doc = json.loads(args.map.read_text(encoding="utf-8"))
res = args.res
rng = np.random.default_rng(3)

# 1. height along the true vertical ------------------------------------------------------------------------------
with open(args.ply, "rb") as f:
    n = offset = 0
    while True:
        line = f.readline(); offset += len(line)
        if line.startswith(b"element vertex"): n = int(line.split()[-1])
        if line.strip() == b"end_header": break
v = np.memmap(args.ply, np.dtype([("p", "<f4", 3), ("c", "u1", 3)]), "r", offset, (n,))
P = np.array(v["p"], np.float64); C = np.array(v["c"])
up = np.array([args.tilt_east / 100, 1.0, args.tilt_south / 100]); up /= np.linalg.norm(up)
h = P @ up
x0, z0 = P[:, 0].min() - 1, P[:, 2].min() - 1
W = int((P[:, 0].max() + 1 - x0) / res) + 1; H = int((P[:, 2].max() + 1 - z0) / res) + 1
k = ((P[:, 2] - z0) / res).astype(np.int64) * W + ((P[:, 0] - x0) / res).astype(np.int64)
cnt = np.bincount(k, minlength=W * H).reshape(H, W)
hsum = np.bincount(k, h, minlength=W * H).reshape(H, W)
ysum = np.bincount(k, P[:, 1], minlength=W * H).reshape(H, W)
rgb = np.stack([np.bincount(k, C[:, a], minlength=W * H) for a in range(3)], -1).reshape(H, W, 3) / np.maximum(cnt, 1)[..., None]
del P, C, h, k
known = cnt >= 3
mask = cv2.morphologyEx(known.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
# fill only small holes (a manhole cover, a parked car): the city blocks inside a loop of streets are holes too
hl, nh = ndimage.label(~mask)
hsize = np.bincount(hl.ravel(), minlength=nh + 1)[1:] * res * res
mask |= np.isin(hl, 1 + np.flatnonzero(hsize < args.fill_holes))
lab, nlab = ndimage.label(mask)
sizes = np.bincount(lab.ravel(), minlength=nlab + 1)[1:]
mask = np.isin(lab, 1 + np.flatnonzero(sizes * res * res >= 20))  # drop scraps under 20 m2
hk = np.where(known, hsum / np.maximum(cnt, 1), 0.0); yk = np.where(known, ysum / np.maximum(cnt, 1), 0.0)


def fill(values, have, region):
    """normalized convolution at growing scales until every cell of region has a value"""
    out = np.where(have, values, 0.0); done = have.copy()
    for s in (2, 6, 20, 60):
        num = cv2.GaussianBlur(np.where(done, out, 0).astype(np.float32), (0, 0), s)
        den = cv2.GaussianBlur(done.astype(np.float32), (0, 0), s)
        new = region & ~done & (den > 1e-3)
        out[new] = num[new] / den[new]; done |= new
    return out


dem = fill(hk, known & mask, mask)
yy = fill(yk, known & mask, mask)  # map-frame y, for the point cloud output
num = cv2.GaussianBlur(np.where(mask, dem, 0).astype(np.float32), (0, 0), args.smooth)
den = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), args.smooth)
dem = np.where(mask, num / np.maximum(den, 1e-6), np.nan)
cells = int(mask.sum())
print(f"grid {W} x {H} at {res} m; road {cells * res * res:.0f} m2 ({(known & mask).sum() / cells * 100:.0f}% measured, rest filled)")

# 2. outlets --------------------------------------------------------------------------------------------------------
outlet = np.full((H, W), -1, np.int64)
outlets = []
contours = [c[:, 0, :] for c in cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0] if len(c) >= 10]


def add(kind, cells, **extra):
    """a new outlet on cells ((n, 2) array of col, row)"""
    oid = len(outlets)
    outlet[cells[:, 1], cells[:, 0]] = oid
    cx, cz = cells.mean(0)
    outlets.append({"id": oid, "kind": kind, **extra, "x": round(float(x0 + (cx + .5) * res), 2), "z": round(float(z0 + (cz + .5) * res), 2)})


def disk(gc, gr, r):
    """road cells within r metres of cell position (gc, gr)"""
    rr = int(np.ceil(r / res)) + 1
    cs, rs = np.meshgrid(np.arange(int(gc) - rr, int(gc) + rr + 2), np.arange(int(gr) - rr, int(gr) + rr + 2))
    ok = ((cs - gc) ** 2 + (rs - gr) ** 2 <= (r / res) ** 2) & (cs >= 0) & (cs < W) & (rs >= 0) & (rs < H)
    cs, rs = cs[ok], rs[ok]
    ok = mask[rs, cs]
    return np.c_[cs[ok], rs[ok]]


def street_ends():
    """kerb cells where the mapped streets stop: around the free ends of the centre-line skeleton. Side branches shorter
    than the street is wide are pruned, so the fork a skeleton makes at a square street end counts as one end."""
    import networkx as nx
    from skimage.morphology import skeletonize
    k = int(2.0 / res) | 1
    sm = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    dt = ndimage.distance_transform_edt(sm)
    sk = skeletonize(sm)
    g = nx.Graph()
    rr, cc = np.nonzero(sk)
    g.add_nodes_from(zip(rr.tolist(), cc.tolist()))
    for r, c in zip(rr.tolist(), cc.tolist()):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            r2, c2 = r + dr, c + dc
            # a diagonal step next to a corner pixel would make a false junction: keep the corner path only
            if r2 < H and 0 <= c2 < W and sk[r2, c2] and not (dr and dc and (sk[r2, c] or sk[r, c2])):
                g.add_edge((r, c), (r2, c2))

    def branch(e, cap):
        """from the free end e to the first junction: (pixels without the junction, the junction or None)"""
        path, prev, cur = [e], None, e
        while len(path) < cap:
            prev, cur = cur, next(m for m in g.neighbors(cur) if m != prev)
            if g.degree(cur) >= 3:
                return path, cur
            path.append(cur)
            if g.degree(cur) == 1:
                break
        return path, None

    while True:
        cut = []
        for e in [n_ for n_, d in g.degree() if d == 1]:
            path, junction = branch(e, int(30 / res))
            if junction is not None and len(path) < 1.5 * dt[junction] + 2.0 / res:
                cut.append(path)
        if not cut:
            break
        for path in cut:
            g.remove_nodes_from(path)
    pts = np.concatenate(contours)
    ends = []
    for e in [n_ for n_, d in g.degree() if d == 1]:
        path, _ = branch(e, int(6 / res))
        rad = 1.2 * max(dt[p] for p in path) + 1.5 / res
        near = pts[(pts[:, 0] - e[1]) ** 2 + (pts[:, 1] - e[0]) ** 2 <= rad ** 2]
        if len(near):
            ends.append(near)
    return ends


if args.edges == "all":
    for c in contours:
        arc = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
        piece = (arc / (args.segment / res)).astype(int)
        for p in np.unique(piece):
            add("edge", c[piece == p])
else:
    for cells_ in street_ends():
        add("street end", cells_)
    if args.assumed_inlets > 0:
        for c in contours:
            arc = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
            piece = (arc / (args.assumed_inlets / res)).astype(int)
            for p in np.unique(piece):
                pts = c[piece == p]
                pts = pts[outlet[pts[:, 1], pts[:, 0]] < 0]
                if len(pts) < 1.0 / res:
                    continue
                lo = pts[np.argmin(dem[pts[:, 1], pts[:, 0]])]
                lx, lz = x0 + (lo[0] + .5) * res, z0 + (lo[1] + .5) * res
                if any(o["kind"] == "assumed inlet" and math.hypot(o["x"] - lx, o["z"] - lz) < 3.0 for o in outlets):
                    continue  # the low point of the next piece is the same spot
                add("assumed inlet", disk(lo[0], lo[1], 0.3))
if args.outlets:
    for g in json.loads(args.outlets.read_text(encoding="utf-8")):
        gc, gr = (g["x"] - x0) / res - .5, (g["z"] - z0) / res - .5
        cells_ = disk(gc, gr, g.get("r", 0.3))
        if not len(cells_):  # a grate just off the mapped surface: take the nearest road cell within 1 m
            near = disk(gc, gr, 1.0)
            if not len(near):
                print(f"outlet {g.get('name', '')} at x {g['x']} z {g['z']} is off the road surface, skipped")
                continue
            j = np.argmin((near[:, 0] - gc) ** 2 + (near[:, 1] - gr) ** 2)
            cells_ = disk(near[j, 0], near[j, 1], g.get("r", 0.3))
        add(g.get("kind", "grate"), cells_, name=g.get("name", ""))
if not outlets:
    raise SystemExit("no outlets: give --edges all, --assumed-inlets or --outlets")
kinds = {}
for o in outlets:
    kinds[o["kind"]] = kinds.get(o["kind"], 0) + 1
print(f"{len(outlets)} outlets: " + ", ".join(f"{v_} {k_}" for k_, v_ in kinds.items()))

# 3. priority flood -------------------------------------------------------------------------------------------------
D = dem.ravel(); M = mask.ravel(); O = outlet.ravel()
filled = np.full(W * H, np.nan); parent = np.full(W * H, -1, np.int64); basin = np.full(W * H, -1, np.int64)
seen = np.zeros(W * H, bool)
heap = []
for i in np.flatnonzero((O >= 0) & M):
    filled[i] = D[i]; basin[i] = O[i]; seen[i] = True
    heap.append((D[i], int(i)))
heapq.heapify(heap)
nbr = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
order = []
while heap:
    lvl, i = heapq.heappop(heap)
    order.append(i)
    r, c = divmod(i, W)
    for dr, dc in nbr:
        rr, cc = r + dr, c + dc
        if 0 <= rr < H and 0 <= cc < W:
            j = rr * W + cc
            if M[j] and not seen[j]:
                seen[j] = True
                filled[j] = max(D[j], lvl); parent[j] = i; basin[j] = basin[i]
                heapq.heappush(heap, (filled[j], j))
acc = np.zeros(W * H)
acc[order] = 1.0
for i in reversed(order):
    if parent[i] >= 0:
        acc[parent[i]] += acc[i]
reached = seen.reshape(H, W) & mask
if (mask & ~reached).any():
    print(f"{(mask & ~reached).sum() * res * res:.0f} m2 of road reach no outlet (pieces with none), left out")
depth = np.nan_to_num(filled - D).reshape(H, W); depth[~reached] = 0
acc = acc.reshape(H, W); basin = basin.reshape(H, W)

# 4. inflow per outlet, pools ----------------------------------------------------------------------------------------
area = np.bincount(basin[reached], minlength=len(outlets)) * res * res
lmin = args.runoff * args.rain_mm_h * area / 60.0  # 1 mm on 1 m2 = 1 L
R = doc["earth_radius_m"]; lat0, lon0 = doc["origin"]["lat"], doc["origin"]["lon"]
for o in outlets:
    o["catchment_m2"] = round(float(area[o["id"]]), 1); o["inflow_l_min"] = round(float(lmin[o["id"]]), 1)
    o["lat"] = round(lat0 + math.degrees(-o["z"] / R), 7); o["lon"] = round(lon0 + math.degrees(o["x"] / (R * math.cos(math.radians(lat0)))), 7)
pond = depth > args.pond_mm / 1000
plab, npond = ndimage.label(pond)
ponds = []
for j, sl in enumerate(ndimage.find_objects(plab), 1):
    sel = plab[sl] == j
    a = sel.sum() * res * res
    if a < 0.2:
        continue
    zz, xx = np.nonzero(sel)
    dd = depth[sl][sel]
    ponds.append({"x": round(float(x0 + (xx.mean() + sl[1].start + .5) * res), 2), "z": round(float(z0 + (zz.mean() + sl[0].start + .5) * res), 2),
                  "area_m2": round(float(a), 2), "max_depth_mm": round(float(dd.max() * 1000), 1), "volume_l": round(float(dd.sum() * res * res * 1000), 1)})
ponds.sort(key=lambda p: -p["volume_l"])
top = sorted(outlets, key=lambda o: -o["inflow_l_min"])
print(f"rain {args.rain_mm_h:g} mm/h on {area.sum():.0f} m2 -> {lmin.sum():.0f} L/min in all; "
      f"top outlets: " + ", ".join(f"#{o['id']} {o['kind']} {o['inflow_l_min']:.0f}" for o in top[:5]))
print(f"{len(ponds)} pools over 0.2 m2 deeper than {args.pond_mm:g} mm, {sum(p['volume_l'] for p in ponds):.0f} L in all; biggest: " +
      ", ".join(f"{p['area_m2']} m2 / {p['max_depth_mm']} mm" for p in ponds[:5]))
note = ("Demo. Rain on the road surface from the walk clips (road_surface_full.ply), heights along the vertical found from "
        "vertical lines in the frames. Water across the road and pools of a few centimetres are shown as the surface is; "
        "slopes along the streets are within the model's height error (+-25 cm over the site), so which outlet water from "
        "far along a street reaches is not reliable yet.")
if args.edges == "all":
    note += " Outlets: every edge of the mapped surface, in pieces (side gutters or beyond the map)."
else:
    note += " Outlets: the ends of the mapped streets; the sides are kerbs and water runs along them to the inlets."
if args.assumed_inlets > 0:
    note += (f" 'assumed inlet' outlets are NOT real drains: one at the lowest kerb point of every {args.assumed_inlets:g} m, to "
             "show how inflow per drain comes out. Replace them with the detected grates (--outlets).")
result = {
    "note": note, "frame": doc["frame"], "grid_m": res, "edges": args.edges, "assumed_inlet_spacing_m": args.assumed_inlets or None,
    "road_m2": round(cells * res * res), "measured_share": round(float((known & mask).sum() / cells), 3),
    "tilt_correction_percent": {"east": args.tilt_east, "south": args.tilt_south},
    "rain_mm_h": args.rain_mm_h, "runoff_coefficient": args.runoff, "total_inflow_l_min": round(float(lmin.sum()), 1),
    "outlets": outlets, "ponds": ponds,
}
(args.out / "rain_result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
np.savez_compressed(args.out / "rain_grid.npz", mask=mask, dem=dem.astype(np.float32), filled=filled.reshape(H, W).astype(np.float32),
                    parent=parent.reshape(H, W).astype(np.int32), basin=basin.astype(np.int32), acc=acc.astype(np.float32),
                    outlet=outlet.astype(np.int32), x0=x0, z0=z0, res=res)

# pictures ------------------------------------------------------------------------------------------------------------
base = np.where(mask[..., None], rgb[..., ::-1], 30).astype(np.uint8)  # BGR
base = cv2.addWeighted(base, 0.75, np.full_like(base, 40), 0.25, 0)
pal = rng.integers(60, 255, (len(outlets), 3)).astype(np.uint8)
img = base.copy()
img[reached] = (0.65 * img[reached] + 0.35 * pal[basin[reached]]).astype(np.uint8)
flow_m2 = acc * res * res
for lim, rad, col in ((1, 0, (255, 205, 130)), (10, 1, (255, 150, 50)), (50, 2, (235, 90, 0)), (200, 3, (170, 40, 0))):
    sel = (reached & (flow_m2 > lim)).astype(np.uint8)
    if rad:
        sel = cv2.dilate(sel, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))) > 0
    img[sel > 0] = col
img[pond] = (0.35 * img[pond] + 0.65 * np.array([255, 255, 0])).astype(np.uint8)
ends_mask = cv2.dilate(np.isin(outlet, [o["id"] for o in outlets if o["kind"] == "street end"]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
img[ends_mask] = (0, 140, 255)
pix = lambda o: (int((o["x"] - x0) / res), int((o["z"] - z0) / res))
peak = max(o["inflow_l_min"] for o in outlets)


def draw_outlets(im, f=1.0, off=(0, 0), label_n=12, font=0.8):
    placed = []
    for o in outlets:
        if o["kind"] in ("edge", "street end"):
            continue
        p = (int((pix(o)[0] - off[0]) * f), int((pix(o)[1] - off[1]) * f))
        rad = int(max(3, 4 + 8 * math.sqrt(o["inflow_l_min"] / max(peak, 1e-6))) * max(1.0, f / 2))
        cv2.circle(im, p, rad + 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(im, p, rad, (0, 0, 220), -1, cv2.LINE_AA)
    for o in top:
        if len(placed) >= label_n:
            break
        p = (int((pix(o)[0] - off[0]) * f), int((pix(o)[1] - off[1]) * f))
        if not (0 <= p[0] < im.shape[1] and 0 <= p[1] < im.shape[0]):
            continue
        t = f"{o['inflow_l_min']:.0f} L/min"
        (tw, th_), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, font, 2)
        tx = p[0] + 14 if p[0] + 14 + tw < im.shape[1] - 5 else p[0] - 14 - tw
        box = (min(tx, p[0]) - 10, p[1] - th_ - 10, max(tx + tw, p[0]) + 10, p[1] + 16)
        if o["inflow_l_min"] < 1 or any(box[0] < q[2] and q[0] < box[2] and box[1] < q[3] and q[1] < box[3] for q in placed):
            continue
        if o["kind"] == "edge":
            cv2.circle(im, p, 8, (0, 0, 220), -1, cv2.LINE_AA)
        for th, colr in ((5, (0, 0, 0)), (2, (255, 255, 255))):
            cv2.putText(im, t, (tx, p[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, font, colr, th, cv2.LINE_AA)
        placed.append(box)


def text(im, s, p, size=0.9):
    for th, colr in ((5, (0, 0, 0)), (2, (255, 255, 255))):
        cv2.putText(im, s, p, cv2.FONT_HERSHEY_SIMPLEX, size, colr, th, cv2.LINE_AA)


full = img.copy()
draw_outlets(full)
for name, s in doc["sections"].items():
    cv2.drawMarker(full, (int((s["x"] - x0) / res), int((s["z"] - z0) / res)), (0, 255, 255), cv2.MARKER_TRIANGLE_UP, 18, 3)
cv2.line(full, (40, H - 40), (40 + int(20 / res), H - 40), (255, 255, 255), 4)
text(full, "20 m", (40, H - 55))
outlet_txt = {"all": "red: biggest edge outlets", "ends": "red dots: inlets (size = inflow), orange: street ends"}[args.edges]
if args.assumed_inlets > 0:
    outlet_txt = outlet_txt.replace("inlets", f"ASSUMED inlets every {args.assumed_inlets:g} m")
cv2.arrowedLine(full, (W - 70, 120), (W - 70, 30), (255, 255, 255), 4, cv2.LINE_AA, tipLength=0.3)
text(full, "N", (W - 84, 160), 1.2)
full = np.vstack([np.full((110, W, 3), 30, np.uint8), full])
text(full, f"rain {args.rain_mm_h:g} mm/h, {lmin.sum():.0f} L/min on {area.sum():.0f} m2 of road; yellow triangles: the 8 holes", (40, 45), 1.0)
text(full, f"blue: flow (darker = more), cyan: pools > {args.pond_mm:g} mm, tint: catchment, {outlet_txt}", (40, 90), 0.75)
cv2.imwrite(str(args.out / "rain_map.png"), full)

# the busiest inlet (or outlet) up close, with arrows along the flow
focus = next((o for o in top if o["kind"] not in ("edge", "street end")), top[0])
zw, zh, s = int(30 / res), int(20 / res), 4
c0 = int(np.clip(pix(focus)[0] - zw // 2, 0, max(W - zw, 0))); r0 = int(np.clip(pix(focus)[1] - zh // 2, 0, max(H - zh, 0)))
zoom = cv2.resize(img[r0:r0 + zh, c0:c0 + zw], None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
par = parent.reshape(H, W)
st = int(0.8 / res)
for r in range(r0, min(r0 + zh, H) - st + 1, st):
    for c in range(c0, min(c0 + zw, W) - st + 1, st):
        blk = np.s_[r:r + st, c:c + st]
        m = reached[blk] & ~pond[blk] & (par[blk] >= 0)
        if m.sum() < st * st / 2:
            continue
        pr_, pc_ = np.divmod(par[blk][m], W)
        rr_, cc_ = np.nonzero(m)
        dx, dz = (pc_ - cc_ - c).mean(), (pr_ - rr_ - r).mean()
        nrm = math.hypot(dx, dz)
        if nrm < 0.3:
            continue
        a = np.array([(c - c0 + st / 2) * s, (r - r0 + st / 2) * s])
        b = a + np.array([dx, dz]) / nrm * st * s * 0.75
        for th, colr in ((3, (0, 0, 0)), (1, (255, 255, 255))):
            cv2.arrowedLine(zoom, tuple(a.astype(int)), tuple(b.astype(int)), colr, th, cv2.LINE_AA, tipLength=0.35)
draw_outlets(zoom, s, (c0, r0), label_n=6, font=0.9)
cv2.line(zoom, (30, zoom.shape[0] - 30), (30 + int(5 / res * s), zoom.shape[0] - 30), (255, 255, 255), 4)
text(zoom, "5 m", (30, zoom.shape[0] - 45))
zoom = np.vstack([np.full((60, zoom.shape[1], 3), 30, np.uint8), zoom])
text(zoom, f"up close: {focus['kind']} #{focus['id']}, {focus['inflow_l_min']:.0f} L/min from {focus['catchment_m2']:.0f} m2; "
           "arrows: where the water runs", (20, 40), 0.8)
cv2.imwrite(str(args.out / "rain_zoom.png"), zoom)

# raindrops following the drainage tree
scale = min(1.0, 1600 / W)
vw, vh = int(W * scale) // 2 * 2, int(H * scale) // 2 * 2
bgfull = base.copy()
bgfull[ends_mask] = (0, 140, 255)
draw_outlets(bgfull, label_n=0)
bg = cv2.resize(bgfull, (vw, vh), interpolation=cv2.INTER_AREA)
pond_small = cv2.resize(pond.astype(np.uint8), (vw, vh), interpolation=cv2.INTER_NEAREST) > 0
writer = cv2.VideoWriter(str(args.out / "rain_flow.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (vw, vh))
start = np.flatnonzero(reached.ravel())
drops = np.zeros(0, np.int64)
trail = np.zeros((vh, vw), np.float32)
pondfill = np.zeros((vh, vw), np.float32)
frames = int(args.video_seconds * 30)
for f_ in range(frames):
    if f_ < frames * 0.8:
        drops = np.r_[drops, rng.choice(start, 600)]
    for _ in range(3):  # three cells per frame
        drops = parent[drops]
        drops = drops[drops >= 0]
    r_, c_ = np.divmod(drops, W)
    vx = np.clip((c_ * scale).astype(int), 0, vw - 1); vy = np.clip((r_ * scale).astype(int), 0, vh - 1)
    trail *= 0.9
    np.add.at(trail, (vy, vx), 1.0)
    pondfill = np.minimum(pondfill + pond_small * (1.0 / (frames * 0.5)), 1.0)
    frame = bg.astype(np.float32)
    t = cv2.dilate(np.clip(trail, 0, 1), np.ones((3, 3), np.uint8))[..., None]
    frame = frame * (1 - t) + np.array([255, 160, 40], np.float32) * t
    pf = (pondfill * 0.7)[..., None]
    frame = frame * (1 - pf) + np.array([255, 255, 0], np.float32) * pf
    frame = frame.astype(np.uint8)
    text(frame, f"rain {args.rain_mm_h:g} mm/h  t = {f_ / 30:4.1f} s (sped up)", (20, 36), 0.8)
    writer.write(frame)
writer.release()
# OpenCV writes MPEG-4 part 2 (mp4v), which browsers and some players don't open: re-encode to H.264 if ffmpeg is there
ffmpeg = shutil.which("ffmpeg")
if ffmpeg:
    mp4 = args.out / "rain_flow.mp4"; tmp = args.out / "rain_flow_h264.mp4"
    done = subprocess.run([ffmpeg, "-y", "-v", "error", "-i", str(mp4), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                           "-movflags", "+faststart", str(tmp)]).returncode == 0
    if done:
        tmp.replace(mp4)
else:
    print("no ffmpeg on PATH: rain_flow.mp4 stays mp4v (VLC plays it; browsers may not)")

# the road as points, coloured like rain_map (map frame, same as the other clouds)
zz, xx = np.nonzero(mask)
pts = np.c_[x0 + (xx + .5) * res, yy[zz, xx], z0 + (zz + .5) * res].astype(np.float32)
col = img[zz, xx][:, ::-1].copy()  # RGB
data = np.empty(len(pts), np.dtype([("p", "<f4", 3), ("c", "u1", 3)])); data["p"], data["c"] = pts, col
name = f"rain_flow_{res * 100:g}cm"
with open(args.out / f"{name}.ply", "wb") as f:
    f.write(("ply\nformat binary_little_endian 1.0\ncomment x east, y up, z south, metres; see road-map.json\n"
             f"element vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\n"
             "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode("ascii"))
    f.write(data.tobytes())
lo = pts.min(0); size = np.maximum(pts.max(0) - lo, 1e-6)
with open(args.out / f"{name}.bin", "wb") as f:
    f.write(b"RCP1" + np.uint32(len(pts)).tobytes() + lo.astype("<f4").tobytes() + size.astype("<f4").tobytes())
    f.write(np.round((pts - lo) / size * 65535).astype("<u2").tobytes())
    f.write(np.concatenate([col, np.zeros((len(pts), 1), np.uint8)], 1).tobytes())
print("wrote", args.out)
