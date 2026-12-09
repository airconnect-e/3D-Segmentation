"""The road from straight above, as a photograph: an orthophoto of the five walk clips, with the cracks on it.

    python -I ortho_road.py --road colmap/zip/ba2 --map map/road-map.json --surface map/road_surface_full.ply \
        --cloud map/road_full.ply --frames frames --prob ortho/crack_prob --manifest frames_manifest.csv \
        --gains ortho/gains.json --out ortho/tiles [--res 0.003] [--only X0 Z0 X1 Z1] [--tile 2048]

Every walk frame has a pose in the road model (colmap/zip/ba2, the model road-map.json's model_to_map carries into its
map frame: x east, y up, z south, metres). The road's height comes from the road surface points
(export_road_surface.py), on a 5 cm grid, smoothed; the area drawn is where those points are, a little widened.

Each ground pixel of the orthophoto is looked up in the frames that see it. Of those, the one that sees it finest
wins: the ground distance one source pixel spans there, d / (f sqrt(cos a)) (d the distance from the camera, a the
angle from straight down), made a little worse towards the frame's edges and in frames blurred by motion. Frames
within a few per cent of the finest are blended with weights that fall off fast, so that the choice changes
smoothly instead of in steps. The colour is sampled bicubically, the crack probability (crack_prob_frames.py)
bilinearly, with the same weights.

Written per tile of --tile pixels, north up (rows run south, columns east): <col>_<row>.png (RGBA, alpha = road
drawn), <col>_<row>.crack.png (probability x 255), <col>_<row>.gsd.png (the finest ground sample, 0.1 mm units,
for checking), and ortho.json (the grid: origin, resolution, tiles).
"""
import argparse, csv, json, math, time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from scipy import ndimage

ap = argparse.ArgumentParser()
ap.add_argument("--road", type=Path, required=True)
ap.add_argument("--map", type=Path, required=True)
ap.add_argument("--surface", type=Path, required=True)
ap.add_argument("--cloud", type=Path, required=True, help="the road's full point cloud in the map frame (road_full.ply): what stands on the road")
ap.add_argument("--frames", type=Path, required=True)
ap.add_argument("--prob", type=Path, required=True)
ap.add_argument("--manifest", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--res", type=float, default=0.003, help="metres per orthophoto pixel")
ap.add_argument("--tile", type=int, default=2048)
ap.add_argument("--only", type=float, nargs=4, metavar=("X0", "Z0", "X1", "Z1"))
ap.add_argument("--reach", type=float, default=7.0, help="metres: ground further than this from a camera is not taken from it")
ap.add_argument("--soft", type=float, default=0.06, help="frames within this share of the finest are blended")
ap.add_argument("--edge", type=float, default=0.25, help="how much worse a frame's corner counts than its centre")
ap.add_argument("--cache", type=int, default=400, help="frames kept decoded")
ap.add_argument("--gains", type=Path, help="per-frame colour gains (JSON): read if it exists, else worked out and written")
ap.add_argument("--agree", type=float, default=0.2, help="a frame whose brightness at a point is off the frames' median by more than this (log) is not taken there")
ap.add_argument("--vis-cell", type=float, default=0.02, help="metres: the grid the line of sight is tested on")
args = ap.parse_args()
dev = torch.device("cuda")
t_start = time.time()

# ---- the map frame
doc = json.loads(args.map.read_text(encoding="utf-8"))
M = np.array(doc["model_to_map"], np.float64)
A, b = M[:3, :3], M[:3, 3]
scale = np.cbrt(abs(np.linalg.det(A)))
Ainv = np.linalg.inv(A)

# ---- the ground: height on a 5 cm grid, and where the road is, on a 10 cm grid
with open(args.surface, "rb") as f:
    n = off = 0
    while True:
        line = f.readline(); off += len(line)
        if line.startswith(b"element vertex"): n = int(line.split()[-1])
        if line.strip() == b"end_header": break
pts = np.memmap(args.surface, np.dtype([("p", "<f4", 3), ("c", "u1", 3)]), "r", off, (n,))["p"]
P = np.asarray(pts, np.float32)
G = 0.05
gx0, gz0 = math.floor(P[:, 0].min()) - 2, math.floor(P[:, 2].min()) - 2
gw = int((P[:, 0].max() + 2 - gx0) / G) + 1
gh = int((P[:, 2].max() + 2 - gz0) / G) + 1
ci = ((P[:, 2] - gz0) / G).astype(np.int64) * gw + ((P[:, 0] - gx0) / G).astype(np.int64)
cnt = np.bincount(ci, minlength=gw * gh).reshape(gh, gw)
hsum = np.bincount(ci, P[:, 1], minlength=gw * gh).reshape(gh, gw)
seen = cnt > 0
height = np.where(seen, hsum / np.maximum(cnt, 1), 0).astype(np.float32)
# fill the gaps from the nearest seen cell, then smooth: the surface points scatter by about a centimetre
near = ndimage.distance_transform_edt(~seen, return_distances=False, return_indices=True)
height = height[near[0], near[1]]
height = ndimage.gaussian_filter(height, 1.5)
# the road area: cells with points, gaps closed, small holes filled, widened by 10 cm
road = cv2.morphologyEx(seen.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
holes = ndimage.binary_fill_holes(road) & ~road.astype(bool)
lab, k = ndimage.label(holes)
if k:
    sizes = ndimage.sum(holes, lab, range(1, k + 1)) * G * G
    road = road.astype(bool) | np.isin(lab, 1 + np.flatnonzero(sizes < 1.0))
road = cv2.dilate(road.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
del P, pts, ci, cnt, hsum, near

# what stands on the ground: per 5 cm cell, the top of the points 10 cm to 3 m over the road's height there, where
# at least eight are and they are at least a third of the cell's points (the dense cloud scatters points a few
# centimetres over the road everywhere; a car, a bin or a wall fills its cells with them); a line of sight that
# passes under such a top is blocked
with open(args.cloud, "rb") as f:
    n = off = 0
    while True:
        line = f.readline(); off += len(line)
        if line.startswith(b"element vertex"): n = int(line.split()[-1])
        if line.strip() == b"end_header": break
cl = np.memmap(args.cloud, np.dtype([("p", "<f4", 3), ("c", "u1", 3)]), "r", off, (n,))["p"]
top = np.full(gw * gh, -np.inf, np.float32); tcount = np.zeros(gw * gh, np.int64); allcount = np.zeros(gw * gh, np.int64)
for s0 in range(0, n, 5_000_000):
    Q = np.asarray(cl[s0:s0 + 5_000_000], np.float32)
    ix = ((Q[:, 0] - gx0) / G).astype(np.int64); iz = ((Q[:, 2] - gz0) / G).astype(np.int64)
    ok = (ix >= 0) & (ix < gw) & (iz >= 0) & (iz < gh)
    Q, ix, iz = Q[ok], ix[ok], iz[ok]
    over = Q[:, 1] - height[iz, ix]
    thing = (over > 0.10) & (over < 3.0)
    allcount += np.bincount((iz * gw + ix)[(over > -0.3) & (over < 3.0)], minlength=gw * gh)
    k_ = iz[thing] * gw + ix[thing]
    np.maximum.at(top, k_, Q[thing, 1])
    tcount += np.bincount(k_, minlength=gw * gh)
solid = ((tcount >= 8) & (tcount >= allcount / 3)).reshape(gh, gw)
solid = cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
top = np.where(solid, top.reshape(gh, gw), -np.inf).astype(np.float32)
standing = np.isfinite(top) & (top - height > 0.15)
print(f"things standing on or by the road: {standing.sum() * G * G:.0f} m2 of cells  ({time.time() - t_start:.0f} s)", flush=True)
road &= ~cv2.dilate(standing.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
top_t = torch.from_numpy(np.where(np.isfinite(top), top, -100.0).astype(np.float32)).to(dev)[None, None]
del cl
height_t = torch.from_numpy(height).to(dev)[None, None]
road_t = torch.from_numpy(road.astype(np.float32)).to(dev)[None, None]
print(f"ground grid {gw} x {gh} at {G * 100:g} cm, road {road.sum() * G * G:.0f} m2  ({time.time() - t_start:.0f} s)", flush=True)

# ---- the cameras
rec = pycolmap.Reconstruction(str(args.road))
sharp = {}
with open(args.manifest, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        sharp[row["image"]] = float(row["sharpness"])
cams = []
for im in rec.images.values():
    if not im.has_pose or "/" in im.name:
        continue
    cam = rec.cameras[im.camera_id]
    if cam.model != pycolmap.CameraModelId.SIMPLE_RADIAL:
        raise SystemExit(f"camera model {cam.model} of {im.name} is not handled")
    T = im.cam_from_world()
    R = T.rotation.matrix(); t = np.asarray(T.translation)
    Rm = R @ Ainv                      # map point -> camera, in model units
    tm = t - Rm @ b
    centre = A @ np.asarray(im.projection_center()) + b
    f_, cx, cy, k1 = cam.params
    cams.append(dict(name=im.name, Rm=Rm, tm=tm, c=centre, f=f_, cx=cx, cy=cy, k=k1, w=cam.width, h=cam.height, sharp=sharp.get(im.name, np.nan)))
names = [c["name"] for c in cams]
centres = np.array([c["c"] for c in cams])
# motion blur: a frame much less sharp than the frames around it in its clip counts as coarser
order = np.argsort(names)
sh = np.array([cams[i]["sharp"] for i in order])
local = ndimage.median_filter(sh, 9, mode="nearest")
blur = np.empty(len(cams)); blur[order] = np.clip(local / np.maximum(sh, 1e-6), 1, 2) ** 0.5
print(f"{len(cams)} walk frames; camera height over the map 5/50/95% {np.percentile(centres[:, 1], [5, 50, 95]).round(2)}", flush=True)

cache: "OrderedDict[str, tuple]" = OrderedDict()


def frame(i):
    name = cams[i]["name"]
    if name in cache:
        cache.move_to_end(name)
        return cache[name]
    img = cv2.imread(str(args.frames / name), cv2.IMREAD_COLOR)
    prob = cv2.imread(str(args.prob / name), cv2.IMREAD_GRAYSCALE)
    if prob is None:
        raise SystemExit(f"no crack probability for {name}")
    t_img = torch.from_numpy(img).to(dev).permute(2, 0, 1)[None]
    t_prob = torch.from_numpy(prob).to(dev)[None, None]
    cache[name] = (t_img, t_prob)
    if len(cache) > args.cache:
        cache.popitem(last=False)
    return cache[name]


# ---- the orthophoto's grid
if args.only:
    X0, Z0, X1, Z1 = args.only
else:
    ys, xs = np.nonzero(road)
    X0, X1 = gx0 + xs.min() * G, gx0 + (xs.max() + 1) * G
    Z0, Z1 = gz0 + ys.min() * G, gz0 + (ys.max() + 1) * G
W = int(math.ceil((X1 - X0) / args.res)); H = int(math.ceil((Z1 - Z0) / args.res))
T = args.tile
cols, rows = math.ceil(W / T), math.ceil(H / T)
args.out.mkdir(parents=True, exist_ok=True)
print(f"orthophoto {W} x {H} px at {args.res * 1000:g} mm, {cols} x {rows} tiles of {T}", flush=True)


def ground(xs, zs):
    """Height and road mask at map points (torch tensors of x and z)."""
    gxn = (xs - gx0) / (gw * G) * 2 - 1
    gzn = (zs - gz0) / (gh * G) * 2 - 1
    grid = torch.stack([gxn, gzn], -1)[None]
    y = F.grid_sample(height_t, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
    on = F.grid_sample(road_t, grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0] > 0.5
    return y, on


def gridpos(xs, zs):
    return torch.stack([(xs - gx0) / (gw * G) * 2 - 1, (zs - gz0) / (gh * G) * 2 - 1], -1)


def visible(i, X, Y, Z, steps=96):
    """1 where the line from ground point (X, Y, Z) to camera i passes over everything standing, else 0."""
    cx_, cy_, cz_ = (float(a) for a in cams[i]["c"])
    s = torch.linspace(0.03, 0.97, steps, device=dev).view(-1, 1, 1)
    px = X[None] + s * (cx_ - X[None]); pz = Z[None] + s * (cz_ - Z[None]); py = Y[None] + s * (cy_ - Y[None])
    tops = F.grid_sample(top_t.expand(steps, -1, -1, -1), gridpos(px, pz), mode="nearest", padding_mode="border",
                         align_corners=False)[:, 0]
    return ((tops > py + 0.02).sum(0) == 0).float()


def project(i, X, Y, Z):
    """Pixel position in frame i, and the ground sample size there (metres per source pixel); inf where not seen."""
    c = cams[i]
    Rm = torch.tensor(c["Rm"], dtype=torch.float32, device=dev); tm = torch.tensor(c["tm"], dtype=torch.float32, device=dev)
    xc = Rm[0, 0] * X + Rm[0, 1] * Y + Rm[0, 2] * Z + tm[0]
    yc = Rm[1, 0] * X + Rm[1, 1] * Y + Rm[1, 2] * Z + tm[1]
    zc = Rm[2, 0] * X + Rm[2, 1] * Y + Rm[2, 2] * Z + tm[2]
    front = zc > 1e-6
    zs = torch.where(front, zc, torch.ones_like(zc))
    x, y = xc / zs, yc / zs
    r2 = x * x + y * y
    # the radial term folds far-off points back into the frame (1 + k r2 near 0): only the frame's own cone is taken
    rmax = ((c["w"] / 2 / c["f"]) ** 2 + (c["h"] / 2 / c["f"]) ** 2) * 1.2
    d = 1 + c["k"] * r2
    u = c["f"] * x * d + c["cx"]
    v = c["f"] * y * d + c["cy"]
    m = 6
    inside = front & (r2 < rmax) & (u > m) & (u < c["w"] - m) & (v > m) & (v < c["h"] - m)
    cx_, cy_, cz_ = (float(a) for a in c["c"])
    dx, dy, dz = cx_ - X, cy_ - Y, cz_ - Z
    dist = torch.sqrt(dx * dx + dy * dy + dz * dz)
    cosa = torch.clamp(dy / dist, min=1e-3)
    edge = ((u - c["cx"]) / c["cx"]) ** 2 + ((v - c["cy"]) / c["cy"]) ** 2
    gsd = dist / (c["f"] * torch.sqrt(cosa)) * (1 + args.edge * edge / 2) * float(blur[i])
    ok = inside & (dist < args.reach) & (dy > 0.3)
    return u, v, torch.where(ok, gsd, torch.full_like(gsd, float("inf")))


# ---- the frames' exposure: the phone set its exposure and white balance frame by frame, which showed as bands
# where the choice of frame changes. Points on the road every 20 cm are looked up, blurred, in the frames that see
# them closely and unblocked; each frame's gain per colour channel (log) and each point's colour are then fitted to
# all of those looks by alternating medians, so that blocked or passing things weigh little.
def work_out_gains():
    ys, xs = np.nonzero(road[::4, ::4])
    PX = torch.tensor(gx0 + (xs * 4 + 2) * G, dtype=torch.float32, device=dev)
    PZ = torch.tensor(gz0 + (ys * 4 + 2) * G, dtype=torch.float32, device=dev)
    PY = ground(PX[None], PZ[None])[0][0]
    obs_cam, obs_pt, obs_val = [], [], []
    tg = time.time()
    for i, c in enumerate(cams):
        near_pts = torch.nonzero(torch.hypot(PX - float(c["c"][0]), PZ - float(c["c"][2])) < 4.0).flatten()
        if len(near_pts) == 0:
            continue
        X, Y, Z = PX[near_pts][None], PY[near_pts][None], PZ[near_pts][None]
        u, v, gsd = project(i, X, Y, Z)
        u, v, gsd = u[0], v[0], gsd[0]
        ok = torch.isfinite(gsd) & (gsd < 0.008) & (u > 40) & (u < c["w"] - 40) & (v > 40) & (v < c["h"] - 40)
        if int(ok.sum()) == 0:
            continue
        ok &= visible(i, X, Y, Z, steps=48)[0] > 0.5
        idx = torch.nonzero(ok).flatten()
        if len(idx) == 0:
            continue
        img = cv2.imread(str(args.frames / c["name"]), cv2.IMREAD_COLOR)
        small = cv2.GaussianBlur(cv2.resize(img, (c["w"] // 4, c["h"] // 4), interpolation=cv2.INTER_AREA), (0, 0), 2)
        t_small = torch.from_numpy(small).to(dev).permute(2, 0, 1)[None].float()
        grid = torch.stack([u[idx] / c["w"] * 2 - 1, v[idx] / c["h"] * 2 - 1], -1)[None, None]
        val = F.grid_sample(t_small, grid, mode="bilinear", align_corners=False)[0, :, 0].T  # n x 3
        good = (val.min(1).values > 8) & (val.max(1).values < 250)
        obs_cam.append(torch.full((int(good.sum()),), i, device=dev)); obs_pt.append(near_pts[idx][good]); obs_val.append(torch.log(val[good]))
        if i % 500 == 0:
            print(f"  gains: frame {i}, {sum(len(o) for o in obs_cam)} looks, {time.time() - tg:.0f} s", flush=True)
    cam_i = torch.cat(obs_cam); pt_i = torch.cat(obs_pt); val = torch.cat(obs_val)
    g = torch.zeros((len(cams), 3), device=dev)
    for it in range(12):
        # each point's colour: the median of its looks, gains taken out; each frame's gain: the median of its residuals
        L = torch.zeros((len(PX), 3), device=dev)
        r = val - g[cam_i]
        order = torch.argsort(pt_i * 1.0)
        for ch in range(3):
            L[:, ch] = scatter_median(r[:, ch], pt_i, len(PX))
        r = val - L[pt_i]
        for ch in range(3):
            g[:, ch] = scatter_median(r[:, ch], cam_i, len(cams))
        g -= g.median(0).values
    seen_cams = torch.bincount(cam_i, minlength=len(cams))
    g[seen_cams < 20] = 0
    res = (val - g[cam_i] - L[pt_i]).abs().median(0).values
    print(f"gains from {len(val)} looks at {len(PX)} points: gain 5/50/95% {np.percentile(torch.exp(g).cpu().numpy(), [5, 50, 95], axis=0).round(3).tolist()}, "
          f"median misfit {torch.exp(res).cpu().numpy().round(3).tolist()}  ({time.time() - tg:.0f} s)", flush=True)
    return g.cpu().numpy()


def scatter_median(values, groups, n):
    """Median of values per group (groups 0..n-1); 0 where a group is empty."""
    order = torch.argsort(groups * (values.abs().max() * 4 + 1) + values)  # by group, then by value
    gs, vs = groups[order], values[order]
    counts = torch.bincount(gs, minlength=n)
    starts = torch.cumsum(counts, 0) - counts
    mid = starts + torch.div(counts - 1, 2, rounding_mode="floor")
    out = torch.zeros(n, device=values.device)
    has = counts > 0
    out[has] = vs[mid[has]]
    return out


if args.gains and args.gains.exists():
    saved = json.loads(args.gains.read_text(encoding="utf-8"))
    gains = np.array([saved.get(c["name"], [0, 0, 0]) for c in cams], np.float32)
    print(f"gains read from {args.gains}", flush=True)
else:
    gains = work_out_gains()
    if args.gains:
        args.gains.write_text(json.dumps({c["name"]: [round(float(x), 5) for x in gains[i]] for i, c in enumerate(cams)}), encoding="utf-8")
gain_t = torch.from_numpy(np.exp(-gains).astype(np.float32)).to(dev)


# ---- every frame small and blurred, kept on the GPU: what each frame says a point's brightness is
SW, SH = 480, 270
ts = time.time()
small_file = args.prob.parent / "small_frames.npy"
order_names = [c["name"] for c in cams]
if small_file.exists() and (small_file.with_suffix(".json")).exists() and json.loads(small_file.with_suffix(".json").read_text()) == order_names:
    small = torch.from_numpy(np.load(small_file)).to(dev)
else:
    small = torch.empty((len(cams), 3, SH, SW), dtype=torch.uint8, device=dev)
    for i, c in enumerate(cams):
        img = cv2.imread(str(args.frames / c["name"]), cv2.IMREAD_COLOR)
        small[i] = torch.from_numpy(cv2.GaussianBlur(cv2.resize(img, (SW, SH), interpolation=cv2.INTER_AREA), (0, 0), 1.5)).to(dev).permute(2, 0, 1)
    np.save(small_file, small.cpu().numpy()); small_file.with_suffix(".json").write_text(json.dumps(order_names))
print(f"small frames {len(cams)} x {SW} x {SH} on the GPU ({time.time() - ts:.0f} s)", flush=True)


meta = {"note": "Orthophoto of the five walk clips, north up: rows run south (+z), columns east (+x), in road-map.json's map frame.",
        "x0": X0, "z0": Z0, "res_m": args.res, "width": W, "height": H, "tile": T, "tiles": []}
done = 0
for row in range(rows):
    for col in range(cols):
        tt = time.time()
        u0, v0 = col * T, row * T
        tw, th = min(T, W - u0), min(T, H - v0)
        xs = X0 + (u0 + torch.arange(tw, device=dev, dtype=torch.float32) + 0.5) * args.res
        zs = Z0 + (v0 + torch.arange(th, device=dev, dtype=torch.float32) + 0.5) * args.res
        Zg, Xg = torch.meshgrid(zs, xs, indexing="ij")
        Yg, on = ground(Xg, Zg)
        if not bool(on.any()):
            continue
        # cameras near enough to the tile
        mid = np.array([float(Xg.mean()), float(Zg.mean())])
        half = math.hypot(tw, th) * args.res / 2
        near_cams = np.flatnonzero(np.hypot(centres[:, 0] - mid[0], centres[:, 2] - mid[1]) < half + args.reach)
        # the line of sight is tested on a coarser grid and carried to the pixels
        step = max(1, int(round(args.vis_cell / args.res)))
        vh, vw = (th + step - 1) // step, (tw + step - 1) // step
        Xv = X0 + (u0 + (torch.arange(vw, device=dev, dtype=torch.float32) + 0.5) * step) * args.res
        Zv = Z0 + (v0 + (torch.arange(vh, device=dev, dtype=torch.float32) + 0.5) * step) * args.res
        Zv, Xv = torch.meshgrid(Zv, Xv, indexing="ij")
        Yv, _ = ground(Xv, Zv)
        # On the coarse grid: which frames see each point unblocked, and how bright they say it is. A frame whose
        # brightness there is far off the median of the frames that see it closely is not taken at that point: the
        # walker's own shadow, which travels with the camera, a passer-by, a car seen past.
        coarse_vis, coarse_lum = {}, {}
        for i in near_cams:
            uc, vc, gc = project(i, Xv, Yv, Zv)
            if not bool(torch.isfinite(gc).any()):
                continue
            vis = visible(i, Xv, Yv, Zv)
            c = cams[i]
            grid = torch.stack([uc / c["w"] * 2 - 1, vc / c["h"] * 2 - 1], -1).nan_to_num(0).clamp(-1.5, 1.5)[None]
            look = F.grid_sample(small[i:i + 1].float(), grid, mode="bilinear", align_corners=False)[0] * gain_t[i].view(3, 1, 1)
            lum = torch.log(look.mean(0).clamp(min=4))
            close = torch.isfinite(gc) & (gc < 0.012) & (vis > 0.5)
            coarse_vis[i] = vis * torch.isfinite(gc)
            coarse_lum[i] = torch.where(close, lum, torch.full_like(lum, float("nan")))
        keys = list(coarse_vis)
        vis_cache = {}
        if keys:
            L = torch.stack([coarse_lum[i] for i in keys])
            med = torch.nanmedian(L, 0).values
            many = (~torch.isnan(L)).sum(0) >= 3
            for j, i in enumerate(keys):
                off = (L[j] - med).abs() > args.agree
                ok = coarse_vis[i] * (~(many & off & ~torch.isnan(L[j]))).float()
                vis_cache[i] = F.interpolate(ok[None, None], size=(vh * step, vw * step), mode="bilinear",
                                             align_corners=False)[0, 0, :th, :tw]

        def gsd_seen(i):
            u, v, gsd = project(i, Xg, Yg, Zg)
            return u, v, torch.where(vis_cache[i] > 0.75, gsd, torch.full_like(gsd, float("inf")))

        best = torch.full_like(Xg, float("inf"))
        for i in keys:
            best = torch.minimum(best, gsd_seen(i)[2])
        seen_px = on & torch.isfinite(best)
        acc = torch.zeros((3, th, tw), device=dev); accp = torch.zeros((th, tw), device=dev); wsum = torch.zeros((th, tw), device=dev)
        used = 0
        for i in keys:
            u, v, gsd = gsd_seen(i)
            take = seen_px & (gsd < best * (1 + args.soft))
            w = torch.where(take, torch.exp(-(gsd / torch.where(take, best, gsd) - 1) / (args.soft / 3)), torch.zeros_like(gsd))
            if float(w.max()) < 1e-3:
                continue
            img, prob = frame(i)
            c = cams[i]
            # away from where the frame sees, the position can be huge (on the camera's own plane): kept in range
            grid = torch.stack([u / c["w"] * 2 - 1, v / c["h"] * 2 - 1], -1).nan_to_num(0).clamp(-1.5, 1.5)[None]
            col_s = F.grid_sample(img.float(), grid, mode="bicubic", padding_mode="border", align_corners=False)[0] * gain_t[i].view(3, 1, 1)
            prob_s = F.grid_sample(prob.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
            acc += torch.where(take, col_s * w, torch.zeros_like(col_s)); accp += torch.where(take, prob_s * w, torch.zeros_like(prob_s)); wsum += w
            used += 1
        drawn = wsum > 0
        rgb = (acc / torch.clamp(wsum, min=1e-9)).clamp(0, 255).round().byte().permute(1, 2, 0)
        alpha = (drawn & on).byte() * 255
        out = torch.cat([rgb, alpha[..., None]], -1).cpu().numpy()
        crack = (accp / torch.clamp(wsum, min=1e-9)).clamp(0, 255).round().byte().cpu().numpy()
        gsd_img = torch.where(drawn, best * 1e4, torch.zeros_like(best)).clamp(0, 65535).to(torch.int32).cpu().numpy().astype(np.uint16)
        stem = f"{col:03d}_{row:03d}"
        cv2.imwrite(str(args.out / f"{stem}.png"), out)
        cv2.imwrite(str(args.out / f"{stem}.crack.png"), crack)
        cv2.imwrite(str(args.out / f"{stem}.gsd.png"), gsd_img)
        g = best[drawn & on]
        meta["tiles"].append({"col": col, "row": row, "u0": u0, "v0": v0, "w": tw, "h": th, "frames": used,
                              "drawn_share": round(float((drawn & on).float().mean()), 4),
                              "gsd_mm_p50": round(float(g.median()) * 1000, 2) if len(g) else None})
        done += 1
        print(f"tile {stem}: {used} frames of {len(near_cams)}, drawn {float((drawn & on).float().mean()) * 100:.0f}%, "
              f"finest sample median {meta['tiles'][-1]['gsd_mm_p50']} mm, {time.time() - tt:.1f} s", flush=True)
(args.out / "ortho.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
print(f"{done} tiles in {time.time() - t_start:.0f} s", flush=True)
