"""Close-up rain clip of a stretch of road, from rain_sim.py's result: the real road texture (road_surface_full.ply,
~1 cm), raindrops landing, water running off the crown to the kerbs and along them, pools filling as the rain goes on.
The window is turned to run along the street (--angle street), so the road lies across the picture.

The clock is rain time: pools fill and litres add up at the rate the rain gives (rational method, steady rain). The
moving water is drawn at a speed the eye can follow, not to scale. Water from more than --margin metres upstream is in
the streams' width (flow accumulation) but not drawn as moving drops.

usage: rain_closeup.py <rain_sim output folder> <road_surface_full.ply> --spot x,z [--size 20x8.5] [--minutes 10]
       (--spot busiest = the inlet with the most inflow, --spot pool = the biggest pool)
"""
import argparse, json, math, shutil, subprocess
from pathlib import Path
import numpy as np, cv2
from scipy import ndimage

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("rain", type=Path, help="rain_sim.py output folder (rain_grid.npz, rain_result.json)")
ap.add_argument("ply", type=Path, help="road_surface_full.ply, for the road texture")
ap.add_argument("--spot", default="busiest", help="x,z (map frame, metres; moved to the middle of the street), busiest or pool")
ap.add_argument("--angle", default="street", help="street (along the street) or degrees from east toward south")
ap.add_argument("--size", default="20x8.5", help="window, metres (along x across)")
ap.add_argument("--px", type=float, default=0.01, help="metres per pixel")
ap.add_argument("--arrows", type=float, default=1.0, help="flow arrow spacing, metres (0 = none)")
ap.add_argument("--minutes", type=float, default=10.0, help="rain time the clip covers")
ap.add_argument("--seconds", type=float, default=24.0, help="clip length: 2 s dry, rain, the last 5 s after the rain")
ap.add_argument("--margin", type=float, default=12.0, help="drops start up to this far (m) outside the window")
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--name", help="output name (default closeup_<spot>)")
args = ap.parse_args()
rng = np.random.default_rng(7)

g = np.load(args.rain / "rain_grid.npz")
res, x0, z0 = float(g["res"]), float(g["x0"]), float(g["z0"])
mask, dem, filled, acc = g["mask"], g["dem"], g["filled"], g["acc"]
parent = g["parent"].ravel().astype(np.int64)
H, W = mask.shape
result = json.loads((args.rain / "rain_result.json").read_text(encoding="utf-8"))
rate = result["runoff_coefficient"] * result["rain_mm_h"] / 60.0  # L/min per m2 of road
inlets = [o for o in result["outlets"] if o["kind"] not in ("edge", "street end")]

# where and which way ----------------------------------------------------------------------------------------------
if args.spot == "busiest":
    o = max(inlets or result["outlets"], key=lambda o: o["inflow_l_min"])
    cx, cz, what = o["x"], o["z"], f"{o['kind']} #{o['id']}"
elif args.spot == "pool":
    p = result["ponds"][0]
    cx, cz, what = p["x"], p["z"], f"the biggest pool ({p['area_m2']:g} m2)"
else:
    cx, cz = map(float, args.spot.split(",")); what = "a stretch of road"
rr_, cc_ = np.nonzero(mask)
mx, mz = x0 + (cc_ + .5) * res, z0 + (rr_ + .5) * res
near = (mx - cx) ** 2 + (mz - cz) ** 2 < 10.0 ** 2
if what == "a stretch of road":  # to the middle of the street
    n5 = (mx - cx) ** 2 + (mz - cz) ** 2 < 5.0 ** 2
    cx, cz = float(mx[n5].mean()), float(mz[n5].mean())
if args.angle == "street":
    q = np.c_[mx[near] - mx[near].mean(), mz[near] - mz[near].mean()]
    e = np.linalg.eigh(q.T @ q)[1][:, 1]
    if e[0] < 0:
        e = -e
    ang = math.atan2(e[1], e[0])
else:
    ang = math.radians(float(args.angle))
ca, sa = math.cos(ang), math.sin(ang)  # picture right = (ca, sa) in x east / z south; picture down = (-sa, ca)
wm, hm = map(float, args.size.lower().split("x"))
px = args.px
VW, VH = int(wm / px) // 2 * 2, int(hm / px) // 2 * 2
name = args.name or f"closeup_{args.spot if args.spot in ('busiest', 'pool') else 'street'}"
fps, frames = args.fps, int(args.seconds * args.fps)
t_rain, t_stop = 2.0, args.seconds - 5.0
print(f"window {wm:g} x {hm:g} m at {what}, centre x {cx:.2f} z {cz:.2f}, turned {math.degrees(ang):.1f} deg")


def to_view(x, z):
    """map frame -> picture pixels"""
    du, dw = x - cx, z - cz
    return (du * ca + dw * sa) / px + VW / 2, (-du * sa + dw * ca) / px + VH / 2


jj, ii = np.meshgrid(np.arange(VW, dtype=np.float32), np.arange(VH, dtype=np.float32))
U, Wv = (jj + .5 - VW / 2) * px, (ii + .5 - VH / 2) * px
mapx = ((cx + U * ca - Wv * sa - x0) / res - .5).astype(np.float32)
mapy = ((cz + U * sa + Wv * ca - z0) / res - .5).astype(np.float32)
del jj, ii, U, Wv


def view(a, interp=cv2.INTER_LINEAR):
    """a grid layer (H x W) resampled into the picture"""
    return cv2.remap(a.astype(np.float32), mapx, mapy, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# road texture at 2 cm from the full surface cloud ----------------------------------------------------------------
with open(args.ply, "rb") as fh:
    n = offset = 0
    while True:
        line = fh.readline(); offset += len(line)
        if line.startswith(b"element vertex"): n = int(line.split()[-1])
        if line.strip() == b"end_header": break
v = np.memmap(args.ply, np.dtype([("p", "<f4", 3), ("c", "u1", 3)]), "r", offset, (n,))
tp = 0.02
TW, TH = int(wm / tp), int(hm / tp)
csum = np.zeros((TH * TW, 3)); ccnt = np.zeros(TH * TW)
for s in range(0, n, 4_000_000):
    blk = np.array(v[s:s + 4_000_000])
    du, dw = blk["p"][:, 0] - cx, blk["p"][:, 2] - cz
    tx = np.floor((du * ca + dw * sa + wm / 2) / tp).astype(np.int64); tz = np.floor((-du * sa + dw * ca + hm / 2) / tp).astype(np.int64)
    ok = (tx >= 0) & (tx < TW) & (tz >= 0) & (tz < TH)
    k = tz[ok] * TW + tx[ok]; c = blk["c"][ok]
    ccnt += np.bincount(k, minlength=TH * TW)
    for a in range(3):
        csum[:, a] += np.bincount(k, c[:, a], minlength=TH * TW)
have = (ccnt > 0).reshape(TH, TW).astype(np.float32)
col = (csum / np.maximum(ccnt, 1)[:, None]).reshape(TH, TW, 3).astype(np.float32)[..., ::-1]  # BGR
num = cv2.GaussianBlur(col * have[..., None], (0, 0), 1.5); den = cv2.GaussianBlur(have, (0, 0), 1.5)
col = np.where(have[..., None] > 0, col, num / np.maximum(den, 1e-6)[..., None])
tex = cv2.resize(col, (VW, VH), interpolation=cv2.INTER_CUBIC)
cov = cv2.GaussianBlur(cv2.resize((den > 0.15).astype(np.float32), (VW, VH)), (0, 0), 2)[..., None]
bg = tex * cov + np.float32(36) * (1 - cov)
print(f"texture from {int(ccnt.sum()):,} points")

# water: streams, drops, pools, arrows -----------------------------------------------------------------------------
flow_m2 = acc * res * res
wetflow = np.clip(np.log10(1 + flow_m2) / 2.3, 0, 1) * (flow_m2 > 0.5)
film = cv2.GaussianBlur(cv2.dilate(view(wetflow), np.ones((7, 7), np.uint8)), (0, 0), 3)[..., None]
speed = (0.12 + 0.15 * np.log10(1 + flow_m2)).ravel()  # cells per frame
weight = (0.7 + 0.3 * np.clip(np.log10(1 + flow_m2) / 2, 0, 1)).ravel()
cvx, cvz = to_view(mx, mz)
inview = np.zeros((H, W), bool)
inview[rr_, cc_] = (cvx >= 0) & (cvx < VW) & (cvz >= 0) & (cvz < VH)
# where drops start: road cells near the window whose water passes through it
hit, anc = inview.ravel().copy(), parent.copy()
for _ in range(15):  # pointer doubling: paths up to 32k cells
    ok = anc >= 0
    hit[ok] |= hit[anc[ok]]
    anc[ok] = anc[anc[ok]]
reach = math.hypot(wm, hm) / 2 + args.margin
close = np.zeros((H, W), bool)
close[rr_, cc_] = (mx - cx) ** 2 + (mz - cz) ** 2 < reach ** 2
spawn = np.flatnonzero(hit & close.ravel())
per_frame = max(1, int(len(spawn) * res * res * 0.6))

# pools near the window, each with its fill curve
depth = np.nan_to_num(filled - dem)
plab, _ = ndimage.label((depth > 0.0015) & close)
pools = []
for j, sl in enumerate(ndimage.find_objects(plab), 1):
    if sl is None:
        continue
    sel = plab[sl] == j
    pr, pc = np.nonzero(sel); pr = pr + sl[0].start; pc = pc + sl[1].start
    if len(pr) < 5 or not inview[pr, pc].any():
        continue
    d = dem[pr, pc]
    pools.append({"r": pr, "c": pc, "dem": d, "top": float((d + depth[pr, pc]).max()), "inflow": rate * float(acc[pr, pc].max()) * res * res})


def level(p, litres):
    """water level in pool p once it holds `litres` (bisection on the volume curve)"""
    lo, hi = float(p["dem"].min()), p["top"]
    if litres >= np.clip(hi - p["dem"], 0, None).sum() * res * res * 1000:
        return hi
    for _ in range(30):
        mid = (lo + hi) / 2
        if np.clip(mid - p["dem"], 0, None).sum() * res * res * 1000 < litres:
            lo = mid
        else:
            hi = mid
    return lo


# faint arrows: which way the water runs, averaged over 0.5 m
arrow_w = np.zeros((VH, VW), np.float32); arrow_k = np.zeros((VH, VW), np.float32)
if args.arrows > 0:
    pr_, pc_ = np.divmod(np.maximum(parent, 0), W)
    dcol = np.where(parent >= 0, pc_ - np.arange(H * W) % W, 0).reshape(H, W).astype(np.float32)
    drow = np.where(parent >= 0, pr_ - np.arange(H * W) // W, 0).reshape(H, W).astype(np.float32)
    keep = (mask & (depth <= 0.0015)).astype(np.float32)
    kk = int(0.5 / res) | 1
    sdc, sdr, sw = (cv2.boxFilter(a * keep, -1, (kk, kk), normalize=False) for a in (dcol, drow, keep))
    step = args.arrows / px
    for y in np.arange(step / 2, VH, step):
        for x in np.arange(step / 2, VW, step):
            gc, gr = int(round(mapx[int(y), int(x)])), int(round(mapy[int(y), int(x)]))
            if not (0 <= gr < H and 0 <= gc < W) or sw[gr, gc] < kk * kk * 0.6 or cov[int(y), int(x), 0] < 0.5:
                continue
            dx, dz = sdc[gr, gc] / sw[gr, gc], sdr[gr, gc] / sw[gr, gc]
            du, dw = dx * ca + dz * sa, -dx * sa + dz * ca
            nrm = math.hypot(du, dw)
            if nrm < 0.3:
                continue
            a0 = np.array([x, y]) - np.array([du, dw]) / nrm * step * 0.3
            a1 = np.array([x, y]) + np.array([du, dw]) / nrm * step * 0.3
            cv2.arrowedLine(arrow_k, tuple(a0.astype(int)), tuple(a1.astype(int)), 1.0, 6, cv2.LINE_AA, tipLength=0.4)
            cv2.arrowedLine(arrow_w, tuple(a0.astype(int)), tuple(a1.astype(int)), 1.0, 2, cv2.LINE_AA, tipLength=0.4)
arrow_k, arrow_w = arrow_k[..., None], arrow_w[..., None]

in_view = []
for o in inlets:
    vx, vz = to_view(o["x"], o["z"])
    if 0 <= vx < VW and 0 <= vz < VH:
        in_view.append((o, int(vx), int(vz)))
print(f"{len(spawn) * res * res:.0f} m2 of road feed the window; {len(pools)} pools; {len(in_view)} inlets in view")

# frames -----------------------------------------------------------------------------------------------------------
bar = 70
FH = VH + bar
out_mp4 = args.rain / f"{name}.mp4"
ff = shutil.which("ffmpeg")
if ff:
    proc = subprocess.Popen([ff, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{VW}x{FH}", "-r", str(fps), "-i", "-",
                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart", str(out_mp4)], stdin=subprocess.PIPE)
    write = lambda fr: proc.stdin.write(fr.tobytes())
else:
    vw_ = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (VW, FH)); write = vw_.write


def text(im, s, p, size=0.8, colr=(255, 255, 255)):
    for th, cl in ((5, (0, 0, 0)), (2, colr)):
        cv2.putText(im, s, p, cv2.FONT_HERSHEY_SIMPLEX, size, cl, th, cv2.LINE_AA)


cur = np.zeros(0, np.int64); nxt = np.zeros(0, np.int64); sp = np.zeros(0); jx = np.zeros(0); jz = np.zeros(0)
trail = np.zeros((VH, VW), np.float32)
pdepth = np.zeros((H, W), np.float32)
road_px = np.argwhere(cov[..., 0] > 0.6)
drops_xy = np.zeros((0, 2), int); drops_age = np.zeros(0, int)
nvec = np.array([-sa, -ca]) / 1.0  # north in the picture
still_at = int((t_stop - 0.5) * fps)
for fr in range(frames):
    t = fr / fps
    raining = t_rain <= t < t_stop
    rain_min = np.clip((t - t_rain) / (t_stop - t_rain), 0, 1) * args.minutes
    # drops on the ground follow the drainage tree
    if raining:
        new = rng.choice(spawn, per_frame)
        cur = np.r_[cur, new]; nxt = np.r_[nxt, parent[new]]; sp = np.r_[sp, rng.random(per_frame)]
        jx = np.r_[jx, rng.uniform(-.38, .38, per_frame)]; jz = np.r_[jz, rng.uniform(-.38, .38, per_frame)]
    keep = nxt >= 0
    cur, nxt, sp, jx, jz = cur[keep], nxt[keep], sp[keep], jx[keep], jz[keep]
    sp = sp + speed[cur]
    for _ in range(4):
        m = sp >= 1
        if not m.any():
            break
        cur[m] = nxt[m]; sp[m] -= 1
        nxt[m] = parent[cur[m]]
        stop = m & (nxt < 0); sp[stop] = 0  # reached an outlet: gone next frame
    (ra, ca_), (rb, cb) = np.divmod(cur, W), np.divmod(np.where(nxt >= 0, nxt, cur), W)
    gx = x0 + (((1 - sp) * ca_ + sp * cb) + .5 + jx) * res; gz = z0 + (((1 - sp) * ra + sp * rb) + .5 + jz) * res
    X, Y = to_view(gx, gz)
    vis = (X >= 0) & (X < VW) & (Y >= 0) & (Y < VH)
    trail *= 0.8
    np.add.at(trail, (Y[vis].astype(int), X[vis].astype(int)), weight[cur[vis]])
    # the picture
    wet = np.clip((t - t_rain) / 3, 0, 1)
    img = bg * (1 - 0.2 * wet * cov)
    fa = np.clip((t - t_rain) / 4, 0, 1) if t < t_stop else np.exp(-(t - t_stop) / 2.5)
    a = np.clip(film * 1.3, 0, 1) * (0.7 * fa)
    img = img * (1 - a) + np.array([215, 110, 20], np.float32) * a
    if pools:
        for p in pools:
            L = level(p, p["inflow"] * rain_min)
            pdepth[p["r"], p["c"]] = np.clip(L - p["dem"], 0, None)
        pdx = view(pdepth)[..., None]
        a = np.clip(pdx / 0.003, 0, 1) * (0.45 + 0.4 * np.clip(pdx / 0.025, 0, 1))
        img = img * (1 - a) + np.array([215, 165, 70], np.float32) * a
    aw = 0.55 - 0.3 * np.clip((t - t_rain) / 2, 0, 1)  # arrows step back once the water shows the way
    img = img * (1 - 0.6 * aw * arrow_k)
    img = img * (1 - aw * arrow_w) + 255 * aw * arrow_w
    tr = cv2.dilate(np.clip(trail, 0, 1), np.ones((3, 3), np.uint8))[..., None]
    img = img * (1 - 0.9 * tr) + np.array([255, 120, 15], np.float32) * (0.9 * tr)
    img = np.clip(img, 0, 255).astype(np.uint8)
    # rain falling and landing
    if raining:
        lay = img.copy()
        for _ in range(160):
            x, y = int(rng.integers(0, VW)), int(rng.integers(0, VH))
            cv2.line(lay, (x, y), (x + 5, y + 22), (235, 235, 235), 1, cv2.LINE_AA)
        if len(road_px):
            pick = road_px[rng.integers(0, len(road_px), 30)]
            drops_xy = np.r_[drops_xy, pick[:, ::-1]]; drops_age = np.r_[drops_age, np.zeros(30, int)]
        img = cv2.addWeighted(lay, 0.45, img, 0.55, 0)
    if len(drops_age):
        lay = img.copy()
        for (x, y), ag in zip(drops_xy, drops_age):
            cv2.circle(lay, (int(x), int(y)), 2 + 2 * int(ag), (240, 240, 240), 1, cv2.LINE_AA)
        img = cv2.addWeighted(lay, 0.5, img, 0.5, 0)
        drops_age += 1
        keep = drops_age < 5
        drops_xy, drops_age = drops_xy[keep], drops_age[keep]
    # inlets
    for o, vx, vz in in_view:
        cv2.rectangle(img, (vx - 25, vz - 15), (vx + 25, vz + 15), (45, 45, 45), -1)
        for k_ in range(-20, 21, 8):
            cv2.line(img, (vx + k_, vz - 12), (vx + k_, vz + 12), (110, 110, 110), 2)
        cv2.circle(img, (vx, vz), 38, (0, 0, 230), 3, cv2.LINE_AA)
        tx_ = vx + 46 if vx < VW - 520 else vx - 520
        ty_ = vz - 10 if vz > 60 else vz + 60
        text(img, f"{o['kind']} #{o['id']}: {o['inflow_l_min']:.0f} L/min", (tx_, ty_), 0.75)
        text(img, f"{o['inflow_l_min'] * rain_min:,.0f} L in so far", (tx_, ty_ + 32), 0.75, (180, 230, 255))
    cv2.line(img, (30, VH - 30), (30 + int(1 / px), VH - 30), (255, 255, 255), 4)
    text(img, "1 m", (30, VH - 45), 0.8)
    a0 = np.array([VW - 60, 95]); a1 = a0 + nvec * 60
    cv2.arrowedLine(img, tuple((a0 - nvec * 10).astype(int)), tuple(a1.astype(int)), (255, 255, 255), 3, cv2.LINE_AA, tipLength=0.3)
    text(img, "N", tuple((a1 + nvec * 25 - np.array([10, -10])).astype(int)), 0.9)
    head = np.full((bar, VW, 3), 30, np.uint8)
    text(head, f"{what}, {wm:g} x {hm:g} m from above - rain {result['rain_mm_h']:g} mm/h - demo, inlet positions ASSUMED", (20, 30), 0.75)
    state = ("before the rain - arrows: which way the water will run" if t < t_rain else f"raining: {rain_min:4.1f} of {args.minutes:g} min"
             if raining else f"rain stopped after {args.minutes:g} min - the water drains, pools stay")
    text(head, state + "   (clock = rain time; moving water not to scale)", (20, 60), 0.7, (180, 230, 255))
    frame = np.vstack([head, img])
    if fr == still_at:
        cv2.imwrite(str(args.rain / f"{name}.png"), frame)
    write(frame)
if ff:
    proc.stdin.close(); proc.wait()
else:
    vw_.release()
print("wrote", out_mp4)
