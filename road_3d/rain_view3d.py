"""Rain on a street seen in perspective: the shallow-water model of rain_swe.py (same scheme, same time line) drawn from
a camera standing over the street, as two pictures side by side:
  left   the water as it would look: the road darkens as it gets wet, puddles mirror the walls, cars, trees and the
         sky (more at a low angle, Fresnel), glints drift with the flow, rain rings on the water, falling rain
  right  the same view in grey with the water depth in colour classes (as rain_swe.py --depth-colors), white trails
         that drift with the water (the flow, drawn faster than the water so it shows), and the drains with what they
         take now
Background: road_full.ply (everything the walk video saw: walls, cars, trees) drawn point by point with a depth
buffer; the road itself from road_surface_full.ply as a 2 cm texture; ground heights from road_surface_5cm.ply.
Water is drawn only where the road is seen, not behind cars or walls.

usage: rain_view3d.py <rain_sim output folder> <map folder> --spot x,z [--look 1|-1] [--back 12 --height 5 ...]
       --preview: only the still background and its mirror image, to set the camera
"""
import argparse, json, math, shutil, subprocess, time
from pathlib import Path
import numpy as np, cv2, torch
from scipy.ndimage import map_coordinates

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("rain", type=Path, help="rain_sim.py output folder (rain_grid.npz with outlet, rain_result.json)")
ap.add_argument("map", type=Path, help="map folder with road_full.ply, road_surface_full.ply, road_surface_5cm.ply")
ap.add_argument("--spot", required=True, help="x,z (map frame, metres; moved to the middle of the street)")
ap.add_argument("--look", type=int, default=1, choices=(1, -1), help="1: along the street toward the east, -1: toward the west")
ap.add_argument("--back", type=float, default=12.0, help="camera this far behind the spot, along the street (m)")
ap.add_argument("--side", type=float, default=0.0, help="camera this far to the right of the middle of the street (m)")
ap.add_argument("--height", type=float, default=5.0, help="camera height over the road (m)")
ap.add_argument("--ahead", type=float, default=4.0, help="the camera looks at the road this far past the spot (m)")
ap.add_argument("--fov", type=float, default=62.0, help="horizontal field of view, degrees")
ap.add_argument("--panel", default="960x640", help="size of each of the two pictures, pixels")
ap.add_argument("--max-dist", type=float, default=70.0, help="draw the scene up to this far (m)")
ap.add_argument("--splat", type=float, default=0.015, help="size of a point of the cloud (m)")
ap.add_argument("--min-neighbours", type=int, default=6, help="drop points with fewer points than this in their 18 cm box")
ap.add_argument("--flow-speed", type=float, default=4.0, help="the flow trails move this many times faster than the water")
ap.add_argument("--particles", type=int, default=2500)
ap.add_argument("--minutes", type=float, default=10.0, help="rain duration")
ap.add_argument("--after", type=float, default=5.0, help="minutes simulated after the rain")
ap.add_argument("--manning", type=float, default=0.015)
ap.add_argument("--cfl", type=float, default=0.5)
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--intro-seconds", type=float, default=1.5)
ap.add_argument("--lapse-seconds", type=float, default=12.0)
ap.add_argument("--real-seconds", type=float, default=8.0)
ap.add_argument("--after-seconds", type=float, default=5.0)
ap.add_argument("--name", default="street_B_3d")
ap.add_argument("--label", default="street B", help="name of the street in the heading")
ap.add_argument("--preview", action="store_true", help="write <name>_preview.png (background | mirror image) and stop")
args = ap.parse_args()
rng = np.random.default_rng(11)
f32 = np.float32
PW, PH = map(int, args.panel.lower().split("x"))
t_start = time.time()

g_ = np.load(args.rain / "rain_grid.npz")
res, x0, z0 = float(g_["res"]), float(g_["x0"]), float(g_["z0"])
mask, dem, outlet = g_["mask"], g_["dem"], g_["outlet"]
H, W = mask.shape
result = json.loads((args.rain / "rain_result.json").read_text(encoding="utf-8"))
outlets = result["outlets"]
ASSUMED = any(o["kind"] == "assumed inlet" for o in outlets)
n_in = sum(o["kind"] not in ("edge", "street end") for o in outlets)
INLETS = f"{n_in} ASSUMED inlets" if ASSUMED else f"{n_in} drains found in the video"
rain_ms = result["rain_mm_h"] / 1000 / 3600 * result["runoff_coefficient"]  # effective rain, m/s

# the street: centre and direction, as rain_swe.py ------------------------------------------------------------------
rr_, cc_ = np.nonzero(mask)
mx, mz = x0 + (cc_ + .5) * res, z0 + (rr_ + .5) * res
cx, cz = map(float, args.spot.split(","))
n5 = (mx - cx) ** 2 + (mz - cz) ** 2 < 5.0 ** 2
cx, cz = float(mx[n5].mean()), float(mz[n5].mean())
near = (mx - cx) ** 2 + (mz - cz) ** 2 < 10.0 ** 2
q = np.c_[mx[near] - mx[near].mean(), mz[near] - mz[near].mean()]
e = np.linalg.eigh(q.T @ q)[1][:, 1]
ang = math.atan2(e[1], e[0]) if e[0] >= 0 else math.atan2(-e[1], -e[0])
ex, ez = math.cos(ang) * args.look, math.sin(ang) * args.look   # the way the camera looks, (x, z)
rx, rz = -ez, ex                                                 # its right hand


def read_ply(path):
    with open(path, "rb") as fh:
        n = offset = 0
        while True:
            line = fh.readline(); offset += len(line)
            if line.startswith(b"element vertex"): n = int(line.split()[-1])
            if line.strip() == b"end_header": break
    return np.memmap(path, np.dtype([("p", "<f4", 3), ("c", "u1", 3)]), "r", offset, (n,))


# ground height (map y) on the 10 cm grid, filled out past the mapped road --------------------------------------------
s5 = np.array(read_ply(args.map / "road_surface_5cm.ply"))
gc5 = np.floor((s5["p"][:, 0] - x0) / res).astype(np.int64); gr5 = np.floor((s5["p"][:, 2] - z0) / res).astype(np.int64)
ok5 = (gc5 >= 0) & (gc5 < W) & (gr5 >= 0) & (gr5 < H)
k5 = gr5[ok5] * W + gc5[ok5]
cnt = np.bincount(k5, minlength=H * W).reshape(H, W)
gy = (np.bincount(k5, s5["p"][ok5, 1].astype(np.float64), minlength=H * W).reshape(H, W) / np.maximum(cnt, 1)).astype(f32)
filled = cnt > 0
for s_ in (1.5, 4, 10, 30, 100):
    den = cv2.GaussianBlur(filled.astype(f32), (0, 0), s_)
    new = (~filled) & (den > 1e-4)
    if new.any():
        num = cv2.GaussianBlur(gy * filled, (0, 0), s_)
        gy[new] = num[new] / den[new]; filled |= new
gy[~filled] = gy[filled].mean()
del s5


def ground_y(x, z):
    x, z = np.asarray(x, np.float64), np.asarray(z, np.float64)
    out = map_coordinates(gy, [np.atleast_1d((z - z0) / res - .5), np.atleast_1d((x - x0) / res - .5)], order=1, mode="nearest")
    return out.reshape(x.shape)


def smooth(x, a, b):
    t_ = np.clip((x - a) / (b - a), 0, 1); return t_ * t_ * (3 - 2 * t_)


# the camera -----------------------------------------------------------------------------------------------------------
cgx, cgz = cx - ex * args.back + rx * args.side, cz - ez * args.back + rz * args.side
C = np.array([cgx, float(ground_y(cgx, cgz)) + args.height, cgz])
tgx, tgz = cx + ex * args.ahead + rx * args.side, cz + ez * args.ahead + rz * args.side
fwd = np.array([tgx, float(ground_y(tgx, tgz)), tgz]) - C; fwd /= np.linalg.norm(fwd)
rgt = np.cross(fwd, [0.0, 1.0, 0.0]); rgt /= np.linalg.norm(rgt)
dn = np.cross(fwd, rgt)
foc = PW / 2 / math.tan(math.radians(args.fov) / 2)
bearing = math.degrees(math.atan2(ex, -ez)) % 360
compass = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"][int((bearing + 22.5) // 45) % 8]
print(f"street centre x {cx:.2f} z {cz:.2f}; camera x {C[0]:.2f} y {C[1]:.2f} z {C[2]:.2f}, looking {compass} "
      f"({bearing:.0f} deg), {math.degrees(math.asin(-fwd[1])):.1f} deg down", flush=True)
if not args.preview:  # where the clip was taken from, for the road viewer's map (rain_web.py)
    (args.rain / f"{args.name}.json").write_text(json.dumps({
        "video": f"{args.name}.mp4", "label": args.label, "cam": [round(float(C[0]), 3), round(float(C[2]), 3)],
        "cam_height_m": args.height, "look": [round(float(tgx), 3), round(float(tgz), 3)], "fov_deg": args.fov,
        "max_dist_m": args.max_dist, "rain_minutes": args.minutes, "after_minutes": args.after}, indent=1), encoding="utf-8")


def project(X, Y, Z):
    d = np.stack([np.asarray(X) - C[0], np.asarray(Y) - C[1], np.asarray(Z) - C[2]], -1)
    zc = d @ fwd
    zs = np.maximum(zc, 1e-3)
    return foc * (d @ rgt) / zs + PW / 2, foc * (d @ dn) / zs + PH / 2, zc


# a ray per pixel and where it meets the ground -----------------------------------------------------------------------
XX, YY = np.meshgrid(np.arange(PW, dtype=f32), np.arange(PH, dtype=f32))
Dv = fwd + ((XX + .5 - PW / 2) / foc)[..., None] * rgt + ((YY + .5 - PH / 2) / foc)[..., None] * dn
Dv /= np.linalg.norm(Dv, axis=2, keepdims=True)
cosax = Dv @ fwd                      # camera depth = distance along the ray x this
dy = Dv[..., 1]
hitp = dy < -0.005
tg = np.where(hitp, (C[1] - float(ground_y(cx, cz))) / np.maximum(-dy, 1e-4), 1e3)
for _ in range(14):  # fixed point: the ground is nearly flat along any ray
    tt = np.clip(tg, 0, 400)
    tg = np.where(hitp, (C[1] - ground_y(C[0] + tt * Dv[..., 0], C[2] + tt * Dv[..., 2])) / np.maximum(-dy, 1e-4), 1e3)
gvalid = hitp & (tg > 0) & (tg < args.max_dist)
tg = np.where(gvalid, tg, 1e3)
GX = (C[0] + tg * Dv[..., 0]).astype(f32); GZ = (C[2] + tg * Dv[..., 2]).astype(f32)
gzc = np.where(gvalid, tg * cosax, np.inf)          # camera depth of the ground
el = np.clip(-dy, 1e-3, 1.0).astype(f32)                         # sine of the angle under the horizon = cos of the angle to the normal
fp = np.where(gvalid, tg / foc / np.sqrt(el), 1.0).astype(f32)    # ground footprint of a pixel (m)


# the scene, point by point, with a depth buffer (GPU) ------------------------------------------------------------------
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
Ct, Ft, Rt, Dt = (torch.tensor(v_, dtype=torch.float32, device=dev) for v_ in (C, fwd, rgt, dn))
I64MAX = torch.iinfo(torch.int64).max
IDBITS = 26


def render(P_np):
    """depth-buffered splats: index of the nearest point at each pixel (-1: none) and its camera depth"""
    buf = torch.full((PH * PW,), I64MAX, dtype=torch.int64, device=dev)
    for a in range(0, len(P_np), 4_000_000):
        P = torch.as_tensor(P_np[a:a + 4_000_000], device=dev)
        d = P - Ct
        zc = d @ Ft
        zs = zc.clamp(min=1e-3)
        u = foc * (d @ Rt) / zs + PW / 2; v = foc * (d @ Dt) / zs + PH / 2
        ok = (zc > 0.3) & (u > -8) & (u < PW + 8) & (v > -8) & (v < PH + 8)
        idx = torch.nonzero(ok).squeeze(1)
        zc, u, v = zc[idx], u[idx], v[idx]
        key = ((zc * 1000).long() << IDBITS) | (idx + a)
        ks = torch.clamp(torch.ceil(foc * args.splat / zc), 1, 7).long()
        for kk in torch.unique(ks).tolist():
            m = ks == kk
            u0 = torch.floor(u[m] - kk / 2 + .5).long(); v0 = torch.floor(v[m] - kk / 2 + .5).long(); km = key[m]
            for oy in range(kk):
                for ox in range(kk):
                    pu, pv = u0 + ox, v0 + oy
                    inn = (pu >= 0) & (pu < PW) & (pv >= 0) & (pv < PH)
                    buf.scatter_reduce_(0, (pv * PW + pu)[inn], km[inn], reduce="amin")
    have = buf != I64MAX
    ii = torch.where(have, buf & ((1 << IDBITS) - 1), torch.full_like(buf, -1))
    dep = torch.where(have, (buf >> IDBITS).double() / 1000, torch.full_like(buf, float("inf"), dtype=torch.float64))
    return ii.view(PH, PW).cpu().numpy(), dep.view(PH, PW).cpu().numpy()


def finish(col, dep):
    """drop points seen through gaps of nearer surfaces, fill small holes"""
    valid = np.isfinite(dep)
    dd = np.where(valid, dep, 1e6).astype(f32)
    dmin = cv2.erode(dd, np.ones((5, 5), np.uint8))
    valid &= ~(dd > dmin * 1.08 + 0.25)
    w = valid.astype(f32)
    colw = np.where(valid[..., None], col, 0).astype(f32) * w[..., None]
    dz = np.where(valid, dep, 0).astype(f32) * w
    oc = np.where(valid[..., None], col, 0).astype(f32); od = np.where(valid, dep, 0).astype(f32); done = valid.copy()
    for s_ in (0.8, 1.6, 3.0):
        den_ = cv2.GaussianBlur(w, (0, 0), s_)
        new_ = (~done) & (den_ > 0.12)
        if new_.any():
            num_ = cv2.GaussianBlur(colw, (0, 0), s_); nd_ = cv2.GaussianBlur(dz, (0, 0), s_)
            oc[new_] = num_[new_] / den_[new_][:, None]; od[new_] = nd_[new_] / den_[new_]; done |= new_
    od[~done] = np.inf
    return oc, od, done


SKY_H = np.array([206, 201, 196], f32)   # overcast sky, BGR: at the horizon
SKY_Z = np.array([176, 168, 160], f32)   # and higher up


def sky(dir_up):
    a_ = np.clip(dir_up / 0.45, 0, 1)[..., None]
    return SKY_H * (1 - a_) + SKY_Z * a_


# points near the camera
reach = args.max_dist + 10
full = read_ply(args.map / "road_full.ply")
Pk, Ck = [], []
hf = np.array([fwd[0], fwd[2]]); hf /= np.linalg.norm(hf)
for s in range(0, len(full), 4_000_000):
    b = np.array(full[s:s + 4_000_000])
    dx_, dz_ = b["p"][:, 0] - C[0], b["p"][:, 2] - C[2]
    ok = (dx_ ** 2 + dz_ ** 2 < reach ** 2) & (dx_ * hf[0] + dz_ * hf[1] > -2.0)
    Pk.append(b["p"][ok]); Ck.append(b["c"][ok])
P_all = np.concatenate(Pk); C_all = np.concatenate(Ck)[:, ::-1].astype(f32)  # BGR
del Pk, Ck, full
# stray points floating in the air: drop points alone in their 6 cm cell with no more than a few in the cells around
vk = np.floor(P_all / 0.06).astype(np.int64)
vk -= vk.min(0)
dims = vk.max(0) + 3
key_ = ((vk[:, 0] + 1) * dims[1] + vk[:, 1] + 1) * dims[2] + vk[:, 2] + 1
uk, inv, cnt_ = np.unique(key_, return_inverse=True, return_counts=True)
nb = np.zeros(len(uk), np.int64)
for ox in (-1, 0, 1):
    for oy in (-1, 0, 1):
        for oz in (-1, 0, 1):
            kk_ = uk + (ox * dims[1] + oy) * dims[2] + oz
            pos = np.clip(np.searchsorted(uk, kk_), 0, len(uk) - 1)
            nb += np.where(uk[pos] == kk_, cnt_[pos], 0)
keep_ = nb[inv] >= args.min_neighbours
print(f"stray points dropped: {(~keep_).sum():,} of {len(P_all):,}", flush=True)
P_all, C_all = P_all[keep_], C_all[keep_]
del vk, key_, uk, inv, cnt_, nb, keep_
assert len(P_all) < (1 << IDBITS)
ha_all = P_all[:, 1] - ground_y(P_all[:, 0], P_all[:, 2])   # height over the ground
print(f"{len(P_all):,} points within {reach:.0f} m ({time.time() - t_start:.0f} s)", flush=True)

ii, dep = render(P_all)
col = np.where((ii >= 0)[..., None], C_all[np.maximum(ii, 0)], 0)
pc, pd, pdone = finish(col, dep)
# what the camera sees: is it standing on the ground, in front of it (a car, a wall), or nothing
Pp = C + (np.where(np.isfinite(pd), pd, 0) / cosax)[..., None] * Dv
ha_p = np.where(np.isfinite(pd), Pp[..., 1] - ground_y(Pp[..., 0], Pp[..., 2]), -1)
occ = np.isfinite(pd) & (ha_p > 0.12) & (pd < gzc - 0.05)
occ_s = cv2.GaussianBlur(occ.astype(f32), (0, 0), 0.6)
gvis = gvalid.astype(f32) * (1 - occ_s)              # road seen, 0..1
wfade = (1 - smooth(tg, 40.0, 55.0)).astype(f32)      # water is drawn up to ~50 m

# mirror image: everything over the ground flipped under it, seen by the same camera (puddles reflect it)
up_ = ha_all > 0.10
Pm = P_all[up_].copy(); Pm[:, 1] -= 2 * ha_all[up_]
iim, depm = render(Pm)
colm = np.where((iim >= 0)[..., None], C_all[up_][np.maximum(iim, 0)], 0)
depm = np.where(depm > gzc - 0.2, depm, np.inf)       # behind the water surface only
rc, rd, rdone = finish(colm, depm)
refl = np.where(rdone[..., None], rc, sky(-dy))       # the mirrored ray looks up as far as this one looks down
refl = cv2.GaussianBlur(refl.astype(f32), (0, 0), 0.8)
refl_soft = cv2.GaussianBlur(refl, (0, 0), 6.0)
del Pm, iim, depm, colm
print(f"scene drawn: points on {pdone.mean() * 100:.0f} % of the picture, ground seen on {(gvis > 0.5).mean() * 100:.0f} %, "
      f"mirror on {rdone.mean() * 100:.0f} % ({time.time() - t_start:.0f} s)", flush=True)

# the road as a 2 cm texture (sharper than the points), with mip levels for the far road ----------------------------
tp = 0.02
gxs, gzs = GX[gvalid], GZ[gvalid]
tx0, tz0 = float(gxs.min()) - 0.5, float(gzs.min()) - 0.5
TW_, TH_ = int((gxs.max() + 0.5 - tx0) / tp) + 1, int((gzs.max() + 0.5 - tz0) / tp) + 1
sf_ = read_ply(args.map / "road_surface_full.ply")
csum = np.zeros((TH_ * TW_, 3)); ccnt = np.zeros(TH_ * TW_); ysum = np.zeros(TH_ * TW_)
for s in range(0, len(sf_), 4_000_000):
    b = np.array(sf_[s:s + 4_000_000])
    tx = np.floor((b["p"][:, 0] - tx0) / tp).astype(np.int64); tz = np.floor((b["p"][:, 2] - tz0) / tp).astype(np.int64)
    ok = (tx >= 0) & (tx < TW_) & (tz >= 0) & (tz < TH_)
    k = tz[ok] * TW_ + tx[ok]
    ccnt += np.bincount(k, minlength=TH_ * TW_); ysum += np.bincount(k, b["p"][ok, 1].astype(np.float64), minlength=TH_ * TW_)
    for a in range(3):
        csum[:, a] += np.bincount(k, b["c"][ok, a], minlength=TH_ * TW_)
del sf_
have = (ccnt > 0).reshape(TH_, TW_).astype(f32)
tcol = (csum / np.maximum(ccnt, 1)[:, None]).reshape(TH_, TW_, 3).astype(f32)[..., ::-1]
num = cv2.GaussianBlur(tcol * have[..., None], (0, 0), 1.5); den = cv2.GaussianBlur(have, (0, 0), 1.5)
tcol = np.where(have[..., None] > 0, tcol, num / np.maximum(den, 1e-6)[..., None])
tcov = cv2.GaussianBlur((den > 0.15).astype(f32), (0, 0), 1.0)
zf = (ysum / np.maximum(ccnt, 1)).reshape(TH_, TW_).astype(f32)
zf = cv2.GaussianBlur(zf * have, (0, 0), 1.0) / np.maximum(cv2.GaussianBlur(have, (0, 0), 1.0), 1e-6)
rough = np.clip(zf - cv2.GaussianBlur(zf, (0, 0), 4.0), -0.0025, 0.0025) * (tcov > 0.5)
del csum, ccnt, ysum, num, zf
TXp = ((GX - tx0) / tp - .5).astype(f32); TZp = ((GZ - tz0) / tp - .5).astype(f32)
lvl = np.clip(np.log2(np.maximum(fp, 1e-6) / tp), 0, 4)


def sample_mip(img, n=5):
    """the texture at each pixel, from the mip level that fits the pixel's footprint on the ground"""
    out, cur = 0, img
    for l in range(n):
        s_ = 2.0 ** l
        m_ = cv2.remap(cur, (TXp + .5) / s_ - .5, (TZp + .5) / s_ - .5, cv2.INTER_CUBIC if l == 0 else cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        w_ = np.clip(1 - np.abs(lvl - l), 0, 1)
        out = out + (w_[..., None] * m_ if m_.ndim == 3 else w_ * m_)
        cur = cv2.pyrDown(cur)
    return out


cov_v = np.clip(sample_mip(tcov), 0, 1) * gvalid
tc_v = sample_mip(tcol * tcov[..., None]) / np.maximum(cov_v, 1e-3)[..., None]
rough_v = sample_mip(rough) * gvalid
# background: the road texture where the road is seen, the points elsewhere, sky where there is nothing
below = dy < 0
bg = pc.copy()
void = ~pdone & ~((cov_v > 0.3) & (gvis > 0.5))
if void.any():
    # what the walk video never saw: below the horizon a plain dull colour (the mean of what is seen there, darker),
    # faded in from the edges; above it the sky
    w_ = pdone.astype(f32)
    dull = SKY_H * 0.93
    num_ = cv2.GaussianBlur(pc * w_[..., None], (0, 0), 3); den_ = cv2.GaussianBlur(w_, (0, 0), 3)
    a_ = smooth(den_, 0.05, 0.5)[..., None]
    near_fill = (num_ / np.maximum(den_, 1e-6)[..., None]) * a_ + dull * (1 - a_)
    horizon = smooth(-dy, -0.01, 0.03)[..., None]           # 0 above the horizon, 1 under it
    fillc = near_fill * horizon + sky(dy) * (1 - horizon)
    bg[void] = fillc[void]
ga = (cov_v * gvis)[..., None]
bg = bg * (1 - ga) + np.clip(tc_v, 0, 255) * ga
road_v = cov_v * gvis                                   # road surface seen, 0..1
print(f"road texture {TW_} x {TH_} at {tp * 100:.0f} cm ({time.time() - t_start:.0f} s)", flush=True)

# the sim grid seen from the camera
gr_ = (gzs - z0) / res; gc_ = (gxs - x0) / res
br0, br1 = max(int(gr_.min()) - 3, 0), min(int(gr_.max()) + 4, H)
bc0, bc1 = max(int(gc_.min()) - 3, 0), min(int(gc_.max()) + 4, W)
mapx_s = np.where(gvalid, (GX - x0) / res - .5 - bc0, -10).astype(f32)
mapy_s = np.where(gvalid, (GZ - z0) / res - .5 - br0, -10).astype(f32)


def view(a):
    return cv2.remap(np.ascontiguousarray(a, dtype=f32), mapx_s, mapy_s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def text(im, s, p, size=0.75, colr=(255, 255, 255)):
    for th, cl in ((5, (0, 0, 0)), (2, colr)):
        cv2.putText(im, s, p, cv2.FONT_HERSHEY_SIMPLEX, size, cl, th, cv2.LINE_AA)


# drains in view
in_view = []
for o in outlets:
    if o["kind"] in ("edge", "street end"):
        continue
    gyo = float(ground_y(o["x"], o["z"]))
    u_, v_, zc_ = project(o["x"], gyo, o["z"])
    u_, v_, zc_ = float(u_), float(v_), float(zc_)
    nm_ = o.get("name", f"#{o['id']}")
    if zc_ > 1 and 0 <= u_ < PW and 0 <= v_ < PH and gvis[int(v_), int(u_)] > 0.5 and zc_ < 50:
        in_view.append((o, u_, v_, zc_))
    elif -30 < zc_ < 70 and math.hypot(o["x"] - C[0], o["z"] - C[2]) < 70:   # near but left out: say why
        why = ("behind the camera" if zc_ <= 1 else "beyond 50 m" if zc_ >= 50 else "outside the picture"
               if not (0 <= u_ < PW and 0 <= v_ < PH) else
               f"hidden (what the camera sees there stands {ha_p[int(v_), int(u_)]:.2f} m over the road)")
        print(f"  {nm_}: {zc_:.1f} m ahead, {why}", flush=True)
print(f"{len(in_view)} drains in view: {', '.join(o.get('name', '#' + str(o['id'])) for o, *_ in in_view)}", flush=True)

if args.preview:
    left = bg.copy()
    mv = view(mask[br0:br1, bc0:bc1].astype(f32)) * gvis
    left = left * (1 - 0.35 * mv[..., None]) + np.array([255, 160, 60], f32) * (0.35 * mv[..., None])
    left = np.clip(left, 0, 255).astype(np.uint8)
    for o, u_, v_, zc_ in in_view:
        r_ = max(3, int(foc * 0.35 / zc_))
        cv2.ellipse(left, (int(u_), int(v_)), (r_, max(2, int(r_ * el[int(v_), int(u_)]))), 0, 0, 360, (0, 215, 255), 2, cv2.LINE_AA)
        text(left, f"#{o['id']}", (int(u_) + r_ + 3, int(v_)), 0.5)
    out = np.hstack([left, np.clip(refl, 0, 255).astype(np.uint8)])
    cv2.imwrite(str(args.rain / f"{args.name}_preview.png"), out)
    print(f"-> {args.rain / (args.name + '_preview.png')}")
    raise SystemExit

# the shallow-water model, as rain_swe.py ------------------------------------------------------------------------------
tdev = dev
T32 = torch.float32
Mk = torch.as_tensor(mask, device=tdev)
Mf = Mk.to(T32)
zt = torch.as_tensor(np.nan_to_num(dem, nan=0.0).astype(f32), device=tdev)
ot = torch.as_tensor(outlet.astype(np.int64), device=tdev)
sink = (ot >= 0) & Mk
sink_idx = torch.nonzero(sink.ravel()).squeeze(1)
sink_out = ot.ravel()[sink_idx]
fx = Mk[:, :-1] & Mk[:, 1:]; fy = Mk[:-1, :] & Mk[1:, :]
h = torch.zeros((H, W), device=tdev, dtype=T32)
qx = torch.zeros((H, W - 1), device=tdev, dtype=T32); qy = torch.zeros((H - 1, W), device=tdev, dtype=T32)
taken = torch.zeros(len(outlets), device=tdev, dtype=torch.float64)
G, N2, DX = 9.81, args.manning ** 2, res
t_sim, steps, rain_end = 0.0, 0, args.minutes * 60
THETA = 0.7


def face(q, eL, eR, zL, zR, act, dt, axis):
    hf_ = (torch.maximum(eL, eR) - torch.maximum(zL, zR)).clamp(min=0)
    hs = hf_.clamp(min=1e-5)
    if axis == 1:
        qm, qp = torch.cat([q[:, :1], q[:, :-1]], 1), torch.cat([q[:, 1:], q[:, -1:]], 1)
        am, ap_ = torch.cat([act[:, :1], act[:, :-1]], 1), torch.cat([act[:, 1:], act[:, -1:]], 1)
    else:
        qm, qp = torch.cat([q[:1], q[:-1]], 0), torch.cat([q[1:], q[-1:]], 0)
        am, ap_ = torch.cat([act[:1], act[:-1]], 0), torch.cat([act[1:], act[-1:]], 0)
    qbar = THETA * q + (1 - THETA) / 2 * (torch.where(am, qm, q) + torch.where(ap_, qp, q))
    qn = (qbar - G * hs * dt * (eR - eL) / DX) / (1 + G * dt * N2 * q.abs() / hs ** (7 / 3))
    return torch.where(act & (hf_ > 1e-5), qn, torch.zeros_like(qn))


def step(dt):
    global h, qx, qy, t_sim, steps
    eta = zt + h
    qx = face(qx, eta[:, :-1], eta[:, 1:], zt[:, :-1], zt[:, 1:], fx, dt, 1)
    qy = face(qy, eta[:-1, :], eta[1:, :], zt[:-1, :], zt[1:, :], fy, dt, 0)
    out = torch.zeros_like(h)
    out[:, :-1] += qx.clamp(min=0); out[:, 1:] += (-qx).clamp(min=0)
    out[:-1, :] += qy.clamp(min=0); out[1:, :] += (-qy).clamp(min=0)
    out *= dt / DX
    fac = torch.where(out > h, h / out.clamp(min=1e-12), torch.ones_like(h))
    qx = torch.where(qx > 0, qx * fac[:, :-1], qx * fac[:, 1:])
    qy = torch.where(qy > 0, qy * fac[:-1, :], qy * fac[1:, :])
    dh = torch.zeros_like(h)
    dh[:, :-1] -= qx; dh[:, 1:] += qx
    dh[:-1, :] -= qy; dh[1:, :] += qy
    h = (h + dh * (dt / DX)).clamp(min=0)
    if t_sim < rain_end:
        h = h + Mf * (rain_ms * min(dt, rain_end - t_sim))
    hv_ = h.ravel()[sink_idx]
    taken.index_add_(0, sink_out, hv_.double() * DX * DX)
    h.view(-1)[sink_idx] = 0
    t_sim += dt; steps += 1


def run_to(t_target, cap=0.25):
    while t_sim < t_target - 1e-9:
        hm_ = float(h.max())
        step(min(cap, args.cfl * DX / math.sqrt(G * max(hm_, 1e-4))))


def state_crop():
    qxc = torch.zeros_like(h); qxc[:, :-1] += qx; qxc[:, 1:] += qx
    qyc = torch.zeros_like(h); qyc[:-1, :] += qy; qyc[1:, :] += qy
    hh = h.clamp(min=1e-3)
    u = torch.where(h > 5e-4, 0.5 * qxc / hh, torch.zeros_like(h))
    v = torch.where(h > 5e-4, 0.5 * qyc / hh, torch.zeros_like(h))
    return torch.stack([h, u, v])[:, br0:br1, bc0:bc1].cpu().numpy()


# time line, as rain_swe.py ------------------------------------------------------------------------------------------
fps = args.fps
ni, nl, nr, na = (int(s * fps) for s in (args.intro_seconds, args.lapse_seconds, args.real_seconds, args.after_seconds))
lapse_end = rain_end - args.real_seconds
sched = ([("intro", 0.0)] * ni + [("lapse", lapse_end * (k + 1) / nl) for k in range(nl)]
         + [("real", lapse_end + (k + 1) / fps) for k in range(nr)]
         + [("after", rain_end + args.after * 60 * (k + 1) / na) for k in range(na)])
speedup = lapse_end / args.lapse_seconds


# moving surface texture on the ground (2 cm), fine and coarse (for the far road)
NZ = np.zeros((TH_, TW_), f32)
for s_, w_ in ((2, 1.0), (6, 2.5), (16, 3.0)):
    NZ += w_ * cv2.GaussianBlur(rng.standard_normal((TH_, TW_)).astype(f32), (0, 0), s_)
NZ -= NZ.min(); NZ /= NZ.max()
NZF = cv2.GaussianBlur(NZ, (0, 0), 6)
wfar = smooth(fp, 0.03, 0.12)

DEPTH_EDGES = np.array([0.0005, 0.002, 0.005, 0.01, 0.02, 0.03])  # m, as rain_swe.py
DEPTH_RGB = ["#cfefff", "#7cc8ff", "#2e86ff", "#1d3fcf", "#8a2be2", "#ff2d95"]
DEPTH_BGR = np.array([[int(c[5:7], 16), int(c[3:5], 16), int(c[1:3], 16)] for c in DEPTH_RGB], f32)
DEPTH_LABELS = ["0.5-2 mm", "2-5 mm", "5-10 mm", "1-2 cm", "2-3 cm", "3 cm +"]
TINT = np.array([120, 112, 100], f32)    # murky runoff, BGR
F0 = 0.02
FRES = F0 + (1 - F0) * (1 - el) ** 5     # Schlick: water reflects more the lower the camera looks across it

bar, LEG = 74, 84
FW, FH = 2 * PW, bar + PH + LEG
legend = np.full((LEG, FW, 3), 30, np.uint8)
text(legend, "right, water depth:", (20, 32), 0.62)
x_ = 20 + cv2.getTextSize("right, water depth:", cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)[0][0] + 18
for c_, lab in zip(DEPTH_BGR, DEPTH_LABELS):
    cv2.rectangle(legend, (x_, 12), (x_ + 36, 38), tuple(int(v_) for v_ in c_), -1)
    cv2.rectangle(legend, (x_, 12), (x_ + 36, 38), (200, 200, 200), 1)
    text(legend, lab, (x_ + 44, 32), 0.6)
    x_ += 44 + cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0] + 28
text(legend, "no colour: under 0.5 mm", (x_, 32), 0.55, (190, 190, 190))
text(legend, f"white trails: the water moving (drawn {args.flow_speed:g}x faster than it flows, so it shows)    "
             f"yellow rings: drains found in the video, with what goes in now", (20, 70), 0.58, (220, 220, 220))

out_mp4 = args.rain / f"{args.name}.mp4"
ff = shutil.which("ffmpeg")
proc = subprocess.Popen([ff, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{FW}x{FH}", "-r", str(fps), "-i", "-",
                         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(out_mp4)], stdin=subprocess.PIPE)

# rain impacts: anywhere on the road seen within 25 m, as many per square metre as rain_swe.py
cand_imp = np.flatnonzero(((gvis > 0.5) & (tg < 25) & (cov_v > 0.5)).ravel())
area_px = ((tg / foc) ** 2 / el).ravel()
p_imp = area_px[cand_imp] / area_px[cand_imp].sum()
n_imp = int(min(area_px[cand_imp].sum() * 1.9, 2500))
imp = np.zeros((0, 3), f32); imp_age = np.zeros(0, np.int32)       # (u, v, camera depth), age in frames
# falling rain: drops in the view volume
ND = 900


def spawn_drops(n):
    uu_ = rng.random(n) * PW; vv_ = rng.random(n) * PH
    zc_ = (1.5 ** 3 + rng.random(n) * (25.0 ** 3 - 1.5 ** 3)) ** (1 / 3)
    d_ = fwd + ((uu_ - PW / 2) / foc)[:, None] * rgt + ((vv_ - PH / 2) / foc)[:, None] * dn
    return C + d_ * zc_[:, None]


drops = spawn_drops(ND)
WIND = np.array([0.6, -7.5, 0.25])      # m/s
# flow particles (ground x, z) and their trails
pp = np.zeros((args.particles, 2)); page = np.full(args.particles, 10 ** 6)
trail = np.zeros((PH, PW), f32)
wet = np.zeros((PH, PW), f32)
hist = []
stills = {"lapse": int(ni + nl * 0.5), "real": ni + nl + nr // 2, "after": ni + nl + nr + na - 1}
heading = (f"{args.label} seen from {args.height:g} m up, looking {compass} - shallow-water model on the road from the walk video - "
           f"rain {result['rain_mm_h']:g} mm/h for {args.minutes:g} min - {INLETS} - demo")
t0 = time.time()
for fr, (mode, ts) in enumerate(sched):
    run_to(ts, 1.0 / fps if mode == "real" else 0.25)
    hist.append((t_sim, taken.cpu().numpy().copy()))
    hc, uc, vc = state_crop()
    hv = view(hc) * gvalid * (wfade > 0); uv = view(uc); vv = view(vc)
    spd = np.hypot(uv, vv)
    tv = fr / fps
    raining = mode in ("lapse", "real")
    mood = {"intro": 0.0, "lapse": min(1.0, (fr - ni) / 15), "real": 1.0, "after": max(0.45, 1 - (fr - ni - nl - nr) / 60)}[mode]
    he = np.where(hv > 2e-4, hv - 0.6 * rough_v, 0)
    aw = smooth(he, 0.0018, 0.0028) * gvis * wfade
    wet = np.maximum(wet, np.maximum(smooth(hv, 0.0001, 0.0006), min(t_sim / 40.0, 1.0) if t_sim > 0 else 0.0))
    # surface texture carried along the flow, two phases crossfaded (as rain_swe.py)
    Tp = 1.2
    p1 = (tv / Tp) % 1.0; p2 = (p1 + 0.5) % 1.0
    w1 = 1 - abs(2 * p1 - 1)
    ft = 0
    for nz_, wn_ in ((NZ, 1 - wfar), (NZF, wfar)):
        n1 = cv2.remap(nz_, TXp - uv * (p1 * Tp / tp), TZp - vv * (p1 * Tp / tp), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        n2 = cv2.remap(nz_, TXp - uv * (p2 * Tp / tp), TZp - vv * (p2 * Tp / tp), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        ft = ft + wn_ * (w1 * n1 + (1 - w1) * n2)
    ft = ft.astype(f32)
    glint = smooth(ft, 0.55, 0.8) * smooth(spd, 0.008, 0.06) * aw * (1 - 0.6 * wfar)
    # rain rings on the water, splashes on the wet road
    if raining:
        pick = rng.choice(cand_imp, n_imp, p=p_imp)
        pv_, pu_ = np.divmod(pick, PW)
        imp = np.r_[imp, np.c_[pu_ + rng.random(n_imp), pv_ + rng.random(n_imp), gzc.ravel()[pick]].astype(f32)]
        imp_age = np.r_[imp_age, np.zeros(n_imp, np.int32)]
    rip = np.zeros((PH, PW), f32); spl = np.zeros((PH, PW), f32)
    for (u_, v_, z_), ag in zip(imp, imp_age):
        iu, iv = int(u_), int(v_)
        rr = foc * (0.02 + 0.03 * int(ag)) / z_
        if aw[iv, iu] > 0.5:
            if rr >= 0.7:
                cv2.ellipse(rip, (int(u_ * 16), int(v_ * 16)), (int(rr * 16), max(8, int(rr * el[iv, iu] * 16))), 0, 0, 360,
                            float(1.0 - ag / 7), 1, cv2.LINE_AA, 4)
        elif ag == 0 and z_ < 12:
            cv2.circle(spl, (int(u_ * 16), int(v_ * 16)), 16, 1.0, -1, cv2.LINE_AA, 4)
    imp_age += 1
    keep = imp_age < 7
    imp, imp_age = imp[keep], imp_age[keep]
    rip = cv2.GaussianBlur(rip, (0, 0), 0.5); spl = cv2.GaussianBlur(spl, (0, 0), 0.5)
    # bent reflections: the slope of the moving surface and of the rings shifts what the water mirrors
    gx_ = cv2.Sobel(ft, cv2.CV_32F, 1, 0, ksize=3) * 6 + cv2.Sobel(rip, cv2.CV_32F, 1, 0, ksize=3) * 2.5
    gy_ = cv2.Sobel(ft, cv2.CV_32F, 0, 1, ksize=3) * 6 + cv2.Sobel(rip, cv2.CV_32F, 0, 1, ksize=3) * 2.5
    refl_d = cv2.remap(refl, XX + gx_ * aw, YY + gy_ * aw, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # left: as it would look ---------------------------------------------------------------------------------------
    img = bg * (1 - 0.14 * mood)
    img = img * (1 - 0.30 * wet * road_v)[..., None]                     # wet concrete is darker
    img = img * (1 - 0.07 * mood * (1 - road_v))[..., None]              # and so is everything else
    img = img * (1 - 0.45 * aw)[..., None] + TINT * (0.10 * aw)[..., None]
    Fw = np.clip(0.28 + 1.6 * FRES, 0, 0.9)
    R = np.clip(aw * Fw + 0.30 * glint + 0.45 * rip * aw, 0, 0.92)
    img = img * (1 - R)[..., None] + refl_d * R[..., None]
    Rs = (0.55 * FRES * wet * road_v * (1 - aw))[..., None]               # a wet road is a little shiny too
    img = img * (1 - Rs) + refl_soft * Rs
    img = img + (235 - img) * (0.6 * spl * wet)[..., None]
    fog = (0.28 * mood * (1 - np.exp(-np.minimum(np.where(np.isfinite(pd), pd, 200), gzc) / 45.0)))[..., None]
    img = img * (1 - fog) + SKY_H * fog
    if raining:
        drops += WIND / fps
        lay = np.zeros((PH, PW), f32)
        u1, v1, z1 = project(drops[:, 0], drops[:, 1], drops[:, 2])
        u2, v2, _ = project(drops[:, 0] - WIND[0] * 0.022, drops[:, 1] - WIND[1] * 0.022, drops[:, 2] - WIND[2] * 0.022)
        for a_, b_, c_, d_, z_ in zip(u1, v1, u2, v2, z1):
            if 0.5 < z_ and -50 < a_ < PW + 50 and -50 < b_ < PH + 50:
                cv2.line(lay, (int(a_ * 8), int(b_ * 8)), (int(c_ * 8), int(d_ * 8)), float(np.clip(2.2 / z_, 0.12, 0.6)),
                         2 if z_ < 3 else 1, cv2.LINE_AA, 3)
        img = img + (228 - img) * lay[..., None]
        gone = (drops[:, 1] < ground_y(drops[:, 0], drops[:, 2])) | (z1 < 0.5) | (u1 < -60) | (u1 > PW + 60) | (v1 > PH + 60)
        if gone.any():
            drops[gone] = spawn_drops(int(gone.sum()))
    left = np.clip(img, 0, 255).astype(np.uint8)

    # right: depth classes and flow ---------------------------------------------------------------------------------
    gray = cv2.cvtColor(np.clip(bg, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(f32)
    img2 = np.repeat((gray * 0.55 + 22)[..., None], 3, 2)
    kc = np.digitize(hv, DEPTH_EDGES) - 1
    ac = np.where(kc < 0, 0.0, np.where(kc == 0, 0.5, 0.78)).astype(f32) * gvis * wfade
    img2 = img2 * (1 - ac)[..., None] + DEPTH_BGR[np.clip(kc, 0, len(DEPTH_BGR) - 1)] * ac[..., None]
    # particles drift with the water; trails fade
    dt_p = args.flow_speed / fps
    live = page < 10 ** 6
    old = pp.copy()
    for _ in range(2):
        r_ = (pp[:, 1] - z0) / res - .5 - br0; c_ = (pp[:, 0] - x0) / res - .5 - bc0
        pp[:, 0] += map_coordinates(uc, [r_, c_], order=1, mode="constant") * dt_p / 2
        pp[:, 1] += map_coordinates(vc, [r_, c_], order=1, mode="constant") * dt_p / 2
    page += 1
    r_ = (pp[:, 1] - z0) / res - .5 - br0; c_ = (pp[:, 0] - x0) / res - .5 - bc0
    hp = map_coordinates(hc, [r_, c_], order=1, mode="constant")
    sp = np.hypot(map_coordinates(uc, [r_, c_], order=1, mode="constant"), map_coordinates(vc, [r_, c_], order=1, mode="constant"))
    yo, yn = ground_y(old[:, 0], old[:, 1]), ground_y(pp[:, 0], pp[:, 1])
    ua, va, za = project(old[:, 0], yo, old[:, 1]); ub, vb, zb = project(pp[:, 0], yn, pp[:, 1])
    ir, ic = np.clip(np.round(r_).astype(int) + br0, 0, H - 1), np.clip(np.round(c_).astype(int) + bc0, 0, W - 1)
    inside = (ub >= 0) & (ub < PW - 1) & (vb >= 0) & (vb < PH - 1) & (zb > 0.5)
    seen = np.zeros(len(pp), bool)
    seen[inside] = gvis[vb[inside].astype(int), ub[inside].astype(int)] > 0.5
    dead = ~live | (page > 75) | (hp < 5e-4) | (sp < 0.008) | (outlet[ir, ic] >= 0) | ~seen
    trail *= 0.86
    for i in np.flatnonzero(~dead & live):
        cv2.line(trail, (int(ua[i] * 8), int(va[i] * 8)), (int(ub[i] * 8), int(vb[i] * 8)), 1.0, 1, cv2.LINE_AA, 3)
    seed = np.flatnonzero(((gvis > 0.5) & (hv > 0.001) & (spd > 0.02) & (tg < 45)).ravel())
    nd = int(dead.sum())
    if nd and len(seed):
        pick = rng.choice(seed, nd)
        pv_, pu_ = np.divmod(pick, PW)
        pp[dead, 0] = GX.ravel()[pick] + (rng.random(nd) - .5) * fp.ravel()[pick]
        pp[dead, 1] = GZ.ravel()[pick] + (rng.random(nd) - .5) * fp.ravel()[pick]
        page[dead] = rng.integers(0, 40, nd)
    elif nd:
        page[dead] = 10 ** 6
    tr = np.clip(trail, 0, 1)
    img2 = img2 * (1 - 0.45 * cv2.GaussianBlur(tr, (0, 0), 1.2))[..., None]
    img2 = img2 * (1 - 0.92 * tr)[..., None] + 255 * (0.92 * tr)[..., None]
    right = np.clip(img2, 0, 255).astype(np.uint8)
    # drains with what goes in now
    j = len(hist) - 1
    while j > 0 and hist[-1][0] - hist[j - 1][0] < (2.0 if mode == "real" else 20.0):
        j -= 1
    rate = (hist[-1][1] - hist[j][1]) / max(hist[-1][0] - hist[j][0], 1e-6) * 60000
    labs = []
    for o, u_, v_, zc_ in sorted(in_view, key=lambda a: a[3]):
        r_px = max(4, int(foc * 0.35 / zc_))
        ell = (r_px, max(3, int(r_px * el[int(v_), int(u_)])))
        cv2.ellipse(right, (int(u_), int(v_)), ell, 0, 0, 360, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.ellipse(right, (int(u_), int(v_)), ell, 0, 0, 360, (0, 215, 255), 2, cv2.LINE_AA)
        lp = (int(u_) + r_px + 4, int(v_) - 4)
        if zc_ < 55 and all(abs(lp[0] - a) > 150 or abs(lp[1] - b) > 22 for a, b in labs):
            text(right, f"{o.get('name', '#' + str(o['id']))}: {rate[o['id']]:.0f} L/min", lp, 0.5, (150, 235, 255))
            labs.append(lp)
    vis_ = gvis > 0.5
    deep = float(hv[vis_].max()) * 1000 if vis_.any() else 0
    text(right, f"deepest water in view {deep:.0f} mm", (PW - 330, PH - 20), 0.62)
    text(left, "as it would look", (16, 34), 0.8)
    text(right, "water depth + flow", (16, 34), 0.8)
    head = np.full((bar, FW, 3), 30, np.uint8)
    text(head, heading, (20, 30), 0.6)
    state = {"intro": "dry road, before the rain",
             "lapse": f"time-lapse x{speedup:.0f}: {t_sim / 60:4.1f} min of rain",
             "real": f"REAL TIME at minute {t_sim / 60:4.1f}: the water moves as fast as the model says",
             "after": f"rain stopped {(t_sim - rain_end) / 60:3.1f} min ago (time-lapse): the water drains, puddles stay"}[mode]
    text(head, state, (20, bar - 14), 0.72, (180, 230, 255))
    mid = np.hstack([left, right])
    cv2.line(mid, (PW, 0), (PW, PH - 1), (30, 30, 30), 3)
    frame = np.vstack([head, mid, legend])
    for nm, at in stills.items():
        if fr == at:
            cv2.imwrite(str(args.rain / f"{args.name}_{nm}.png"), frame)
    proc.stdin.write(frame.tobytes())
    if fr % 60 == 0:
        print(f"frame {fr}/{len(sched)} sim {t_sim:6.1f} s, {steps} steps, {time.time() - t0:.0f} s", flush=True)
proc.stdin.close(); proc.wait()
print(f"-> {out_mp4} ({len(sched)} frames, {time.time() - t_start:.0f} s)")
