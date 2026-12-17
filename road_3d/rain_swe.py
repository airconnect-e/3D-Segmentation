"""Rain on the road as water: a 2D shallow-water model on the road surface from rain_sim.py, and a clip of a stretch of
road from above with the water drawn as water.

Model: the local inertial scheme (Bates et al. 2010, de Almeida et al. 2012; the one LISFLOOD-FP uses). Water depth h
per 10 cm cell, discharge per unit width q on the cell faces, rain added to h, Manning friction (concrete n 0.015).
The edge of the mapped road surface is a kerb (no flow across it); the inlets and street ends of rain_sim.py take all
the water that reaches them. Runs on the GPU (torch) when there is one. Gives depth and velocity everywhere over time,
and each inlet's inflow over time (compare with the rational method of rain_sim.py).

Clip: dry road -> rain as a time-lapse (the road darkens, a film forms, gutter streams and pools grow) -> the end of the
rain in real time (the water moves at the speed the model gives) -> the rain stops (time-lapse). Road texture from
road_surface_full.ply (~1 cm). Also writes swe_result.json and swe_max_depth.png (deepest water over the site).

usage: rain_swe.py <rain_sim output folder> <road_surface_full.ply> --spot x,z [--minutes 10] [--size 20x8.5]
       rain_swe.py <rain_sim output folder> <road_surface_full.ply> --whole-road   (all of the mapped road in one picture)
"""
import argparse, json, math, shutil, subprocess, time
from pathlib import Path
import numpy as np, cv2, torch

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("rain", type=Path, help="rain_sim.py output folder (rain_grid.npz with outlet, rain_result.json)")
ap.add_argument("ply", type=Path, help="road_surface_full.ply, for the road texture")
ap.add_argument("--spot", help="x,z (map frame, metres; moved to the middle of the street)")
ap.add_argument("--angle", default="street", help="street (along the street) or degrees from east toward south")
ap.add_argument("--size", default="20x8.5", help="window, metres (along x across)")
ap.add_argument("--px", type=float, help="metres per pixel (default 0.01, 0.08 with --whole-road)")
ap.add_argument("--whole-road", action="store_true", help="all of the mapped road (the 5 walk clips) from above, in one picture; "
                "white dots drift with the water at the clip's time scale")
ap.add_argument("--minutes", type=float, default=10.0, help="rain duration")
ap.add_argument("--after", type=float, default=5.0, help="minutes simulated after the rain")
ap.add_argument("--manning", type=float, default=0.015)
ap.add_argument("--cfl", type=float, default=0.5)
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--intro-seconds", type=float, default=1.5)
ap.add_argument("--lapse-seconds", type=float, default=12.0)
ap.add_argument("--real-seconds", type=float, default=8.0)
ap.add_argument("--after-seconds", type=float, default=5.0)
ap.add_argument("--name", default="swe_street")
ap.add_argument("--depth-colors", action="store_true", help="colour the water by depth (classes, legend under the picture)")
ap.add_argument("--sim-only", action="store_true", help="run the model on the clip's time line, no pictures")
args = ap.parse_args()
rng = np.random.default_rng(11)

g_ = np.load(args.rain / "rain_grid.npz")
res, x0, z0 = float(g_["res"]), float(g_["x0"]), float(g_["z0"])
mask, dem, outlet = g_["mask"], g_["dem"], g_["outlet"]
H, W = mask.shape
result = json.loads((args.rain / "rain_result.json").read_text(encoding="utf-8"))
outlets = result["outlets"]
ASSUMED = any(o["kind"] == "assumed inlet" for o in outlets)  # demo inlets, or drains found in the video (--outlets)
INLETS = "ASSUMED inlets" if ASSUMED else "drains found in the video"
rain_ms = result["rain_mm_h"] / 1000 / 3600 * result["runoff_coefficient"]  # effective rain, m/s
rgb_note = f"rain {result['rain_mm_h']:g} mm/h"

# the window: centre on the street, turned along it ----------------------------------------------------------------
rr_, cc_ = np.nonzero(mask)
mx, mz = x0 + (cc_ + .5) * res, z0 + (rr_ + .5) * res
if args.whole_road:
    # turned so the box around all of the road is smallest (north stays roughly up)
    best = None
    for a_ in np.radians(np.arange(-45, 45.01, 0.5)):
        uu = mx * math.cos(a_) + mz * math.sin(a_); ww = -mx * math.sin(a_) + mz * math.cos(a_)
        if best is None or np.ptp(uu) * np.ptp(ww) < best[0]:
            best = (np.ptp(uu) * np.ptp(ww), a_, uu.min(), uu.max(), ww.min(), ww.max())
    _, ang, u_lo, u_hi, w_lo, w_hi = best
    ca, sa = math.cos(ang), math.sin(ang)
    um, wm_ = (u_lo + u_hi) / 2, (w_lo + w_hi) / 2
    cx, cz = um * ca - wm_ * sa, um * sa + wm_ * ca
    args.size = f"{u_hi - u_lo + 4:.1f}x{w_hi - w_lo + 4:.1f}"
elif args.spot is None:
    ap.error("give --spot x,z or --whole-road")
else:
    cx, cz = map(float, args.spot.split(","))
    n5 = (mx - cx) ** 2 + (mz - cz) ** 2 < 5.0 ** 2
    cx, cz = float(mx[n5].mean()), float(mz[n5].mean())
if args.whole_road:
    pass
elif args.angle == "street":
    near = (mx - cx) ** 2 + (mz - cz) ** 2 < 10.0 ** 2
    q = np.c_[mx[near] - mx[near].mean(), mz[near] - mz[near].mean()]
    e = np.linalg.eigh(q.T @ q)[1][:, 1]
    ang = math.atan2(e[1], e[0]) if e[0] >= 0 else math.atan2(-e[1], -e[0])
else:
    ang = math.radians(float(args.angle))
ca, sa = math.cos(ang), math.sin(ang)
wm, hm = map(float, args.size.lower().split("x"))
px = args.px or (0.08 if args.whole_road else 0.01)
VW, VH = int(wm / px) // 2 * 2, int(hm / px) // 2 * 2
sf = 0.01 / px                      # drawn sizes were tuned at 1 cm per pixel
area_f = wm * hm / (20 * 8.5)       # counts of drops and flecks were tuned on a 20 x 8.5 m window
print(f"window {wm:g} x {hm:g} m ({VW} x {VH} px), centre x {cx:.2f} z {cz:.2f}, turned {math.degrees(ang):.1f} deg")


def to_view(x, z):
    du, dw = x - cx, z - cz
    return (du * ca + dw * sa) / px + VW / 2, (-du * sa + dw * ca) / px + VH / 2


XX, YY = np.meshgrid(np.arange(VW, dtype=np.float32), np.arange(VH, dtype=np.float32))
U, Wv = (XX + .5 - VW / 2) * px, (YY + .5 - VH / 2) * px
mapx = ((cx + U * ca - Wv * sa - x0) / res - .5).astype(np.float32)
mapy = ((cz + U * sa + Wv * ca - z0) / res - .5).astype(np.float32)
del U, Wv
br0, br1 = max(int(mapy.min()) - 2, 0), min(int(mapy.max()) + 3, H)
bc0, bc1 = max(int(mapx.min()) - 2, 0), min(int(mapx.max()) + 3, W)
mapx_b, mapy_b = mapx - bc0, mapy - br0


def view(a):
    """a crop [br0:br1, bc0:bc1] of a grid layer, resampled into the picture"""
    return cv2.remap(a.astype(np.float32), mapx_b, mapy_b, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# road texture at 2 cm from the full surface cloud ----------------------------------------------------------------
with open(args.ply, "rb") as fh:
    n = offset = 0
    while True:
        line = fh.readline(); offset += len(line)
        if line.startswith(b"element vertex"): n = int(line.split()[-1])
        if line.strip() == b"end_header": break
vtx = np.memmap(args.ply, np.dtype([("p", "<f4", 3), ("c", "u1", 3)]), "r", offset, (n,))
tp = max(0.02, px / 2)
TW, TH = int(wm / tp), int(hm / tp)
tilt = result["tilt_correction_percent"]
upv = np.array([tilt["east"] / 100, 1.0, tilt["south"] / 100]); upv /= np.linalg.norm(upv)
csum = np.zeros((TH * TW, 3)); ccnt = np.zeros(TH * TW); zsum = np.zeros(TH * TW)
for s in range(0, n, 4_000_000):
    blk = np.array(vtx[s:s + 4_000_000])
    du, dw = blk["p"][:, 0] - cx, blk["p"][:, 2] - cz
    tx = np.floor((du * ca + dw * sa + wm / 2) / tp).astype(np.int64); tz = np.floor((-du * sa + dw * ca + hm / 2) / tp).astype(np.int64)
    ok = (tx >= 0) & (tx < TW) & (tz >= 0) & (tz < TH)
    k = tz[ok] * TW + tx[ok]; c = blk["c"][ok]
    ccnt += np.bincount(k, minlength=TH * TW)
    zsum += np.bincount(k, blk["p"][ok].astype(np.float64) @ upv, minlength=TH * TW)
    for a in range(3):
        csum[:, a] += np.bincount(k, c[:, a], minlength=TH * TW)
have = (ccnt > 0).reshape(TH, TW).astype(np.float32)
col = (csum / np.maximum(ccnt, 1)[:, None]).reshape(TH, TW, 3).astype(np.float32)[..., ::-1]  # BGR
num = cv2.GaussianBlur(col * have[..., None], (0, 0), 1.5); den = cv2.GaussianBlur(have, (0, 0), 1.5)
col = np.where(have[..., None] > 0, col, num / np.maximum(den, 1e-6)[..., None])
tex = cv2.resize(col, (VW, VH), interpolation=cv2.INTER_CUBIC)
cov = cv2.GaussianBlur(cv2.resize((den > 0.15).astype(np.float32), (VW, VH)), (0, 0), 2)
bg = tex * cov[..., None] + np.float32(34) * (1 - cov[..., None])
# fine bumps of the surface (2 cm), so shorelines follow the real road instead of the 10 cm cells
zf = (zsum / np.maximum(ccnt, 1)).reshape(TH, TW).astype(np.float32)
znum = cv2.GaussianBlur(zf * have, (0, 0), 1.0); zden = cv2.GaussianBlur(have, (0, 0), 1.0)
zf = znum / np.maximum(zden, 1e-6)
rough = zf - cv2.GaussianBlur(zf, (0, 0), 4.0)  # what the 10 cm grid does not see
rough = np.clip(cv2.resize(rough, (VW, VH), interpolation=cv2.INTER_CUBIC), -0.0025, 0.0025) * (cov > 0.5)

# the shallow-water model -------------------------------------------------------------------------------------------
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
f32 = torch.float32
Mk = torch.as_tensor(mask, device=dev)
Mf = Mk.to(f32)
zt = torch.as_tensor(np.nan_to_num(dem, nan=0.0).astype(np.float32), device=dev)
ot = torch.as_tensor(outlet.astype(np.int64), device=dev)
sink = (ot >= 0) & Mk
sink_idx = torch.nonzero(sink.ravel()).squeeze(1)
sink_out = ot.ravel()[sink_idx]
fx = Mk[:, :-1] & Mk[:, 1:]; fy = Mk[:-1, :] & Mk[1:, :]
h = torch.zeros((H, W), device=dev, dtype=f32)
qx = torch.zeros((H, W - 1), device=dev, dtype=f32); qy = torch.zeros((H - 1, W), device=dev, dtype=f32)
taken = torch.zeros(len(outlets), device=dev, dtype=torch.float64)  # m3 into each outlet so far
hmax = torch.zeros_like(h)
G, N2, DX = 9.81, args.manning ** 2, res
t_sim, steps, rain_end = 0.0, 0, args.minutes * 60


THETA = 0.7  # de Almeida et al. 2012: a little of the neighbouring faces' discharge damps checkerboard oscillation


def face(q, eL, eR, zL, zR, act, dt, axis):
    hf = (torch.maximum(eL, eR) - torch.maximum(zL, zR)).clamp(min=0)
    hs = hf.clamp(min=1e-5)
    if axis == 1:  # neighbours along the flow direction; a missing or inactive neighbour counts as this face
        qm, qp = torch.cat([q[:, :1], q[:, :-1]], 1), torch.cat([q[:, 1:], q[:, -1:]], 1)
        am, ap_ = torch.cat([act[:, :1], act[:, :-1]], 1), torch.cat([act[:, 1:], act[:, -1:]], 1)
    else:
        qm, qp = torch.cat([q[:1], q[:-1]], 0), torch.cat([q[1:], q[-1:]], 0)
        am, ap_ = torch.cat([act[:1], act[:-1]], 0), torch.cat([act[1:], act[-1:]], 0)
    qbar = THETA * q + (1 - THETA) / 2 * (torch.where(am, qm, q) + torch.where(ap_, qp, q))
    qn = (qbar - G * hs * dt * (eR - eL) / DX) / (1 + G * dt * N2 * q.abs() / hs ** (7 / 3))
    return torch.where(act & (hf > 1e-5), qn, torch.zeros_like(qn))


def step(dt):
    global h, qx, qy, t_sim, steps, hmax
    eta = zt + h
    qx = face(qx, eta[:, :-1], eta[:, 1:], zt[:, :-1], zt[:, 1:], fx, dt, 1)
    qy = face(qy, eta[:-1, :], eta[1:, :], zt[:-1, :], zt[1:, :], fy, dt, 0)
    out = torch.zeros_like(h)  # what each cell would give away this step: never more than it holds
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
    if t_sim < rain_end:  # the part of this step that is still raining
        h = h + Mf * (rain_ms * min(dt, rain_end - t_sim))
    hv = h.ravel()[sink_idx]
    taken.index_add_(0, sink_out, hv.double() * DX * DX)
    h.view(-1)[sink_idx] = 0
    hmax = torch.maximum(hmax, h)
    t_sim += dt; steps += 1


def run_to(t_target, cap=0.25):
    """steps of even length (the CFL limit, at most cap) until t_target is reached or just passed: steps cut short to
    land on a frame time made the scheme ring"""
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


# frames: when (sim time) each is shown ----------------------------------------------------------------------------
fps = args.fps
ni, nl, nr, na = (int(s * fps) for s in (args.intro_seconds, args.lapse_seconds, args.real_seconds, args.after_seconds))
lapse_end = rain_end - args.real_seconds
sched = ([("intro", 0.0)] * ni + [("lapse", lapse_end * (k + 1) / nl) for k in range(nl)]
         + [("real", lapse_end + (k + 1) / fps) for k in range(nr)]
         + [("after", rain_end + args.after * 60 * (k + 1) / na) for k in range(na)])
speedup = lapse_end / args.lapse_seconds

in_view = []
for o in outlets:
    if o["kind"] in ("edge", "street end"):
        continue
    vx_, vz_ = to_view(o["x"], o["z"])
    if 0 <= vx_ < VW and 0 <= vz_ < VH:
        in_view.append((o, int(vx_), int(vz_)))


def noise(scales):
    acc_ = np.zeros((VH, VW), np.float32)
    for s_, w_ in scales:
        acc_ += w_ * cv2.GaussianBlur(rng.standard_normal((VH, VW)).astype(np.float32), (0, 0), s_)
    acc_ -= acc_.min(); return acc_ / acc_.max()


NZ = noise(((2, 1.0), (6, 2.5), (16, 3.0)))


def smooth(x, a, b):
    t_ = np.clip((x - a) / (b - a), 0, 1); return t_ * t_ * (3 - 2 * t_)


def text(im, s, p, size=0.75, colr=(255, 255, 255)):
    for th, cl in ((5, (0, 0, 0)), (2, colr)):
        cv2.putText(im, s, p, cv2.FONT_HERSHEY_SIMPLEX, size, cl, th, cv2.LINE_AA)


bar = 100 if args.whole_road else 70
LEG = 52 if args.depth_colors else 0
FH = bar + VH + LEG
out_mp4 = args.rain / f"{args.name}.mp4"
ff = None if args.sim_only else shutil.which("ffmpeg")
if args.sim_only:
    write = lambda fr_: None
elif ff:
    proc = subprocess.Popen([ff, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{VW}x{FH}", "-r", str(fps), "-i", "-",
                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart", str(out_mp4)], stdin=subprocess.PIPE)
    write = lambda fr_: proc.stdin.write(fr_.tobytes())
else:
    vw_ = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (VW, FH)); write = vw_.write

SKY = np.array([196, 192, 186], np.float32)     # overcast sky seen in the water (BGR)
TINT = np.array([140, 122, 100], np.float32)    # murky runoff
# water depth classes: clear colours, same in the clip and in swe_max_depth.png
DEPTH_EDGES = np.array([0.0005, 0.002, 0.005, 0.01, 0.02, 0.03])  # m
DEPTH_RGB = ["#cfefff", "#7cc8ff", "#2e86ff", "#1d3fcf", "#8a2be2", "#ff2d95"]
DEPTH_BGR = np.array([[int(c[5:7], 16), int(c[3:5], 16), int(c[1:3], 16)] for c in DEPTH_RGB], np.float32)
DEPTH_LABELS = ["0.5-2 mm", "2-5 mm", "5-10 mm", "1-2 cm", "2-3 cm", "3 cm +"]


def depth_classes(d):
    """class of each depth (-1 = under 0.5 mm, no colour)"""
    return np.digitize(d, DEPTH_EDGES) - 1


def legend(width, title="water depth:", note="no colour: under 0.5 mm"):
    pan = np.full((52, width, 3), 30, np.uint8)
    text(pan, title, (20, 34), 0.7)
    x = 30 + cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0] + 20
    for c, lab in zip(DEPTH_BGR, DEPTH_LABELS):
        cv2.rectangle(pan, (x, 12), (x + 40, 40), tuple(int(v) for v in c), -1)
        cv2.rectangle(pan, (x, 12), (x + 40, 40), (200, 200, 200), 1)
        text(pan, lab, (x + 48, 34), 0.65)
        x += 48 + cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0][0] + 34
    text(pan, note, (x, 34), 0.6, (190, 190, 190))
    return pan


LEGEND = legend(VW) if args.depth_colors else None
road_px = np.argwhere(cov > 0.6)
NF = int(min(2500 * area_f, 9000))
foam_xy = np.full((NF, 2), -1.0); foam_age = np.full(NF, 999)
imp_xy = np.zeros((0, 2), np.int32); imp_age = np.zeros(0, np.int32)
wet = np.zeros((VH, VW), np.float32)
hist = []  # (t_sim, taken) for inflow rates
stills = {"lapse": int(ni + nl * 0.5), "real": ni + nl + nr // 2, "after": ni + nl + nr + na - 1}
t0 = time.time()
for fr, (mode, ts) in enumerate(sched):
    t_prev = t_sim
    run_to(ts, 1.0 / fps if mode == "real" else 0.25)
    hist.append((t_sim, taken.cpu().numpy().copy()))
    if args.sim_only:
        continue
    hc, uc, vc = state_crop()
    hv = view(hc); uv = view(uc); vv = view(vc)
    tv = fr / fps
    raining = mode in ("lapse", "real")
    # velocity in the picture, px per second
    dux = (uv * ca + vv * sa) / px; dwx = (-uv * sa + vv * ca) / px
    spd = np.hypot(uv, vv)
    he = np.where(hv > 2e-4, hv - 0.6 * rough, 0)   # depth over the fine bumps
    aw = smooth(he, 0.0018, 0.0028)                 # water you can see, with a crisp shoreline
    # raindrops wet every bit of the road within a minute, film or not; it stays wet long after
    wet = np.maximum(wet, np.maximum(smooth(hv, 0.0001, 0.0006), min(t_sim / 40.0, 1.0) if t_sim > 0 else 0.0))
    if mode == "real" and fr == ni + nl:
        sel_ = aw > 0.6
        print(f"real time starts: visible water {sel_.mean() * 100:.0f} % of the picture, speed there median "
              f"{np.median(spd[sel_]) if sel_.any() else 0:.3f} m/s, 90 % {np.percentile(spd[sel_], 90) if sel_.any() else 0:.3f} m/s", flush=True)
    # moving surface texture: two phases of the noise carried along the flow, crossfaded
    Tp = 1.2
    p1 = (tv / Tp) % 1.0; p2 = (p1 + 0.5) % 1.0
    w1 = 1 - abs(2 * p1 - 1)
    n1 = cv2.remap(NZ, XX - dux * p1 * Tp, YY - dwx * p1 * Tp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    n2 = cv2.remap(NZ, XX - dux * p2 * Tp, YY - dwx * p2 * Tp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    ft = w1 * n1 + (1 - w1) * n2
    glint = smooth(ft, 0.55, 0.8) * smooth(spd, 0.008, 0.06) * aw
    # rain rings on water, splashes elsewhere
    rip = np.zeros((VH, VW), np.float32)
    if raining and len(road_px):
        k = int(min((320 if mode == "real" else 240) * area_f, 1200))
        pick = road_px[rng.integers(0, len(road_px), k)]
        imp_xy = np.r_[imp_xy, pick[:, ::-1].astype(np.int32)]; imp_age = np.r_[imp_age, np.zeros(k, np.int32)]
    spl = np.zeros((VH, VW), np.float32)
    for (x_, y_), ag in zip(imp_xy, imp_age):
        if aw[y_, x_] > 0.5:
            cv2.circle(rip, (int(x_), int(y_)), max(1, int((2 + 3 * int(ag)) * sf)), float(1.0 - ag / 7), 1, cv2.LINE_AA)
        elif ag == 0:
            cv2.circle(spl, (int(x_), int(y_)), 1, 1.0, -1, cv2.LINE_AA)
    imp_age += 1
    keep = imp_age < 7
    imp_xy, imp_age = imp_xy[keep], imp_age[keep]
    rip = cv2.GaussianBlur(rip, (0, 0), 0.6); spl = cv2.GaussianBlur(spl, (0, 0), 0.6)
    # foam flecks carried by the flow: real speed per second of clip; with --whole-road at the clip's time scale
    # (time-lapse: as far as the water goes in that time), drawn as white streaks so the flow shows at this scale
    fdt = (t_sim - t_prev) if args.whole_road else 1.0 / fps
    fm = (aw > 0.6) & (spd > 0.012)
    if fm.any():
        dead = (foam_age > 150) | (foam_xy[:, 0] < 0) | (foam_xy[:, 0] >= VW - 1) | (foam_xy[:, 1] < 0) | (foam_xy[:, 1] >= VH - 1)
        ix, iy = np.clip(foam_xy[:, 0].astype(int), 0, VW - 1), np.clip(foam_xy[:, 1].astype(int), 0, VH - 1)
        dead |= ~fm[iy, ix]
        cand = np.argwhere(fm)
        if dead.any():
            pick = cand[rng.integers(0, len(cand), int(dead.sum()))]
            foam_xy[dead] = pick[:, ::-1] + rng.random((int(dead.sum()), 2)); foam_age[dead] = rng.integers(0, 60, int(dead.sum()))
        ix, iy = np.clip(foam_xy[:, 0].astype(int), 0, VW - 1), np.clip(foam_xy[:, 1].astype(int), 0, VH - 1)
        old = foam_xy.copy()
        foam_xy[:, 0] += dux[iy, ix] * fdt; foam_xy[:, 1] += dwx[iy, ix] * fdt; foam_age += 1
        live = fm[iy, ix]
        fl = np.zeros((VH, VW), np.float32)
        if args.whole_road:
            for (xa, ya), (xb, yb) in zip(old[live].astype(int), foam_xy[live].astype(int)):
                cv2.line(fl, (int(xa), int(ya)), (int(xb), int(yb)), 1.0, 1, cv2.LINE_AA)
            fl = cv2.GaussianBlur(fl, (0, 0), 0.5)
        else:
            np.add.at(fl, (iy[live], ix[live]), 1.0)
            fl = cv2.GaussianBlur(fl, (0, 0), 0.8)
    else:
        fl = 0
    # compose: wet road darker, water absorbs and tints, reflects the sky, rings and glints catch light
    img = bg * (1 - 0.32 * wet * cov)[..., None]
    img = img * (1 - 0.3 * aw)[..., None]
    img = img * (1 - 0.18 * aw)[..., None] + TINT * (0.18 * aw)[..., None]
    R = np.clip(aw * (0.12 + 0.12 * smooth(he, 0.003, 0.015)) + 0.35 * glint + 0.5 * rip * aw + 0.4 * spl * wet
                + (0 if args.whole_road else 0.5) * np.clip(fl, 0, 1), 0, 0.8)
    if args.depth_colors:  # clear classes over the road; reflections, rings and foam stay on top, softer
        kc = depth_classes(hv)
        ac = np.where(kc < 0, 0.0, np.where(kc == 0, 0.45, 0.7)).astype(np.float32) * (cov > 0.3)
        img = img * (1 - ac)[..., None] + DEPTH_BGR[np.clip(kc, 0, len(DEPTH_BGR) - 1)] * ac[..., None]
        R = R * 0.45
    img = img * (1 - R)[..., None] + SKY * R[..., None]
    if args.whole_road:
        a_ = 0.85 * np.clip(fl, 0, 1)
        img = img * (1 - a_)[..., None] + 255 * a_[..., None]
    if raining and sf > 0.5:  # a few faint falling streaks
        lay = np.zeros((VH, VW), np.float32)
        for _ in range(70):
            x_, y_ = int(rng.integers(0, VW)), int(rng.integers(0, VH))
            cv2.line(lay, (x_, y_), (x_ + int(4 * sf), y_ + int(26 * sf)), 1.0, 1, cv2.LINE_AA)
        img = img * (1 - 0.18 * lay)[..., None] + 235 * (0.18 * lay)[..., None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    # inlets with what the model says goes in now
    j = len(hist) - 1
    while j > 0 and hist[-1][0] - hist[j - 1][0] < (2.0 if mode == "real" else 20.0):
        j -= 1
    dtw = max(hist[-1][0] - hist[j][0], 1e-6)
    rate = (hist[-1][1] - hist[j][1]) / dtw * 60000  # L/min into each outlet now
    if args.whole_road:  # small grates, no labels; the totals go in the heading
        for o, vx_, vz_ in in_view:
            cv2.rectangle(img, (vx_ - 5, vz_ - 4), (vx_ + 5, vz_ + 4), (30, 30, 30), -1)
            cv2.rectangle(img, (vx_ - 6, vz_ - 5), (vx_ + 6, vz_ + 5), (0, 215, 255), 1)
    for o, vx_, vz_ in ([] if args.whole_road else in_view):
        cv2.rectangle(img, (vx_ - 28, vz_ - 16), (vx_ + 28, vz_ + 16), (40, 40, 40), -1)
        for k_ in range(-22, 23, 7):
            cv2.line(img, (vx_ + k_, vz_ - 13), (vx_ + k_, vz_ + 13), (95, 95, 95), 2)
        tx_ = vx_ + 40 if vx_ < VW - 430 else vx_ - 430
        ty_ = vz_ - 24 if vz_ > 80 else vz_ + 50
        text(img, f"inlet #{o['id']}{' (assumed)' if o['kind'] == 'assumed inlet' else ''}: {rate[o['id']]:.0f} L/min", (tx_, ty_), 0.65)
    sb = 10 if args.whole_road else 1
    sx, sy = (VW - 360, VH - 85) if args.whole_road else (30, VH - 30)  # the whole road reaches the bottom left corner
    cv2.line(img, (sx, sy), (sx + int(sb / px), sy), (255, 255, 255), 4)
    text(img, f"{sb} m", (sx, sy - 15), 0.8)
    nvec = np.array([-sa, -ca])
    a0 = np.array([VW - 80.0, VH - 200.0] if args.whole_road else [VW - 60.0, 95.0]); a1 = a0 + nvec * 60
    cv2.arrowedLine(img, tuple((a0 - nvec * 10).astype(int)), tuple(a1.astype(int)), (255, 255, 255), 3, cv2.LINE_AA, tipLength=0.3)
    text(img, "N", tuple((a1 + nvec * 25 - np.array([10, -10])).astype(int)), 0.9)
    deep = float(hv[cov > 0.5].max()) * 1000 if (cov > 0.5).any() else 0
    text(img, f"deepest water here {deep:.0f} mm", (VW - 360, VH - 30), 0.7)
    head = np.full((bar, VW, 3), 30, np.uint8)
    if args.whole_road:
        n_in = sum(o["kind"] not in ("edge", "street end") for o in outlets)
        r_in = sum(rate[o["id"]] for o in outlets if o["kind"] not in ("edge", "street end"))
        text(head, f"shallow-water simulation on all of the road from the 5 walk clips, {wm:.0f} x {hm:.0f} m from above - {rgb_note} - demo", (20, 30), 0.68)
        text(head, f"yellow boxes: {n_in} {INLETS}, taking {r_in:,.0f} L/min now; white streaks: the water moving "
                   f"(as far as it goes between two frames)", (20, 60), 0.62)
    else:
        text(head, f"shallow-water simulation on the road surface from the walk video, {wm:g} x {hm:g} m from above - {rgb_note} - demo, {'inlets ASSUMED' if ASSUMED else INLETS}", (20, 30), 0.68)
    state = {"intro": "dry road, before the rain",
             "lapse": f"time-lapse x{speedup:.0f}: {t_sim / 60:4.1f} min of rain",
             "real": f"REAL TIME at minute {t_sim / 60:4.1f}: the water moves as fast as the model says",
             "after": f"rain stopped {(t_sim - rain_end) / 60:3.1f} min ago (time-lapse): the water drains, puddles stay"}[mode]
    text(head, state, (20, bar - 10), 0.72, (180, 230, 255))
    frame = np.vstack([head, img, LEGEND]) if args.depth_colors else np.vstack([head, img])
    for nm, at in stills.items():
        if fr == at:
            cv2.imwrite(str(args.rain / f"{args.name}_{nm}.png"), frame)
    write(frame)
    if fr % 150 == 0:
        print(f"frame {fr}/{len(sched)} sim {t_sim:6.1f} s, {steps} steps, {time.time() - t0:.0f} s", flush=True)
if ff:
    proc.stdin.close(); proc.wait()
elif not args.sim_only:
    vw_.release()

# summary ----------------------------------------------------------------------------------------------------------
run_to(rain_end + args.after * 60)
area = float(Mf.sum()) * DX * DX
rain_m3 = rain_ms * rain_end * area
stored = float(h.sum()) * DX * DX
took = taken.cpu().numpy()
# inflow at the end of the rain, from the history (last 30 s of rain)
th = np.array([t for t, _ in hist]); tk = np.array([v_ for _, v_ in hist])
ia = np.searchsorted(th, rain_end - 30); ib = np.searchsorted(th, rain_end)
ib = min(ib, len(th) - 1)
rate_end = (tk[ib] - tk[ia]) / max(th[ib] - th[ia], 1e-6) * 60000
summary = {
    "note": "2D shallow-water (local inertial) model on the 10 cm road grid of rain_sim.py; kerbs = edge of the mapped surface; "
            + ("inlets ASSUMED (see rain_result.json). Demo." if ASSUMED else "inlets = drains found in the video (drain model + check by eye). Demo."),
    "rain_mm_h": result["rain_mm_h"], "runoff_coefficient": result["runoff_coefficient"], "rain_minutes": args.minutes,
    "after_minutes": args.after, "manning_n": args.manning, "steps": steps,
    "mass_m3": {"rain": round(rain_m3, 3), "into_outlets": round(float(took.sum()), 3), "still_on_road": round(stored, 3),
                "error_percent": round((rain_m3 - took.sum() - stored) / rain_m3 * 100, 3)},
    "total_inflow_end_of_rain_l_min": round(float(rate_end.sum()), 1),
    "rational_total_l_min": result["total_inflow_l_min"],
    "max_depth_mm": round(float(hmax.max()) * 1000, 1),
    "outlets": [{"id": o["id"], "kind": o["kind"], "x": o["x"], "z": o["z"], "rational_l_min": o["inflow_l_min"],
                 "swe_l_min_end_of_rain": round(float(rate_end[o["id"]]), 1), "swe_total_l": round(float(took[o["id"]]) * 1000, 1)}
                for o in outlets],
}
(args.rain / "swe_result.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
print(f"{steps} steps; rain {rain_m3:.2f} m3 = outlets {took.sum():.2f} + on the road {stored:.2f} "
      f"(error {summary['mass_m3']['error_percent']} %); inflow at the end of the rain {rate_end.sum():.0f} L/min "
      f"(rational {result['total_inflow_l_min']:.0f}); deepest {summary['max_depth_mm']} mm")

# deepest water over the whole site
hm_np = hmax.cpu().numpy()
base = np.where(mask, 85, 30).astype(np.uint8)
img = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR).astype(np.float32)
kc = depth_classes(hm_np)
show = mask & (kc >= 1)  # 2 mm and more: the thin film everywhere would hide the rest
img[show] = DEPTH_BGR[kc[show]]
img = img.astype(np.uint8)
pts = [(int(mapx[w_, u_]), int(mapy[w_, u_])) for u_, w_ in ((0, 0), (VW - 1, 0), (VW - 1, VH - 1), (0, VH - 1))]
if not args.whole_road:
    cv2.polylines(img, [np.array(pts, np.int32)], True, (0, 255, 255), 2)
img = np.vstack([np.full((60, W, 3), 30, np.uint8), legend(W, "deepest water:", "grey: under 2 mm"), img])
text(img, f"deepest water during {args.minutes:g} min of {rgb_note} and after (grey: under 2 mm)"
          + ("" if args.whole_road else "; yellow box: the clip"), (30, 42), 0.9)
cv2.imwrite(str(args.rain / "swe_max_depth.png"), img)
print("wrote", "(model only)" if args.sim_only else out_mp4)
