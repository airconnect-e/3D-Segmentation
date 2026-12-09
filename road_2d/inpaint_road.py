"""Fill the road where the top view has no picture (a car stood there, or no view reached), with LaMa.

    python -I inpaint_road.py --viewer viewer --pyramid ortho/viewer --model lama_fp32.onnx

- LaMa (big-lama, Suvorov et al. 2021) as ONNX, 512 x 512 in, on the CPU with onnxruntime: Carve/LaMa-ONNX on
  Hugging Face, lama_fp32.onnx.
- Where: inside road_viewer.py's road bands (from <viewer>/index.html), where the photo pyramid is empty, and no
  further than --reach metres from picture that was seen. Nothing outside the bands is changed.
- How: at --res metres a pixel (the pyramid level nearest; about 1.2 cm, so a car's gap and the road around it
  fit one 512 px window), windows every --stride pixels along each band, one after another: each window sees the
  filled pixels of the windows before it as picture, so they join up.
- The fill is its own layer, <viewer>/fill/<level>/<x>_<y>.webp, transparent where the photo was seen: finer
  levels are the fill enlarged (so it is soft at full zoom), coarser ones halved. The page draws it over the photo
  and under the cracks, and can turn it off.
- It is made up: LaMa continues the surface around it. Cracks under a parked car cannot be seen, and road_viewer.py
  counts cracks from the crack layer, which has none in the fill.
"""
import argparse, json, math, os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ap = argparse.ArgumentParser()
ap.add_argument("--viewer", type=Path, required=True, help="road_viewer.py's --out: its index.html is read and rewritten")
ap.add_argument("--pyramid", type=Path, required=True, help="ortho_pyramid.py's output: photo/")
ap.add_argument("--model", type=Path, required=True, help="lama_fp32.onnx")
ap.add_argument("--res", type=float, default=0.012, help="metres a pixel to fill at")
ap.add_argument("--reach", type=float, default=1.5, help="metres from seen picture that are filled")
ap.add_argument("--stride", type=int, default=256)
ap.add_argument("--trim", type=float, default=0.07, help="metres of the picture's edge not given to LaMa (dark from blending)")
args = ap.parse_args()

page = args.viewer / "index.html"
h = page.read_text(encoding="utf-8")
i0 = h.index("const C = ") + len("const C = ")
C = json.JSONDecoder().raw_decode(h[i0:])[0]
S, top, res0, W, H = C["tile"], C["levels"] - 1, C["res"], C["width"], C["height"]
x0, z0 = C["x0"], C["z0"]
drop = max(0, round(math.log2(args.res / res0)))
L, f = top - drop, 2 ** drop
px = res0 * f
lw, lh = math.ceil(W / f), math.ceil(H / f)
print(f"filling at level {L} ({px * 100:.1f} cm), {lw} x {lh} px", flush=True)

# ---- the road bands: nearest line point through a 5 cm grid of labels, as road_viewer.py does
lines = C["lines"]
P, T, owner, jidx = [], [], [], []
for i, l in enumerate(lines):
    xz = np.array(l["xz"]); t = np.gradient(xz, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
    P.append(xz); T.append(t); owner.append(np.full(len(xz), i)); jidx.append(np.arange(len(xz)))
P, T, owner, jidx = (np.concatenate(a) for a in (P, T, owner, jidx))
EL = np.array([l["edge"][0] for l in lines]); ER = np.array([l["edge"][1] for l in lines])
LEN = np.array([l["length_m"] for l in lines]); STEP = np.array([l["step"] for l in lines])
G = 0.05
gw, gh = int(math.ceil(W * res0 / G)) + 1, int(math.ceil(H * res0 / G)) + 1
gx = np.clip(((P[:, 0] - x0) / G).astype(int), 0, gw - 1); gz = np.clip(((P[:, 1] - z0) / G).astype(int), 0, gh - 1)
seed = np.ones((gh, gw), np.uint8); seed[gz, gx] = 0
gdist, glab = cv2.distanceTransformWithLabels(seed, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
to_pt = np.full(int(glab.max()) + 1, -1); to_pt[glab[gz, gx]] = np.arange(len(P))


def in_band(x, z):
    cx = np.clip(((x - x0) / G).astype(int), 0, gw - 1); cz = np.clip(((z - z0) / G).astype(int), 0, gh - 1)
    k = to_pt[glab[cz, cx]]; good = k >= 0; k = np.where(good, k, 0)
    dx, dz = x - P[k, 0], z - P[k, 1]; li = owner[k]
    s = jidx[k] * STEP[li] + dx * T[k, 0] + dz * T[k, 1]
    across = -T[k, 1] * dx + T[k, 0] * dz
    return good & (across >= EL[li]) & (across <= ER[li]) & (s >= 0.3) & (s <= LEN[li] - 0.3) & (gdist[cz, cx] * G < 8)


# ---- the working picture at level L, tile by tile; filled pixels go into it
pdir = args.pyramid / "photo"
work, filled = {}, {}


def tile(tx, ty):
    if (tx, ty) not in work:
        if tx < 0 or ty < 0 or tx * S >= lw or ty * S >= lh:
            return None
        p = pdir / str(L) / f"{tx}_{ty}.webp"
        a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED) if p.exists() else None
        if a is None:
            a = np.zeros((min(S, lh - ty * S), min(S, lw - tx * S), 4), np.uint8)
        work[(tx, ty)] = a
    return work[(tx, ty)]


def crop(x, y, n=512):
    out = np.zeros((n, n, 4), np.uint8)
    for ty in range(math.floor(y / S), math.floor((y + n - 1) / S) + 1):
        for tx in range(math.floor(x / S), math.floor((x + n - 1) / S) + 1):
            a = tile(tx, ty)
            if a is None:
                continue
            ax0, ay0 = max(x, tx * S), max(y, ty * S)
            ax1, ay1 = min(x + n, tx * S + a.shape[1]), min(y + n, ty * S + a.shape[0])
            if ax1 > ax0 and ay1 > ay0:
                out[ay0 - y:ay1 - y, ax0 - x:ax1 - x] = a[ay0 - ty * S:ay1 - ty * S, ax0 - tx * S:ax1 - tx * S]
    return out


def put(x, y, bgr, m):
    n = m.shape[0]
    for ty in range(math.floor(y / S), math.floor((y + n - 1) / S) + 1):
        for tx in range(math.floor(x / S), math.floor((x + n - 1) / S) + 1):
            a = tile(tx, ty)
            if a is None:
                continue
            ax0, ay0 = max(x, tx * S), max(y, ty * S)
            ax1, ay1 = min(x + n, tx * S + a.shape[1]), min(y + n, ty * S + a.shape[0])
            if ax1 <= ax0 or ay1 <= ay0:
                continue
            mm = m[ay0 - y:ay1 - y, ax0 - x:ax1 - x]
            if not mm.any():
                continue
            sub = a[ay0 - ty * S:ay1 - ty * S, ax0 - tx * S:ax1 - tx * S]
            sub[mm, :3] = bgr[ay0 - y:ay1 - y, ax0 - x:ax1 - x][mm]; sub[mm, 3] = 255
            fm = filled.setdefault((tx, ty), np.zeros(a.shape[:2], bool))
            fm[ay0 - ty * S:ay1 - ty * S, ax0 - tx * S:ax1 - tx * S] |= mm


# ---- windows along each band, in order along the line
N, half = 512, 256
wins = []
for i, l in enumerate(lines):
    xz = np.array(l["xz"])
    for j in range(0, len(xz), max(1, int(round(1.5 / l["step"])))):
        p, t = xz[j], T[np.flatnonzero((owner == i))[j]]
        nrm = np.array([-t[1], t[0]])
        for a in (EL[i] + 1.0, (EL[i] + ER[i]) / 2, ER[i] - 1.0):
            q = p + nrm * a
            u, v = (q[0] - x0) / px, (q[1] - z0) / px
            key = (int(round((u - half) / args.stride)) * args.stride, int(round((v - half) / args.stride)) * args.stride)
            if key not in wins:
                wins.append(key)
print(f"windows: {len(wins)}", flush=True)

trim = max(1, round(args.trim / px))
sess = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
uu, vv = np.meshgrid(np.arange(N), np.arange(N))
done = 0
for (wx, wy) in wins:
    rgba = crop(wx, wy)
    known = rgba[..., 3] > 127
    if known.mean() < 0.15:
        continue  # too little road seen around it to go on from
    band = in_band(x0 + (wx + uu + 0.5) * px, z0 + (wy + vv + 0.5) * px)
    hole = band & ~known
    if hole.sum() < 30:
        continue
    reach = cv2.distanceTransform((~known).astype(np.uint8), cv2.DIST_L2, 5) * px
    hole &= reach <= args.reach
    if hole.sum() < 30:
        continue
    # the picture's own edge is dark where the views were blended out; LaMa goes on from what it is given, so it
    # is given the picture less --trim at its edge, and fills that strip again too (only the gap is kept)
    given = cv2.erode(known.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * trim + 1, 2 * trim + 1))) > 0
    img = cv2.cvtColor(rgba[..., :3], cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    img[~given] = 0
    out = sess.run(None, {"image": img.transpose(2, 0, 1)[None], "mask": (~given).astype(np.float32)[None, None]})[0][0]
    out = out.transpose(1, 2, 0)
    if out.max() <= 1.5:
        out = out * 255
    bgr = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    put(wx, wy, bgr, hole)
    done += 1
    if done % 25 == 0:
        print(f"  {done} windows filled", flush=True)
area = sum(m.sum() for m in filled.values()) * px * px
print(f"filled: {done} windows, {area:.1f} m2 in {len(filled)} tiles", flush=True)

# ---- the fill layer: level L as filled; finer levels enlarged, kept off seen picture; coarser levels halved
out_dir = args.viewer / "fill"
for d in out_dir.glob("*/*.webp"):
    d.unlink()
WQ = [cv2.IMWRITE_WEBP_QUALITY, 90]


def save(level, x, y, a):
    d = out_dir / str(level); d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / f"{x}_{y}.webp"), a, WQ)


base = {}
for (tx, ty), m in filled.items():
    a = np.zeros(m.shape + (4,), np.uint8)
    a[m, :3] = work[(tx, ty)][m, :3]; a[m, 3] = 255
    base[(tx, ty)] = a
    save(L, tx, ty, a)
for lv in range(L + 1, top + 1):
    k = 2 ** (lv - L)
    vw, vh = math.ceil(W / 2 ** (top - lv)), math.ceil(H / 2 ** (top - lv))
    for (tx, ty), a in base.items():
        # enlarged with a little of the picture around it, so the edge does not pull in black
        big = cv2.resize(work[(tx, ty)][..., :3], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        m = cv2.resize(a[..., 3], None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR) > 127
        for j in range(k):
            for i in range(k):
                X, Y = tx * k + i, ty * k + j
                if X * S >= vw or Y * S >= vh:
                    continue
                mm = m[j * S:(j + 1) * S, i * S:(i + 1) * S]
                if not mm.any():
                    continue
                p = pdir / str(lv) / f"{X}_{Y}.webp"
                ph = cv2.imread(str(p), cv2.IMREAD_UNCHANGED) if p.exists() else None
                if ph is not None:
                    mm = mm[:ph.shape[0], :ph.shape[1]] & (ph[..., 3] < 128)
                if not mm.any():
                    continue
                t_ = np.zeros(mm.shape + (4,), np.uint8)
                t_[mm, :3] = big[j * S:(j + 1) * S, i * S:(i + 1) * S][:mm.shape[0], :mm.shape[1]][mm]; t_[mm, 3] = 255
                save(lv, X, Y, t_)
cur, cw, ch = base, lw, lh
for lv in range(L - 1, -1, -1):
    nw, nh = (cw + 1) // 2, (ch + 1) // 2
    nxt = {}
    for (x, y) in {(x // 2, y // 2) for (x, y) in cur}:
        tw, th = min(S, nw - x * S), min(S, nh - y * S)
        quad = np.zeros((th * 2, tw * 2, 4), np.float32)
        for dx in (0, 1):
            for dy in (0, 1):
                c = cur.get((2 * x + dx, 2 * y + dy))
                if c is not None:
                    hh, ww = min(c.shape[0], th * 2 - dy * S), min(c.shape[1], tw * 2 - dx * S)
                    quad[dy * S:dy * S + hh, dx * S:dx * S + ww] = c[:hh, :ww]
        al = quad[..., 3:] / 255
        pre = np.concatenate([quad[..., :3] * al, al], -1).reshape(th, 2, tw, 2, 4).mean(axis=(1, 3))
        a = np.zeros((th, tw, 4), np.uint8)
        ok = pre[..., 3] > 1e-3
        a[ok, :3] = np.clip(pre[ok, :3] / pre[ok, 3:], 0, 255); a[..., 3] = np.clip(pre[..., 3] * 255, 0, 255)
        if a[..., 3].any():
            nxt[(x, y)] = a; save(lv, x, y, a)
    cur, cw, ch = nxt, nw, nh

# ---- the page: the fill layer added
rel = Path(os.path.relpath(out_dir.resolve(), args.viewer.resolve())).as_posix() + "/"
C["roots"]["fill"] = rel
C["have"]["fill"] = {d.name: sorted(q.stem for q in d.glob("*.webp")) for d in out_dir.iterdir() if d.is_dir()}
C["fill_m2"] = round(float(area), 1)
tpl = Path(__file__).with_name("road_viewer.html").read_text(encoding="utf-8")
page.write_text(tpl.replace("__CONFIG__", json.dumps(C, ensure_ascii=False, separators=(",", ":"))), encoding="utf-8")
print("written:", page, flush=True)
