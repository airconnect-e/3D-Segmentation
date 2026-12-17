"""Rain-water layers for the road viewer: rain_swe.py's shallow-water model run for a few rain rates, the same length of
rain each, and kept per rate as
  - hmax:  the deepest water each 10 cm cell sees over the whole event (it peaks as the rain ends);
  - after: the water still there --after minutes after the rain stops (puddles with no way out, slow films);
  - each outlet's peak inflow (L/min, over --sample seconds) and when it came;
  - the water budget: rain in, taken by the outlets, still on the road.

Same model as rain_swe.py: local inertial scheme (Bates et al. 2010, de Almeida et al. 2012), theta 0.7, Manning n,
kerbs at the edge of the mapped road, the outlets of rain_sim.py (drains found in the video, street ends) take all the
water that reaches them (no capacity limit), effective rain = rate x runoff coefficient.

usage: rain_layers.py <rain_sim output folder> [--rates 5,30,60] [--minutes 30] [--after 30]
       -> <folder>/layers/rain_layers.npz (float16 depths, metres) + rain_layers.json
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np, torch

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("rain", type=Path, help="rain_sim.py output folder (rain_grid.npz with outlet, rain_result.json)")
ap.add_argument("--rates", default="5,30,60", help="rain rates, mm/h")
ap.add_argument("--minutes", type=float, default=30.0, help="rain duration, the same for every rate")
ap.add_argument("--after", type=float, default=30.0, help="minutes simulated after the rain")
ap.add_argument("--manning", type=float, default=0.015)
ap.add_argument("--cfl", type=float, default=0.5)
ap.add_argument("--cap", type=float, default=0.5, help="longest time step, s")
ap.add_argument("--sample", type=float, default=30.0, help="seconds over which an outlet's inflow is averaged")
args = ap.parse_args()
rates = [float(r) for r in args.rates.split(",")]
out_dir = args.rain / "layers"
out_dir.mkdir(exist_ok=True)

g_ = np.load(args.rain / "rain_grid.npz")
res, x0, z0 = float(g_["res"]), float(g_["x0"]), float(g_["z0"])
mask, dem, outlet = g_["mask"], g_["dem"], g_["outlet"]
H, W = mask.shape
result = json.loads((args.rain / "rain_result.json").read_text(encoding="utf-8"))
outlets = result["outlets"]
cr = result["runoff_coefficient"]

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
G, N2, DX, THETA = 9.81, args.manning ** 2, res, 0.7
area = float(mask.sum()) * DX * DX
print(f"grid {W}x{H} at {res} m, road {area:.0f} m2, {len(outlets)} outlets, on {dev}", flush=True)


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


def run(rate_mm_h):
    rain_ms = rate_mm_h / 1000 / 3600 * cr
    rain_end, t_end = args.minutes * 60, (args.minutes + args.after) * 60
    h = torch.zeros((H, W), device=dev, dtype=f32)
    qx = torch.zeros((H, W - 1), device=dev, dtype=f32); qy = torch.zeros((H - 1, W), device=dev, dtype=f32)
    taken = torch.zeros(len(outlets), device=dev, dtype=torch.float64)
    hmax = torch.zeros_like(h)
    t, steps, dt, rained = 0.0, 0, args.cap, 0.0
    last_taken, last_t, next_sample = np.zeros(len(outlets)), 0.0, args.sample
    peak, peak_t = np.zeros(len(outlets)), np.zeros(len(outlets))
    next_log, t0 = 300.0, time.time()
    while t < t_end - 1e-9:
        if steps % 10 == 0:  # the CFL limit from the deepest water, every few steps (h grows slowly)
            dt = min(args.cap, args.cfl * DX / math.sqrt(G * max(float(h.max()), 1e-4)))
        dt_ = min(dt, t_end - t)
        eta = zt + h
        qx = face(qx, eta[:, :-1], eta[:, 1:], zt[:, :-1], zt[:, 1:], fx, dt_, 1)
        qy = face(qy, eta[:-1, :], eta[1:, :], zt[:-1, :], zt[1:, :], fy, dt_, 0)
        out = torch.zeros_like(h)  # what each cell would give away this step: never more than it holds
        out[:, :-1] += qx.clamp(min=0); out[:, 1:] += (-qx).clamp(min=0)
        out[:-1, :] += qy.clamp(min=0); out[1:, :] += (-qy).clamp(min=0)
        out *= dt_ / DX
        fac = torch.where(out > h, h / out.clamp(min=1e-12), torch.ones_like(h))
        qx = torch.where(qx > 0, qx * fac[:, :-1], qx * fac[:, 1:])
        qy = torch.where(qy > 0, qy * fac[:-1, :], qy * fac[1:, :])
        dh = torch.zeros_like(h)
        dh[:, :-1] -= qx; dh[:, 1:] += qx
        dh[:-1, :] -= qy; dh[1:, :] += qy
        h = (h + dh * (dt_ / DX)).clamp(min=0)
        if t < rain_end:
            r_ = min(dt_, rain_end - t)
            h = h + Mf * (rain_ms * r_)
            rained += rain_ms * r_
        hv = h.ravel()[sink_idx]
        taken.index_add_(0, sink_out, hv.double() * DX * DX)
        h.view(-1)[sink_idx] = 0
        hmax = torch.maximum(hmax, h)
        t += dt_; steps += 1
        if t >= next_sample - 1e-9:
            tk = taken.cpu().numpy()
            rate = (tk - last_taken) / (t - last_t) * 60000  # L/min
            better = rate > peak
            peak[better], peak_t[better] = rate[better], t
            last_taken, last_t, next_sample = tk, t, next_sample + args.sample
        if t >= next_log:
            print(f"  {rate_mm_h:g} mm/h: {t / 60:.0f} min, {steps} steps, deepest {float(h.max()) * 100:.1f} cm, "
                  f"{time.time() - t0:.0f} s", flush=True)
            next_log += 300.0
    rain_m3 = rained * area
    taken_m3 = float(taken.sum())
    left_m3 = float((h * Mf).sum()) * DX * DX
    hm, ha = hmax.cpu().numpy(), h.cpu().numpy()
    print(f"{rate_mm_h:g} mm/h done in {time.time() - t0:.0f} s ({steps} steps): rain {rain_m3:.2f} m3, outlets took "
          f"{taken_m3:.2f}, left on the road {left_m3:.2f} ({(taken_m3 + left_m3) / rain_m3 * 100:.1f}% accounted)",
          flush=True)
    return hm, ha, {
        "rate_mm_h": rate_mm_h, "steps": steps, "rain_m3": round(rain_m3, 3), "taken_m3": round(taken_m3, 3),
        "left_m3": round(left_m3, 3),
        "outlets": [{"id": o["id"], "peak_l_min": round(float(p), 2), "peak_min": round(float(pt) / 60, 1),
                     "total_l": round(float(tk) * 1000, 1)}
                    for o, p, pt, tk in zip(outlets, peak, peak_t, taken.cpu().numpy())],
    }


arrays, runs = {}, []
for r in rates:
    hm, ha, info = run(r)
    key = f"{r:g}".replace(".", "p")
    arrays[f"hmax_{key}"] = hm.astype(np.float16)
    arrays[f"after_{key}"] = ha.astype(np.float16)
    edges = [0.0005, 0.002, 0.005, 0.01, 0.02, 0.03]
    m_ = mask.astype(bool)
    info["key"] = key
    info["hmax_area_m2"] = {f">={e * 1000:g}mm": round(float((hm[m_] >= e).sum()) * DX * DX, 1) for e in edges}
    info["after_area_m2"] = {f">={e * 1000:g}mm": round(float((ha[m_] >= e).sum()) * DX * DX, 1) for e in edges}
    runs.append(info)
np.savez_compressed(out_dir / "rain_layers.npz", res=res, x0=x0, z0=z0, **arrays)
(out_dir / "rain_layers.json").write_text(json.dumps({
    "note": "rain_layers.py: rain_swe.py's shallow-water model per rain rate. Depths in metres per 10 cm cell. Outlets "
            "take all the water that reaches them (no capacity limit). Heights along the streets are within the "
            "model's error (+-25 cm over the site): pools and kerb streams are as the surface is, where far water "
            "ends up is not reliable yet.",
    "minutes": args.minutes, "after_minutes": args.after, "runoff_coefficient": cr, "manning": args.manning,
    "grid": {"res": res, "x0": x0, "z0": z0, "width": W, "height": H}, "road_m2": round(area, 1),
    "runs": runs}, indent=1), encoding="utf-8")
print("written:", out_dir / "rain_layers.npz", flush=True)
