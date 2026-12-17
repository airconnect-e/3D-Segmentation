"""Place the drains found in the frames (drain_detect.py) on the road map: rays from each frame's camera through the
detection's mask meet the road surface; detections of the same drain from many frames are grouped into one drain.

1. Ground: map-frame height y on a 10 cm grid from road_surface_5cm.ply, extended up to --reach m past the mapped
   surface (gutters and kerb openings sit on its edge).
2. Each detection: up to 48 pixels inside its mask -> rays (camera pose from the COLMAP model, model_to_map from
   road-map.json) -> first crossing with the ground. Its place = the median of the crossings; kept when at least a third
   of the rays land, at most --max-dist m from the camera (far views place a small grate badly).
3. Groups: average-linkage clustering of the places, --join m apart. Place of a group = weighted mean (confidence /
   distance), after dropping members more than 1 m from the group's median.
4. A group is a drain when seen in at least --min-frames frames with best confidence >= --min-conf, unless the
   --review file (checked by eye on the sheets) drops it.

Outputs in <out>: located.json (per detection), drains_all.json (every group with its numbers), grates.json (the
drains, for rain_sim.py --outlets: x, z map frame, r 0.3 m), drains_map.png (road from above, numbered drains, grey =
groups left out), drain_sheet_NN.jpg (best close view of each group, same numbers, red outline = the mask).

usage: drain_locate.py <detections.json> <frames> <COLMAP model> <road-map.json> <road_surface_5cm.ply> <out>
"""
import argparse, json, math
from pathlib import Path
import cv2, numpy as np, pycolmap
from scipy.cluster.hierarchy import fcluster, linkage


def read_ply(path):
    with open(path, "rb") as f:
        n = off = 0
        while True:
            line = f.readline(); off += len(line)
            if line.startswith(b"element vertex"): n = int(line.split()[-1])
            if line.strip() == b"end_header": break
    v = np.memmap(path, np.dtype([("p", "<f4", 3), ("c", "u1", 3)]), "r", off, (n,))
    return np.array(v["p"], np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("detections", "frames", "model", "map", "surface", "out"):
        ap.add_argument(a, type=Path)
    ap.add_argument("--res", type=float, default=0.1)
    ap.add_argument("--reach", type=float, default=1.0, help="ground extended this far past the mapped surface, m")
    ap.add_argument("--max-dist", type=float, default=14.0, help="detections farther from the camera are not placed, m")
    ap.add_argument("--join", type=float, default=1.0, help="places closer than this are one drain, m")
    ap.add_argument("--min-frames", type=int, default=2)
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--review", type=Path, help='checked by eye: {"drop": {"<id>": "reason"}}; ids as numbered by this run')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dets = json.loads(args.detections.read_text(encoding="utf-8"))
    doc = json.loads(args.map.read_text(encoding="utf-8"))
    M = np.array(doc["model_to_map"], float); A, b = M[:3, :3], M[:3, 3]

    # 1. ground height grid, map frame
    P = read_ply(args.surface)
    res = args.res
    x0, z0 = P[:, 0].min() - args.reach - 1, P[:, 2].min() - args.reach - 1
    W = int((P[:, 0].max() + args.reach + 1 - x0) / res) + 1; H = int((P[:, 2].max() + args.reach + 1 - z0) / res) + 1
    k = ((P[:, 2] - z0) / res).astype(np.int64) * W + ((P[:, 0] - x0) / res).astype(np.int64)
    cnt = np.bincount(k, minlength=W * H).reshape(H, W)
    ys = np.bincount(k, P[:, 1], minlength=W * H).reshape(H, W)
    have = cnt > 0
    g = np.where(have, ys / np.maximum(cnt, 1), 0).astype(np.float32)
    out = g.copy(); done = have.copy()
    for s in (1.5, 4, 10):  # fill gaps and reach past the edge by normalized convolution
        num = cv2.GaussianBlur(np.where(done, out, 0).astype(np.float32), (0, 0), s)
        den = cv2.GaussianBlur(done.astype(np.float32), (0, 0), s)
        new = ~done & (den > 0.02)
        out[new] = num[new] / den[new]; done |= new
    near = cv2.dilate(have.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(args.reach / res) + 1,) * 2)) > 0
    ground = np.where(near & done, out, np.nan).astype(np.float32)
    print(f"ground grid {W} x {H} at {res} m from {len(P):,} points")

    # 2. place each detection
    rec = pycolmap.Reconstruction(str(args.model))
    cam = rec.cameras[next(iter(rec.cameras))]
    by = {im.name: im for im in rec.images.values() if im.has_pose}
    ts = np.arange(0.3, args.max_dist * 1.3, 0.03)
    rng = np.random.default_rng(0)
    placed = []
    for i, d in enumerate(dets):
        im = by.get(d["frame"])
        if im is None or len(d["points"]) < 3:
            continue
        mk = np.zeros((1080, 1920), np.uint8)
        cv2.fillPoly(mk, [np.array(d["points"], np.int32)], 1)
        vv, uu = np.nonzero(mk)
        if not len(uu):
            continue
        pick = rng.choice(len(uu), min(48, len(uu)), replace=False)
        uv = np.c_[uu[pick], vv[pick]].astype(np.float64) + 0.5
        xy = cam.cam_from_img(uv)
        R = im.cam_from_world().rotation.matrix()
        dirs = (np.c_[xy, np.ones(len(xy))] @ R) @ A.T  # camera -> model -> map
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        C = A @ im.projection_center() + b
        pts = C + ts[None, :, None] * dirs[:, None, :]  # rays x steps x 3
        cc = ((pts[..., 0] - x0) / res).astype(int); rr = ((pts[..., 2] - z0) / res).astype(int)
        ok = (cc >= 0) & (cc < W) & (rr >= 0) & (rr < H)
        gy = np.full(cc.shape, np.nan, np.float32)
        gy[ok] = ground[rr[ok], cc[ok]]
        s = pts[..., 1] - gy
        cross = (s[:, 1:] <= 0) & (s[:, :-1] > 0)  # NaN compares False: both steps must be on the ground grid
        hits = []
        for r_ in range(len(dirs)):
            j = np.flatnonzero(cross[r_])
            if len(j):
                j = j[0]; f = s[r_, j] / (s[r_, j] - s[r_, j + 1])
                hits.append(pts[r_, j] + f * (pts[r_, j + 1] - pts[r_, j]))
        if len(hits) < len(dirs) / 3:
            continue
        hits = np.array(hits)
        p = np.median(hits, axis=0)
        dist = math.hypot(p[0] - C[0], p[2] - C[2])
        if dist > args.max_dist:
            continue
        placed.append({"i": i, "frame": d["frame"], "conf": d["conf"], "x": round(float(p[0]), 3), "y": round(float(p[1]), 3),
                       "z": round(float(p[2]), 3), "dist": round(dist, 2), "spread": round(float(np.median(np.hypot(*(hits[:, [0, 2]] - p[[0, 2]]).T))), 3)})
    print(f"{len(placed)} of {len(dets)} detections placed on the ground (within {args.max_dist} m of the camera)")
    (args.out / "located.json").write_text(json.dumps(placed), encoding="utf-8")

    # 3. group
    X = np.array([[p["x"], p["z"]] for p in placed])
    lab = fcluster(linkage(X, "average"), args.join, "distance") if len(X) > 1 else np.ones(len(X), int)
    groups = []
    for g_ in np.unique(lab):
        mem = [p for p, l in zip(placed, lab) if l == g_]
        xz = np.array([[p["x"], p["z"]] for p in mem]); med = np.median(xz, axis=0)
        keep = [p for p, q in zip(mem, xz) if np.hypot(*(q - med)) <= 1.0] or mem
        w = np.array([p["conf"] / max(p["dist"], 2.0) for p in keep])
        c = np.array([[p["x"], p["z"]] for p in keep]).T @ w / w.sum()
        frames = sorted({p["frame"] for p in mem})
        best = max(mem, key=lambda p: p["conf"] / max(p["dist"], 2.0))
        groups.append({"x": round(float(c[0]), 2), "z": round(float(c[1]), 2), "frames": len(frames),
                       "clips": sorted({f[:3] for f in frames}), "best_conf": max(p["conf"] for p in mem),
                       "mean_conf": round(float(np.mean([p["conf"] for p in mem])), 3),
                       "scatter_m": round(float(np.median(np.hypot(*(xz - c).T))), 2), "nearest_view_m": min(p["dist"] for p in mem),
                       "best": best, "detections": len(mem)})
    groups.sort(key=lambda g: (g["z"], g["x"]))
    n = 0
    for g in groups:
        g["drain"] = g["frames"] >= args.min_frames and g["best_conf"] >= args.min_conf
        if g["drain"]:
            n += 1; g["id"] = n
    for g in groups:
        if not g["drain"]:
            n += 1; g["id"] = n
    groups.sort(key=lambda g: g["id"])
    if args.review:  # ids stay as numbered, so the review keeps pointing at the same groups
        drop = json.loads(args.review.read_text(encoding="utf-8")).get("drop", {})
        for g in groups:
            if str(g["id"]) in drop and g["drain"]:
                g["drain"] = False; g["dropped"] = drop[str(g["id"])]
        print(f"review: {sum('dropped' in g for g in groups)} drains dropped by eye")
    (args.out / "drains_all.json").write_text(json.dumps(groups, indent=1, ensure_ascii=False), encoding="utf-8")
    grates = [{"x": g["x"], "z": g["z"], "r": 0.3, "name": f"drain {g['id']}", "kind": "grate"} for g in groups if g["drain"]]
    (args.out / "grates.json").write_text(json.dumps(grates, indent=1), encoding="utf-8")
    nd = sum(g["drain"] for g in groups)
    print(f"{len(groups)} groups; {nd} drains (>= {args.min_frames} frames, best conf >= {args.min_conf}); "
          f"{len(groups) - nd} left out -> grates.json")

    # 4. pictures: the map and one close view per group
    sc = 6  # px per metre
    pad = 3
    gx0, gz0 = x0, z0
    img = np.full((int(H * res * sc), int(W * res * sc), 3), 255, np.uint8)
    road = cv2.resize(have.astype(np.uint8) * 255, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    img[road > 0] = (205, 205, 205)
    to = lambda x, z: (int((x - gx0) * sc), int((z - gz0) * sc))
    for p in placed:
        cv2.circle(img, to(p["x"], p["z"]), 1, (255, 170, 120), -1)
    for g in groups:
        col = (0, 0, 230) if g["drain"] else (140, 140, 140)
        cv2.circle(img, to(g["x"], g["z"]), 5 if g["drain"] else 3, col, -1 if g["drain"] else 1, cv2.LINE_AA)
        if g["drain"]:
            cv2.putText(img, str(g["id"]), (to(g["x"], g["z"])[0] + 6, to(g["x"], g["z"])[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 160), 1, cv2.LINE_AA)
    cv2.arrowedLine(img, (img.shape[1] - 30, 60), (img.shape[1] - 30, 25), (0, 0, 0), 2, tipLength=0.3)
    cv2.putText(img, "N", (img.shape[1] - 37, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.line(img, (20, img.shape[0] - 20), (20 + 10 * sc, img.shape[0] - 20), (0, 0, 0), 2)
    cv2.putText(img, "10 m", (20, img.shape[0] - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.imwrite(str(args.out / "drains_map.png"), img)

    tiles = []
    for g in groups:
        p = g["best"]; d = dets[p["i"]]
        fr = cv2.imread(str(args.frames / d["frame"]))
        bx = d["box"]; cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
        s_ = max(bx[2] - bx[0], bx[3] - bx[1]) * 3 + 120
        xa, ya = int(np.clip(cx - s_ / 2, 0, 1920 - s_)), int(np.clip(cy - s_ / 2, 0, 1080 - s_))
        cv2.polylines(fr, [np.array(d["points"], np.int32)], True, (0, 0, 255), 1, cv2.LINE_AA)
        t = cv2.resize(fr[ya:ya + int(s_), xa:xa + int(s_)], (300, 300), interpolation=cv2.INTER_CUBIC)
        lab_ = f"{g['id']} {'drain' if g['drain'] else 'out'} {g['frames']}f {g['best_conf']:.2f}"
        for th, col in ((4, (0, 0, 0)), (2, (0, 255, 255) if g["drain"] else (200, 200, 200))):
            cv2.putText(t, lab_, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, th)
        tiles.append(t)
    for k_ in range(0, len(tiles), 24):
        t = tiles[k_:k_ + 24]
        while len(t) % 6:
            t.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(args.out / f"drain_sheet_{k_ // 24:02d}.jpg"), np.vstack([np.hstack(t[i:i + 6]) for i in range(0, len(t), 6)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", args.out)


if __name__ == "__main__":
    main()
