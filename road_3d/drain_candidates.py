"""Find drains the labels missed: run a trained drain model over every uploaded frame and keep each detection that does
not overlap a labelled polygon. Writes candidates.json (frame, box, confidence, polygon from the mask) and numbered
crop sheets (sheet_NN.jpg, 24 crops each, red box = the detection, green = existing labels nearby) to check by eye.

The checked result goes into a review file: {"accept": [ids], "reject": [ids]}; drain_dataset.py --extra reads it.

usage: drain_candidates.py <best.pt> <frames folder> <roboflow_annotations.json> <out folder> [--conf 0.15]
"""
import argparse, json
from pathlib import Path
import cv2, numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", type=Path)
    ap.add_argument("frames", type=Path)
    ap.add_argument("annotations", type=Path, help="roboflow_annotations.json from drain_dataset.py")
    ap.add_argument("out", type=Path)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--per-sheet", type=int, default=24)
    args = ap.parse_args()
    from ultralytics import YOLO
    m = YOLO(args.weights)
    recs = json.loads(args.annotations.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)

    cands = []
    for r in recs:
        f = args.frames / r["name"]
        res = m.predict(str(f), imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        if res.boxes is None or not len(res.boxes):
            continue
        gt = [np.array(p["points"], float) for p in r["polygons"]]
        gtb = [(q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()) for q in gt]
        polys = res.masks.xy if res.masks is not None else [None] * len(res.boxes)
        for b, c, poly in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), polys):
            hit = False
            for g in gtb:  # overlaps a label: not a candidate
                ix = max(0, min(b[2], g[2]) - max(b[0], g[0])); iy = max(0, min(b[3], g[3]) - max(b[1], g[1]))
                small = min((b[2] - b[0]) * (b[3] - b[1]), (g[2] - g[0]) * (g[3] - g[1]))
                if small > 0 and ix * iy / small > 0.3:
                    hit = True
            if hit:
                continue
            pts = []
            if poly is not None and len(poly) >= 3:
                pts = cv2.approxPolyDP(poly.astype(np.float32).reshape(-1, 1, 2), 1.5, True).reshape(-1, 2)
                if len(pts) < 3:
                    pts = poly
                pts = [[round(float(x), 1), round(float(y), 1)] for x, y in pts]
            cands.append({"id": len(cands), "name": r["name"], "conf": round(float(c), 3),
                          "box": [round(float(v), 1) for v in b], "points": pts, "frame_has_labels": bool(gt)})
    cands.sort(key=lambda d: -d["conf"])
    for i, d in enumerate(cands):
        d["id"] = i
    (args.out / "candidates.json").write_text(json.dumps(cands, indent=0), encoding="utf-8")

    # crop sheets: wide context so a grate can be told from a stain
    tiles = []
    ims = {}
    for d in cands:
        if d["name"] not in ims:
            ims = {d["name"]: cv2.imread(str(args.frames / d["name"]))}
        im = ims[d["name"]].copy()
        rr = next(r for r in recs if r["name"] == d["name"])
        for p in rr["polygons"]:
            cv2.polylines(im, [np.array(p["points"], np.int32)], True, (0, 255, 0), 2)
        b = d["box"]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        s = max(b[2] - b[0], b[3] - b[1]) * 2.2 + 90
        x0, y0 = int(np.clip(cx - s / 2, 0, 1920 - s)), int(np.clip(cy - s / 2, 0, 1080 - s))
        x1, y1 = int(min(x0 + s, im.shape[1])), int(min(y0 + s, im.shape[0]))
        cr = im[y0:y1, x0:x1].copy()
        cv2.rectangle(cr, (int(b[0] - x0) - 2, int(b[1] - y0) - 2), (int(b[2] - x0) + 2, int(b[3] - y0) + 2), (0, 0, 255), 1)
        cr = cv2.resize(cr, (300, 300), interpolation=cv2.INTER_CUBIC)
        for th, col in ((4, (0, 0, 0)), (2, (0, 255, 255))):
            cv2.putText(cr, f"#{d['id']} {d['conf']:.2f}", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, th)
        tiles.append(cr)
    for k in range(0, len(tiles), args.per_sheet):
        t = tiles[k:k + args.per_sheet]
        while len(t) % 6:
            t.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(t[i:i + 6]) for i in range(0, len(t), 6)])
        cv2.imwrite(str(args.out / f"sheet_{k // args.per_sheet:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    n_lab = sum(d["frame_has_labels"] for d in cands)
    print(f"{len(cands)} candidates (conf >= {args.conf}) in {len({d['name'] for d in cands})} frames; "
          f"{n_lab} in frames that already have labels; {sum(d['conf'] >= 0.5 for d in cands)} with conf >= 0.5")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
