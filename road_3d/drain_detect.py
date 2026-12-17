"""Run the drain model over every walk frame and keep each detection with its mask outline, for drain_locate.py.

usage: drain_detect.py <best.pt> <frames folder> <out detections.json> [--imgsz 1920] [--conf 0.2]
Writes [{"frame", "conf", "box": [x0, y0, x1, y1], "points": [[x, y], ...]}] in pixels of the 1920 x 1080 frame.
"""
import argparse, json, time
from pathlib import Path
import cv2, numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", type=Path)
    ap.add_argument("frames", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--imgsz", type=int, default=1920)
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    from ultralytics import YOLO
    m = YOLO(args.weights)
    files = sorted(args.frames.glob("*.png"))
    dets, t0 = [], time.time()
    for k in range(0, len(files), args.batch):
        chunk = files[k:k + args.batch]
        for f, res in zip(chunk, m.predict([str(f) for f in chunk], imgsz=args.imgsz, conf=args.conf, verbose=False)):
            if res.boxes is None or not len(res.boxes):
                continue
            polys = res.masks.xy if res.masks is not None else [None] * len(res.boxes)
            for b, c, poly in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), polys):
                pts = []
                if poly is not None and len(poly) >= 3:
                    pts = cv2.approxPolyDP(poly.astype(np.float32).reshape(-1, 1, 2), 1.0, True).reshape(-1, 2)
                    pts = [[round(float(x), 1), round(float(y), 1)] for x, y in (pts if len(pts) >= 3 else poly)]
                dets.append({"frame": f.name, "conf": round(float(c), 3), "box": [round(float(v), 1) for v in b], "points": pts})
        if (k // args.batch) % 40 == 0:
            print(f"{k + len(chunk)}/{len(files)} frames, {len(dets)} detections, {time.time() - t0:.0f} s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dets), encoding="utf-8")
    n = len({d["frame"] for d in dets})
    print(f"{len(dets)} detections (conf >= {args.conf}) in {n} of {len(files)} frames; "
          f"{sum(d['conf'] >= 0.5 for d in dets)} with conf >= 0.5; {time.time() - t0:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
