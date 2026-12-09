"""Crack probability for every walk frame, for the road's orthophoto (ortho_road.py).

    python -I crack_prob_frames.py <frames folder> <out folder> [--package <crack_detector_1class_best folder>]

The model is crack_detector_1class_best (the one the Edge AI page runs on these same walk clips; it was taught that
joints and patches are not cracks). It lives in the Road Crack 3D Segmentation repository under
models/deepcrack/crack_detector_1class_best: give that folder with --package or the CRACK_DETECTOR_PACKAGE environment
variable. As for the sections' labels (web/tools/crack_labels.py there), the probability is the mean of the
full-resolution and the half-resolution prediction. Written as 8-bit PNG (probability x 255), one per frame, same
name. Frames already done are skipped.
"""
import argparse, importlib.util, os, sys, time
from pathlib import Path
import cv2, numpy as np, torch

ap = argparse.ArgumentParser()
ap.add_argument("frames", type=Path); ap.add_argument("out", type=Path)
ap.add_argument("--package", type=Path, default=os.environ.get("CRACK_DETECTOR_PACKAGE"),
                help="the crack_detector_1class_best folder (default: $CRACK_DETECTOR_PACKAGE)")
args = ap.parse_args()
if args.package is None:
    ap.error("give --package or set CRACK_DETECTOR_PACKAGE to the crack_detector_1class_best folder")
spec = importlib.util.spec_from_file_location("crack_detector", args.package / "crack_detector.py")
cd = importlib.util.module_from_spec(spec); spec.loader.exec_module(cd)
det = cd.CrackDetector(device="cuda")
args.out.mkdir(parents=True, exist_ok=True)
files = sorted(p for p in args.frames.glob("*.png") if not (args.out / p.name).exists())
print(f"threshold {det.threshold}, {len(files)} frames to do", flush=True)
t0 = time.time()
for i, p in enumerate(files):
    img = cv2.imread(str(p))
    with torch.inference_mode():
        full = det.predict(img)
        half = det.predict(img, scale=0.5)
    if half.shape != full.shape:
        half = cv2.resize(half, (full.shape[1], full.shape[0]), interpolation=cv2.INTER_LINEAR)
    prob = (full + half) / 2
    cv2.imwrite(str(args.out / p.name), np.clip(prob * 255 + 0.5, 0, 255).astype(np.uint8))
    if i % 100 == 0:
        print(f"{i}/{len(files)} {time.time() - t0:.0f} s, crack share {(prob > det.threshold).mean() * 100:.2f}%", flush=True)
print(f"done {len(files)} in {time.time() - t0:.0f} s", flush=True)
