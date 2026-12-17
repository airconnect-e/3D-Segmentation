"""Pick walk frames for annotation by the distance walked, not by time: one frame per --spacing metres of each clip's
path (the sharpest in that stretch), so standing still or turning round does not fill the set with near copies, and
each stretch of road edge appears once per pass (out and back look at it from both sides).

Positions come from the road model and road-map.json (metres). The picked frames are hard-linked (or copied) into
<out>/images, with frames_manifest.csv and selection_summary.json beside them; selection_summary.json has
total_selected_frames, so export/colmap_pipeline/upload_frames_to_roboflow.py can take it as --completion-marker.

usage: select_frames_by_distance.py --road colmap/zip/ba2 --map map/road-map.json --frames frames
                                    --manifest frames_manifest.csv --out roboflow_x [--spacing 5] [--dry-run]
"""
import argparse, csv, json, os, shutil
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pycolmap

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--road", type=Path, required=True); ap.add_argument("--map", type=Path, required=True)
ap.add_argument("--frames", type=Path, required=True); ap.add_argument("--manifest", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--spacing", type=float, default=5.0, help="metres walked between picked frames")
ap.add_argument("--dry-run", action="store_true", help="only print how many frames each spacing would give")
args = ap.parse_args()

M = np.array(json.loads(args.map.read_text(encoding="utf-8"))["model_to_map"])
rows = {r["image"]: r for r in csv.DictReader(args.manifest.open(encoding="utf-8", newline=""))}
rec = pycolmap.Reconstruction(str(args.road))
ims = sorted((im for im in rec.images.values() if im.has_pose and "/" not in im.name), key=lambda im: im.name)
names = [im.name for im in ims]
pos = np.array([im.projection_center() for im in ims]) @ M[:3, :3].T + M[:3, 3]
clip = np.array([n[:3] for n in names])
sharp = np.array([float(rows[n]["sharpness"]) for n in names])


def pick(spacing):
    chosen = []
    for k in sorted(set(clip)):
        idx = np.flatnonzero(clip == k)
        step = np.r_[0.0, np.linalg.norm(np.diff(pos[idx][:, [0, 2]], axis=0), axis=1)]
        walked = np.cumsum(step)
        stretch = np.floor(walked / spacing).astype(int)
        for s in np.unique(stretch):
            members = idx[stretch == s]
            chosen.append(int(members[np.argmax(sharp[members])]))
    return sorted(chosen)


for k in sorted(set(clip)):
    idx = np.flatnonzero(clip == k)
    print(f"{k}: {len(idx)} frames, {np.linalg.norm(np.diff(pos[idx][:, [0, 2]], axis=0), axis=1).sum():.0f} m walked")
if args.dry_run:
    for s in (2, 3, 4, 5, 6, 8, 10):
        print(f"spacing {s} m -> {len(pick(s))} frames")
    raise SystemExit

chosen = pick(args.spacing)
images = args.out / "images"
images.mkdir(parents=True, exist_ok=True)
if any(images.iterdir()):
    raise SystemExit(f"{images} is not empty")
for i in chosen:
    src, dst = args.frames / names[i], images / names[i]
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
with (args.out / "frames_manifest.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[names[0]]) + ["x_m", "z_m"])
    w.writeheader()
    for i in chosen:
        w.writerow({**rows[names[i]], "x_m": round(float(pos[i, 0]), 2), "z_m": round(float(pos[i, 2]), 2)})
per = {k: int(sum(clip[i] == k for i in chosen)) for k in sorted(set(clip))}
summary = {"selection": f"sharpest frame per {args.spacing:g} m walked, per clip", "road_model": str(args.road),
           "source_images": str(args.frames), "output_dir": str(images), "spacing_m": args.spacing,
           "total_selected_frames": len(chosen), "per_clip": per, "created_at_utc": datetime.now(timezone.utc).isoformat()}
(args.out / "selection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
