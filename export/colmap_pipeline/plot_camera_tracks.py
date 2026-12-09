"""Plot the registered camera path per source video, seen from above.

For a grid of streets this is the check that matters: it shows which clip drove
which road, whether the passes line up at the junctions, and whether any clip
was reconstructed off on its own. A junction that failed to link shows up as two
tracks that should cross but do not, or as a duplicated street offset from
itself.

    python export/colmap_pipeline/plot_camera_tracks.py ^
        --model data\\scenes_1080p\\sparse\\0 --output runs\\tracks.png
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "asset_pipeline"))
from colmap_model import read_cameras, read_frames  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--database", type=Path, default=None,
                        help="Optional COLMAP database; adds cross-clip link counts.")
    parser.add_argument("--group-pattern", default=r"^(v\d+)_",
                        help="Regex whose first group names the source clip.")
    parser.add_argument("--heading-arrows", type=int, default=14,
                        help="Arrows drawn per clip to show travel direction.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = read_frames(args.model / "images.bin")
    cameras = read_cameras(args.model / "cameras.bin")
    if not frames:
        raise SystemExit(f"No registered images in {args.model}")
    print(f"registered images: {len(frames):,}")

    pattern = re.compile(args.group_pattern)
    groups: dict[str, list] = defaultdict(list)
    for frame in sorted(frames, key=lambda f: f.name):
        match = pattern.match(frame.name)
        groups[match.group(1) if match else "other"].append(frame)

    # The road plane is x/z in COLMAP's frame for this capture; y is height.
    figure, axis = plt.subplots(figsize=(11, 11))
    colours = plt.cm.tab10(np.linspace(0, 1, max(10, len(groups))))
    summary = {}
    for index, (name, members) in enumerate(sorted(groups.items())):
        centres = np.array([f.center for f in members])
        forwards = np.array([f.forward for f in members])
        axis.plot(centres[:, 0], centres[:, 2], "-", linewidth=1.6,
                  color=colours[index], label=f"{name}  ({len(members)} frames)")
        axis.plot(centres[0, 0], centres[0, 2], "o", color=colours[index], markersize=9)
        step = max(1, len(members) // max(1, args.heading_arrows))
        for pick in range(0, len(members), step):
            axis.arrow(
                centres[pick, 0], centres[pick, 2],
                forwards[pick, 0] * 0.22, forwards[pick, 2] * 0.22,
                head_width=0.07, color=colours[index], alpha=0.75, length_includes_head=True,
            )
        summary[name] = {
            "frames": len(members),
            "extent_x": [round(float(centres[:, 0].min()), 3), round(float(centres[:, 0].max()), 3)],
            "extent_z": [round(float(centres[:, 2].min()), 3), round(float(centres[:, 2].max()), 3)],
        }

    if args.database is not None and args.database.exists():
        import sqlite3

        con = sqlite3.connect(str(args.database))
        names = {i: n for i, n in con.execute("SELECT image_id,name FROM images")}
        registered = {f.name for f in frames}
        cross = defaultdict(int)
        limit = 2147483647
        for pair_id, rows in con.execute(
            "SELECT pair_id, rows FROM two_view_geometries WHERE rows>0"
        ):
            a, b = pair_id // limit, pair_id % limit
            if a not in names or b not in names:
                continue
            if names[a] not in registered or names[b] not in registered:
                continue
            ma, mb = pattern.match(names[a]), pattern.match(names[b])
            ka = ma.group(1) if ma else "other"
            kb = mb.group(1) if mb else "other"
            if ka != kb:
                cross[tuple(sorted((ka, kb)))] += 1
        summary["cross_clip_links_between_registered_images"] = {
            f"{k[0]}-{k[1]}": v for k, v in sorted(cross.items(), key=lambda x: -x[1])
        }

    axis.set_aspect("equal")
    axis.set_xlabel("x (COLMAP units)")
    axis.set_ylabel("z (COLMAP units)")
    axis.set_title(f"Camera tracks, {len(frames):,} registered images")
    axis.legend(loc="best", fontsize=9)
    axis.grid(alpha=0.3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=130, bbox_inches="tight")
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
