"""Cut the inside of each cabinet out of the cleaned AB splat, one model per cabinet, with opening cameras.

Each crop is the space inside the cabinet's walls, in the cabinets' own axes (s front to back with the
doors at -s, t along the row with B at -t, y up). It keeps the equipment and the back panel it is mounted
on, and drops the doors, side walls, roof, base and front frame. Every SH band stays in the PLY;
make_ksplat.mjs keeps degree 2. The opening camera looks straight in at mid height. Writes
PLY_DIR/cabinet_<a|b>_inside_yup.ply and JSON_DIR/cabinet_<a|b>.json.

    python -I web_demo/crop_cabinets.py runs/box_cabinets_ab_gs_f2/cabinets_clean_yup.ply \
        runs/box_cabinets_ab_gs_f2 web_demo/splats
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

THETA = np.radians(67.5)  # the cabinets' axes in the export frame
# Walls, from the Gaussians' layout: B's sides at t -2.5 and -0.65, its floor at y 3.5 over the base; all
# of B's equipment, the side rail's lamp, socket and breakers included, sits at s 1.55-2.2 and below y 7.5
# (the Emerson rectifier shelf at the top at 1.9-2.05, deeper than the back wall the far views suggest).
# In front of it is empty space, where only faint haze grew (3% of B's Gaussians, median opacity 0.11
# against 0.96), so B's crop starts at s 1.45. A's sides at t 1.2 and 3.05, its rack face at s 0.25
# behind the front frame. Both roofs at y 7.8.
INSIDE = {
    "a": dict(box=dict(s=(0.0, 2.0), t=(1.27, 3.0), y=(3.15, 7.75)), eye=(-5.2, 2.13, 5.5), target=(0.5, 2.13, 5.45)),
    "b": dict(box=dict(s=(1.45, 2.2), t=(-2.45, -0.72), y=(3.45, 7.55)), eye=(-4.6, -1.58, 5.6), target=(1.6, -1.58, 5.5)),
}
# The photos all look in through the front; the walls hid the inside from the sides, so turned much past
# this it is haze. index.html holds the orbit within these degrees of the opening view.
LIMITS = {"azimuth": 30, "polar": 20, "distance": 1.5}


def to_xyz(s: float, t: float, y: float) -> list[float]:
    return [round(float(s * np.cos(THETA) - t * np.sin(THETA)), 4), y,
            round(float(s * np.sin(THETA) + t * np.cos(THETA)), 4)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clean", type=Path, help="The cleaned cabinets export (Y-up), e.g. cabinets_clean_yup.ply.")
    parser.add_argument("ply_dir", type=Path, help="Where the cropped PLYs go.")
    parser.add_argument("json_dir", type=Path, help="Where the opening-camera JSONs for index.html go.")
    args = parser.parse_args()

    with args.clean.open("rb") as handle:
        header = []
        while (line := handle.readline().decode("ascii").rstrip("\n")) != "end_header":
            header.append(line)
        names = [h.split()[2] for h in header if h.startswith("property")]
        data = np.fromfile(handle, dtype=np.dtype([(n, "<f4") for n in names]))
    x, y, z = (data[k].astype(np.float64) for k in "xyz")
    loc = dict(s=x * np.cos(THETA) + z * np.sin(THETA), t=-x * np.sin(THETA) + z * np.cos(THETA), y=y)
    # Below 1/255 opacity a Gaussian draws nothing (the rasterizers skip it) and the .ksplat drops it.
    drawn = 255 / (1 + np.exp(-data["opacity"].astype(np.float64))) >= 1
    for name, spec in INSIDE.items():
        keep = np.all([(loc[k] >= lo) & (loc[k] <= hi) for k, (lo, hi) in spec["box"].items()], 0)
        part = data[keep]
        out = args.ply_dir / f"cabinet_{name}_inside_yup.ply"
        lines = [f"element vertex {len(part)}" if h.startswith("element vertex") else h for h in header]
        with out.open("wb") as handle:
            handle.write(("\n".join(lines + ["end_header"]) + "\n").encode("ascii"))
            part.tofile(handle)
        camera = {"position": to_xyz(*spec["eye"]), "target": to_xyz(*spec["target"]), "up": [0.0, 1.0, 0.0],
                  "gaussians": int((keep & drawn).sum()), "shDegree": 2, "limits": LIMITS}
        (args.json_dir / f"cabinet_{name}.json").write_text(json.dumps(camera, indent=1), encoding="utf-8")
        print(f"cabinet {name.upper()}: kept {keep.sum():,} of {len(keep):,} Gaussians "
              f"({camera['gaussians']:,} visible) -> {out}")


if __name__ == "__main__":
    main()
