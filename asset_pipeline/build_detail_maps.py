"""Precompute per-image detail relief: what the AI depth sees and COLMAP does not.

Stage 3 of the "sharpest plus most realistic relief" build. The residual is the
same for every mesh tile, so it is computed once for the whole image set here and
cached, rather than recomputed inside each tile's Blender bake.

Run from the training environment, not from Blender::

    .venv-gsplat311\\Scripts\\python.exe asset_pipeline\\build_detail_maps.py ^
        --aligned-dir runs\\depth\\..._aligned ^
        --colmap-depth-dir data\\scenes\\dense_visibility\\stereo\\depth_maps ^
        --output-dir runs\\depth\\detail

The report it writes shows how much relief was added per class, using the
semantic masks. That is the check that matters: the residual should light up on
crack and joint, the classes measured to be geometrically flat, and stay near
zero on plain road.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from detail_normal import detail_residual, read_colmap_depth_map  # noqa: E402

CLASS_NAMES = {0: "background", 1: "crack", 2: "joint", 3: "patching"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned-dir", type=Path, required=True,
                        help="Output of depth/align_depth_to_sparse.py --write-maps.")
    parser.add_argument("--colmap-depth-dir", type=Path, required=True,
                        help="stereo/depth_maps from the COLMAP dense workspace.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path, default=None,
                        help="Semantic masks, used only to report relief per class.")
    parser.add_argument(
        "--sigma", type=float, default=8.0,
        help="Low-pass radius in pixels. Relief finer than this is kept; "
             "anything broader is left to the measured geometry. Measured "
             "on this scene against the road immediately beside each crack, "
             "the crack-to-road contrast peaks near 8 px at 1.76x.",
    )
    parser.add_argument(
        "--clamp", type=float, default=0.02,
        help="Maximum residual magnitude in COLMAP units, so one bad frame "
             "cannot punch a spike into the surface.",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.sigma <= 0:
        parser.error("--sigma must be positive")
    return args


def main() -> None:
    args = parse_args()
    aligned_root = args.aligned_dir.resolve()
    depth_root = args.colmap_depth_dir.resolve()
    output_root = args.output_dir.resolve()
    (output_root / "residual").mkdir(parents=True, exist_ok=True)

    report_path = aligned_root / "alignment_report.json"
    if not report_path.exists():
        raise SystemExit(f"No alignment_report.json under {aligned_root}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    files = report.get("aligned_files", {})
    if not files:
        raise SystemExit("The alignment report lists no aligned maps.")
    names = sorted(files)
    if args.limit:
        names = names[: args.limit]
    print(f"{len(names)} aligned depth maps to process")

    masks_root = args.masks_dir.resolve() if args.masks_dir else None
    if masks_root is not None and not masks_root.is_dir():
        raise SystemExit(f"--masks-dir does not exist: {masks_root}")
    class_sum: dict[int, float] = {}
    class_count: dict[int, int] = {}

    written: dict[str, str] = {}
    skipped: list[str] = []
    for index, name in enumerate(names, start=1):
        target = output_root / "residual" / f"{name.replace('/', '__')}.npz"
        if args.resume and target.exists():
            written[name] = target.name
            continue

        aligned_path = aligned_root / "aligned" / Path(files[name]).name
        if not aligned_path.exists():
            aligned_path = aligned_root / files[name]
        depth_path = depth_root / f"{name}.geometric.bin"
        if not depth_path.exists():
            skipped.append(f"{name}: no COLMAP depth map")
            continue
        with np.load(aligned_path) as handle:
            ai_depth = handle["depth"].astype(np.float32)
            ai_valid = handle["valid"].astype(bool)
        colmap_depth = read_colmap_depth_map(depth_path)

        residual, usable = detail_residual(
            ai_depth, ai_valid, colmap_depth, args.sigma, args.clamp
        )
        np.savez_compressed(
            target,
            residual=residual.astype(np.float16),
            valid=usable,
        )
        written[name] = target.name

        if masks_root is not None:
            mask_path = masks_root / name
            if mask_path.exists():
                from PIL import Image

                mask = np.asarray(Image.open(mask_path))
                if mask.shape == residual.shape:
                    magnitude = np.abs(residual)
                    for value in np.unique(mask):
                        key = int(value)
                        selection = (mask == value) & usable
                        if selection.any():
                            class_sum[key] = class_sum.get(key, 0.0) + float(
                                magnitude[selection].sum()
                            )
                            class_count[key] = class_count.get(key, 0) + int(selection.sum())

        if index % 100 == 0 or index == len(names):
            print(f"  {index}/{len(names)}", flush=True)

    summary = {
        "aligned_dir": str(aligned_root),
        "colmap_depth_dir": str(depth_root),
        "sigma_px": args.sigma,
        "clamp_colmap_units": args.clamp,
        "maps_written": len(written),
        "maps_skipped": len(skipped),
        "relief_is": "inferred from appearance, not measured; for normal maps only",
    }
    if class_count:
        per_class = {}
        for key in sorted(class_count):
            per_class[CLASS_NAMES.get(key, str(key))] = {
                "pixels": class_count[key],
                "mean_abs_residual": round(class_sum[key] / class_count[key], 8),
            }
        summary["relief_per_class"] = per_class
        background = per_class.get("background", {}).get("mean_abs_residual")
        if background:
            summary["relief_vs_background"] = {
                name: round(values["mean_abs_residual"] / background, 3)
                for name, values in per_class.items()
            }
    if skipped:
        summary["skipped_examples"] = skipped[:5]

    (output_root / "detail_manifest.json").write_text(
        json.dumps({"summary": summary, "files": written}, indent=2), encoding="utf-8"
    )
    print("\n" + json.dumps(summary, indent=2))
    print(f"\nWrote {output_root / 'detail_manifest.json'}")


if __name__ == "__main__":
    main()
