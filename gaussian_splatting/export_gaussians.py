"""Crop a trained Gaussian PLY like the mesh and move it into the mesh's export frame.

simple_trainer.py trains in gsplat's normalised world space: recentred,
rescaled and rotated onto the principal axes of the sparse points, so "up"
points nowhere in particular and the splat cannot be laid over the textured
mesh. This maps every Gaussian back to COLMAP coordinates with the parser's
own transform and then, optionally:

  --crop-json     keeps the Gaussians inside prepare_object_mesh.py's cylinder
                  and footprint, the same crop the mesh got;
  --bake-summary  applies bake_photo_atlas.py's export transform, so the splat
                  sits Y-up with the ground at y=0 exactly over model.glb.

Moving a Gaussian means more than moving its centre: the similarity's scale
is added to the log-scales, its rotation is composed into each quaternion,
and the view-dependent colour is rotated band by band. The SH rotation is
solved by least squares on gsplat's own basis, so it matches the renderer.

    python -I gaussian_splatting/export_gaussians.py --ply runs/box_cabinets_gs/ply/point_cloud_29999.ply \
        --scene data/box_capture/gs_scene --crop-json data/box_capture/mesh/object_cloud.json \
        --bake-summary data/box_capture/asset_16384/bake_summary.json --output object_gs.ply
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "asset_pipeline"))

from prepare_object_mesh import cylinder, horizontal_axes, inside_polygon  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ply", type=Path, required=True, help="Gaussian PLY from simple_trainer.py.")
    parser.add_argument("--scene", type=Path, required=True, help="The scene it was trained on.")
    parser.add_argument("--crop-json", type=Path, default=None,
                        help="prepare_object_mesh.py summary (focus, up, radius, below, above, footprint).")
    parser.add_argument("--bake-summary", type=Path, default=None,
                        help="bake_summary.json whose export_transform_from_colmap to apply; "
                             "without it the output stays in COLMAP coordinates.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gsplat-examples", type=Path, default=ROOT / "third_party" / "gsplat" / "examples")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    return args


def read_ply(path: Path) -> tuple[list[str], np.ndarray]:
    """Header lines and the vertex records of a binary little-endian all-float PLY."""
    with path.open("rb") as handle:
        header = []
        while True:
            line = handle.readline().decode("ascii").rstrip("\n")
            header.append(line)
            if line == "end_header":
                break
        if "format binary_little_endian 1.0" not in header:
            raise ValueError(f"{path}: expected binary_little_endian")
        properties = [line.split() for line in header if line.startswith("property")]
        if any(kind != "float" for _, kind, _ in properties):
            raise ValueError(f"{path}: expected only float properties")
        data = np.fromfile(handle, dtype=np.dtype([(name, "<f4") for _, _, name in properties]))
    return header, data


def sh_rotation(rotation: np.ndarray, bases: int) -> np.ndarray:
    """(bases-1, bases-1) matrix taking SH coefficients 1.. to a frame rotated by ``rotation``.

    Colour along world direction d is sum_k c_k Y_k(d). After x' = R x it must
    read the same along d' = R d, so sum_k c'_k Y_k(d') = sum_k c_k Y_k(R^T d').
    Band 0 is invariant and left out.
    """
    from gsplat.cuda._torch_impl import _eval_sh_bases_fast

    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(4096, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    new = _eval_sh_bases_fast(bases, torch.as_tensor(dirs)).numpy()[:, 1:]
    old = _eval_sh_bases_fast(bases, torch.as_tensor(dirs @ rotation)).numpy()[:, 1:]
    matrix, *_ = np.linalg.lstsq(new, old, rcond=None)
    if np.abs(new @ matrix - old).max() > 1e-6:
        raise RuntimeError("SH rotation did not fit; unexpected basis")
    return matrix


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.gsplat_examples))
    from datasets.colmap import Parser  # gsplat example code, not a package

    header, data = read_ply(args.ply)
    names = data.dtype.names
    normalised = np.linalg.inv(Parser(data_dir=str(args.scene), factor=1, normalize=True).transform)
    xyz = np.stack((data["x"], data["y"], data["z"]), axis=1).astype(np.float64)
    colmap = xyz @ normalised[:3, :3].T + normalised[:3, 3]

    keep = np.ones(len(data), dtype=bool)
    if args.crop_json is not None:
        crop = json.loads(args.crop_json.read_text(encoding="utf-8"))
        focus, up = np.array(crop["focus_colmap"]), np.array(crop["up_colmap"])
        height, radial = cylinder(colmap, focus, up)
        if crop["radius"]:
            keep &= radial <= crop["radius"]
        if crop.get("below") is not None:
            keep &= height >= -crop["below"]
        if crop.get("above") is not None:
            keep &= height <= crop["above"]
        footprint = np.array(crop.get("footprint") or [], dtype=np.float64).reshape(-1, 2)
        if len(footprint):
            axis_a, axis_b = horizontal_axes(up)
            keep &= inside_polygon((colmap - focus) @ np.stack((axis_a, axis_b), axis=1), footprint)

    to_out = normalised
    if args.bake_summary is not None:
        export = np.array(json.loads(args.bake_summary.read_text(encoding="utf-8"))
                          ["export_transform_from_colmap"])
        to_out = export @ normalised
    scale = float(np.cbrt(np.linalg.det(to_out[:3, :3])))
    rotation = to_out[:3, :3] / scale
    if np.abs(rotation @ rotation.T - np.eye(3)).max() > 1e-6:
        raise RuntimeError("Transform is not a similarity")

    out = data[keep].copy()
    moved = xyz[keep] @ to_out[:3, :3].T + to_out[:3, 3]
    for axis, name in enumerate("xyz"):
        out[name] = moved[:, axis]
    for axis in range(3):
        out[f"scale_{axis}"] += np.float32(np.log(scale))
    # gsplat quaternions are (w, x, y, z); scipy's are (x, y, z, w).
    quats = np.stack([out[f"rot_{i}"] for i in range(4)], axis=1).astype(np.float64)
    norms = np.linalg.norm(quats, axis=1, keepdims=True)
    turned = Rotation.from_matrix(rotation) * Rotation.from_quat(quats[:, [1, 2, 3, 0]] / norms)
    quats = turned.as_quat()[:, [3, 0, 1, 2]] * norms
    for i in range(4):
        out[f"rot_{i}"] = quats[:, i]
    rest = sorted((n for n in names if n.startswith("f_rest_")), key=lambda n: int(n.split("_")[-1]))
    if rest:
        per_channel = len(rest) // 3
        matrix = sh_rotation(rotation, per_channel + 1)
        # Stored channel-major: f_rest_{c * K + k}.
        coeffs = np.stack([out[n] for n in rest], axis=1).reshape(-1, 3, per_channel)
        coeffs = np.einsum("ck,nik->nic", matrix, coeffs)
        for i, name in enumerate(rest):
            out[name] = coeffs.reshape(len(out), -1)[:, i]

    header = [f"element vertex {len(out)}" if line.startswith("element vertex") else line
              for line in header]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        handle.write(("\n".join(header) + "\n").encode("ascii"))
        out.tofile(handle)
    frame = "export frame (Y-up, ground y=0)" if args.bake_summary is not None else "COLMAP frame"
    print(f"Wrote {len(out):,} of {len(data):,} Gaussians in the {frame}: {args.output}", flush=True)


if __name__ == "__main__":
    main()
