"""Convert a gsplat Gaussian PLY into oriented RGB points for meshing.

The smallest Gaussian scale axis is treated as the surface normal. Normals are
oriented toward the nearest COLMAP camera, and normalized gsplat coordinates
are transformed back into the original COLMAP world coordinates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
GSPLAT_EXAMPLES = ROOT / "third_party" / "gsplat" / "examples"
sys.path.insert(0, str(GSPLAT_EXAMPLES))
sys.path.insert(0, str(ROOT / "segmentation"))
from datasets.colmap import Parser  # noqa: E402
from datasets.normalize import transform_points  # noqa: E402
from ply_io import VERTEX_DTYPE  # noqa: E402


C0 = 0.28209479177387814
PLY_TYPES = {
    "float": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1",
    "ushort": "<u2", "uint16": "<u2", "int": "<i4", "uint": "<u4",
}
REQUIRED = {
    "x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
    "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
}


def gaussian_memmap(path: Path) -> tuple[np.memmap, int]:
    header = bytearray()
    with path.open("rb") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError("Missing PLY end_header")
            header.extend(line)
            if line.rstrip() == b"end_header":
                break
    lines = header.decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in lines:
        raise ValueError("Only binary little-endian Gaussian PLY is supported")
    count = int(next(line for line in lines if line.startswith("element vertex ")).split()[-1])
    properties = []
    for line in lines:
        if not line.startswith("property ") or line.startswith("property list "):
            continue
        _, ply_type, name = line.split()
        if ply_type not in PLY_TYPES:
            raise ValueError(f"Unsupported PLY type: {ply_type}")
        properties.append((name, PLY_TYPES[ply_type]))
    names = {name for name, _ in properties}
    missing = sorted(REQUIRED - names)
    if missing:
        raise ValueError(f"Gaussian PLY is missing properties: {missing}")
    dtype = np.dtype(properties)
    expected = len(header) + count * dtype.itemsize
    if path.stat().st_size != expected:
        raise ValueError(f"PLY size mismatch: expected {expected:,}, found {path.stat().st_size:,}")
    return np.memmap(path, mode="r", dtype=dtype, offset=len(header), shape=(count,)), count


def quaternion_smallest_axis(records: np.ndarray) -> np.ndarray:
    q = np.column_stack([records[f"rot_{i}"] for i in range(4)]).astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q.T
    axes = np.empty((len(q), 3, 3), dtype=np.float64)
    # Columns of the local-to-world rotation matrix.
    axes[:, :, 0] = np.column_stack(
        (1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w))
    )
    axes[:, :, 1] = np.column_stack(
        (2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w))
    )
    axes[:, :, 2] = np.column_stack(
        (2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y))
    )
    log_scales = np.column_stack([records[f"scale_{i}"] for i in range(3)])
    smallest = np.argmin(log_scales, axis=1)
    return axes[np.arange(len(records)), :, smallest]


def output_header(count: int) -> bytes:
    return (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gaussian-ply", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--opacity-threshold", type=float, default=0.05)
    parser.add_argument("--max-points", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=250_000)
    args = parser.parse_args()
    if args.output.exists() or args.summary.exists():
        raise FileExistsError("Refusing to overwrite Gaussian extraction outputs")
    if not 0 <= args.opacity_threshold <= 1 or args.max_points < 0:
        raise ValueError("Invalid opacity threshold or point limit")

    records, input_count = gaussian_memmap(args.gaussian_ply.resolve())
    opacity = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(records["opacity"], dtype=np.float64), -80, 80)))
    valid = np.isfinite(opacity) & (opacity >= args.opacity_threshold)
    for field in ("x", "y", "z", "scale_0", "scale_1", "scale_2"):
        valid &= np.isfinite(records[field])
    indices = np.flatnonzero(valid)
    filtered_count = len(indices)
    if args.max_points and len(indices) > args.max_points:
        positions = np.linspace(0, len(indices) - 1, args.max_points, dtype=np.int64)
        indices = indices[positions]

    scene_parser = Parser(
        data_dir=str(args.scene.resolve()), factor=1, normalize=True,
        test_every=8, load_exposure=False,
    )
    inverse_transform = np.linalg.inv(scene_parser.transform)
    cameras_normalized = np.asarray(scene_parser.camtoworlds[:, :3, 3], dtype=np.float64)
    camera_tree = cKDTree(cameras_normalized)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(output_header(len(indices)))
        for start in range(0, len(indices), args.chunk_size):
            chosen = indices[start:start + args.chunk_size]
            chunk = records[chosen]
            means_normalized = np.column_stack((chunk["x"], chunk["y"], chunk["z"])).astype(np.float64)
            normals_normalized = quaternion_smallest_axis(chunk)
            _, camera_ids = camera_tree.query(means_normalized, k=1, workers=-1)
            view = cameras_normalized[camera_ids] - means_normalized
            flip = np.einsum("ij,ij->i", normals_normalized, view) < 0
            normals_normalized[flip] *= -1

            means = transform_points(inverse_transform, means_normalized)
            normals = normals_normalized @ inverse_transform[:3, :3].T
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            colors = 0.5 + C0 * np.column_stack(
                (chunk["f_dc_0"], chunk["f_dc_1"], chunk["f_dc_2"])
            )
            colors = np.clip(np.rint(colors * 255), 0, 255).astype(np.uint8)

            output = np.empty(len(chunk), dtype=VERTEX_DTYPE)
            for axis, name in enumerate(("x", "y", "z")):
                output[name] = means[:, axis]
            for axis, name in enumerate(("nx", "ny", "nz")):
                output[name] = normals[:, axis]
            for axis, name in enumerate(("red", "green", "blue")):
                output[name] = colors[:, axis]
            output.tofile(stream)
            print(f"Extracted {min(start + args.chunk_size, len(indices)):,}/{len(indices):,}", flush=True)

    payload = {
        "source_gaussian_ply": str(args.gaussian_ply.resolve()),
        "scene": str(args.scene.resolve()),
        "output": str(args.output.resolve()),
        "input_gaussians": input_count,
        "opacity_threshold": args.opacity_threshold,
        "after_opacity_filter": filtered_count,
        "output_oriented_points": len(indices),
        "normal_method": "smallest Gaussian scale axis, oriented to nearest COLMAP camera",
        "coordinates": "inverse-normalized to original COLMAP world coordinates",
        "color": "zero-degree spherical harmonic (view-independent RGB)",
    }
    args.summary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
