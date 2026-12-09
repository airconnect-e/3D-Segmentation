"""Transfer dense semantic labels to a trained Gaussian PLY.

The nearest prepared dense point supplies ``label`` and ``votes``. Background
Gaussians retain their learned spherical-harmonic color, while semantic
Gaussians receive stable class colors and zero view-dependent SH terms.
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
from datasets.colmap import Parser  # noqa: E402
from datasets.normalize import transform_points  # noqa: E402


C0 = 0.28209479177387814
PALETTE = np.asarray(
    [[0, 0, 0], [235, 65, 55], [70, 205, 105], [245, 165, 45]],
    dtype=np.uint8,
)
GAUSSIAN_NAMES = (
    ["x", "y", "z"]
    + [f"f_dc_{i}" for i in range(3)]
    + [f"f_rest_{i}" for i in range(45)]
    + ["opacity"]
    + [f"scale_{i}" for i in range(3)]
    + [f"rot_{i}" for i in range(4)]
)
GAUSSIAN_DTYPE = np.dtype([(name, "<f4") for name in GAUSSIAN_NAMES])
OUTPUT_DTYPE = np.dtype(
    GAUSSIAN_DTYPE.descr + [("label", "<u2"), ("votes", "<u2")]
)


def gaussian_layout(path: Path) -> tuple[int, int, bytes]:
    header = bytearray()
    with path.open("rb") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"Missing end_header in {path}")
            header.extend(line)
            if line.rstrip() == b"end_header":
                break
    lines = header.decode("ascii").splitlines()
    count_line = next(line for line in lines if line.startswith("element vertex "))
    count = int(count_line.rsplit(" ", 1)[1])
    actual_properties = [line.removeprefix("property float ") for line in lines if line.startswith("property float ")]
    if actual_properties != GAUSSIAN_NAMES:
        raise ValueError("Gaussian PLY properties do not match the expected gsplat layout")
    expected_size = len(header) + count * GAUSSIAN_DTYPE.itemsize
    if path.stat().st_size != expected_size:
        raise ValueError(f"Gaussian PLY size mismatch: expected {expected_size}, found {path.stat().st_size}")
    output_header = header.replace(
        b"end_header\n", b"property ushort label\nproperty ushort votes\nend_header\n"
    )
    return count, len(header), output_header


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gaussian-ply", type=Path, required=True)
    parser.add_argument("--dense-init-dir", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=250_000)
    parser.add_argument("--workers", type=int, default=-1)
    parser.add_argument(
        "--max-distance",
        type=float,
        default=0.0,
        help="Set labels beyond this normalized distance to background; 0 disables.",
    )
    args = parser.parse_args()
    if args.output.exists() or args.summary.exists():
        raise FileExistsError("Refusing to overwrite an existing output or summary")
    if args.chunk_size < 1:
        raise ValueError("--chunk-size must be positive")

    gaussian_count, gaussian_offset, output_header = gaussian_layout(args.gaussian_ply.resolve())
    gaussian = np.memmap(
        args.gaussian_ply.resolve(), mode="r", dtype=GAUSSIAN_DTYPE,
        offset=gaussian_offset, shape=(gaussian_count,),
    )
    dense_xyz = np.load(args.dense_init_dir / "xyz.npy", mmap_mode="r")
    dense_labels = np.load(args.dense_init_dir / "labels.npy", mmap_mode="r")
    dense_votes = np.load(args.dense_init_dir / "votes.npy", mmap_mode="r")
    if len(dense_xyz) != len(dense_labels) or len(dense_xyz) != len(dense_votes):
        raise ValueError("Dense initialization arrays have inconsistent lengths")

    scene_parser = Parser(
        data_dir=str(args.scene.resolve()), factor=1, normalize=True,
        test_every=8, load_exposure=False,
    )
    normalized_dense = transform_points(
        scene_parser.transform, np.asarray(dense_xyz)
    ).astype(np.float32)
    print(f"Building semantic KD-tree for {len(normalized_dense):,} dense points", flush=True)
    tree = cKDTree(normalized_dense, compact_nodes=True, balanced_tree=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    label_counts = np.zeros(max(4, int(dense_labels.max(initial=0)) + 1), dtype=np.int64)
    distance_samples: list[np.ndarray] = []
    with args.output.open("xb") as stream:
        stream.write(output_header)
        for start in range(0, gaussian_count, args.chunk_size):
            end = min(start + args.chunk_size, gaussian_count)
            query = np.column_stack(
                (gaussian["x"][start:end], gaussian["y"][start:end], gaussian["z"][start:end])
            )
            distances, nearest = tree.query(query, k=1, workers=args.workers)
            labels = np.asarray(dense_labels[nearest], dtype=np.uint16).copy()
            votes = np.asarray(dense_votes[nearest], dtype=np.uint16).copy()
            if args.max_distance > 0:
                too_far = distances > args.max_distance
                labels[too_far] = 0
                votes[too_far] = 0

            out = np.empty(end - start, dtype=OUTPUT_DTYPE)
            for name in GAUSSIAN_NAMES:
                out[name] = gaussian[name][start:end]
            semantic = (labels > 0) & (labels < len(PALETTE))
            if np.any(semantic):
                sh0 = (PALETTE[labels[semantic]].astype(np.float32) / 255.0 - 0.5) / C0
                for channel in range(3):
                    out[f"f_dc_{channel}"][semantic] = sh0[:, channel]
                for name in (f"f_rest_{i}" for i in range(45)):
                    out[name][semantic] = 0.0
            out["label"] = labels
            out["votes"] = votes
            out.tofile(stream)
            label_counts += np.bincount(labels, minlength=len(label_counts))
            stride = max(1, len(distances) // 10_000)
            distance_samples.append(np.asarray(distances[::stride], dtype=np.float32))
            print(f"labelled {end:,}/{gaussian_count:,} Gaussians", flush=True)

    sampled_distances = np.concatenate(distance_samples)
    payload = {
        "source_gaussian_ply": str(args.gaussian_ply.resolve()),
        "dense_init_dir": str(args.dense_init_dir.resolve()),
        "output": str(args.output.resolve()),
        "gaussians": gaussian_count,
        "label_counts": {str(i): int(value) for i, value in enumerate(label_counts)},
        "nearest_distance_normalized_p50": float(np.percentile(sampled_distances, 50)),
        "nearest_distance_normalized_p95": float(np.percentile(sampled_distances, 95)),
        "nearest_distance_normalized_p99": float(np.percentile(sampled_distances, 99)),
        "max_distance": args.max_distance,
        "colors": "learned RGB for background; fixed class palette for semantic Gaussians",
    }
    args.summary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
