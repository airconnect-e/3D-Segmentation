"""Fuse class-ID image masks onto COLMAP sparse points using exact SfM tracks.

The result is deliberately a *sparse* labelled cloud.  Unlike a fused dense
PLY, COLMAP's ``points3D.bin`` records which pixel in which image observed
every point, so no approximate visibility or source-camera claim is needed.
"""

from __future__ import annotations

import argparse
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def unpack(handle, fmt: str):
    size = struct.calcsize("<" + fmt)
    raw = handle.read(size)
    if len(raw) != size:
        raise EOFError("Unexpected end of a COLMAP binary file")
    return struct.unpack("<" + fmt, raw)


def read_images(path: Path) -> dict[int, tuple[str, np.ndarray, np.ndarray]]:
    """Return image id -> (filename, 2D x/y coordinates, sparse point IDs)."""
    result = {}
    with path.open("rb") as handle:
        for _ in range(unpack(handle, "Q")[0]):
            image_id, *unused = unpack(handle, "idddddddi")
            del unused
            name = bytearray()
            while (char := handle.read(1)) != b"\0":
                if not char:
                    raise EOFError("Unexpected end while reading COLMAP image name")
                name.extend(char)
            count = unpack(handle, "Q")[0]
            values = np.frombuffer(handle.read(count * 24), dtype=np.dtype([
                ("x", "<f8"), ("y", "<f8"), ("point_id", "<i8")
            ]), count=count)
            result[image_id] = (name.decode("utf-8"), values["x"], values["y"], values["point_id"])
    return result


def read_points(path: Path):
    """Yield point id, XYZ, RGB, and the image IDs in its exact observation track."""
    with path.open("rb") as handle:
        for _ in range(unpack(handle, "Q")[0]):
            point_id, x, y, z, red, green, blue, _error, track_length = unpack(handle, "QdddBBBdQ")
            track = np.frombuffer(handle.read(track_length * 8), dtype=np.dtype([
                ("image_id", "<i4"), ("point2d_idx", "<i4")
            ]), count=track_length)
            yield point_id, (x, y, z), (red, green, blue), track["image_id"]


def majority(votes: Counter[int]) -> tuple[int, int]:
    # Deterministic tie-break: choose the lower class ID.
    label, count = min(votes.items(), key=lambda item: (-item[1], item[0]))
    return label, count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="COLMAP sparse/0 directory")
    parser.add_argument("--masks", required=True, type=Path, help="Class-ID PNG masks named after source-image stems")
    parser.add_argument("--output", required=True, type=Path, help="Output labelled sparse PLY")
    parser.add_argument("--mask-extension", default=".png")
    parser.add_argument("--include-background", action="store_true", help="Let class 0 participate in voting")
    parser.add_argument("--min-votes", type=int, default=1)
    parser.add_argument("--summary", type=Path, help="Optional JSON fusion statistics")
    args = parser.parse_args()
    if args.min_votes < 1:
        raise ValueError("--min-votes must be positive")

    images = read_images(args.model / "images.bin")
    observations: dict[int, list[tuple[int, int]]] = defaultdict(list)
    missing_masks = []
    for name, xs, ys, point_ids in images.values():
        mask_path = args.masks / f"{Path(name).stem}{args.mask_extension}"
        if not mask_path.exists():
            missing_masks.append(mask_path.name)
            continue
        with Image.open(mask_path) as mask_image:
            mask = np.asarray(mask_image)
        if mask.ndim != 2:
            raise ValueError(f"{mask_path} must be a grayscale class-ID image")
        xi = np.rint(xs).astype(np.int64)
        yi = np.rint(ys).astype(np.int64)
        valid = (point_ids >= 0) & (xi >= 0) & (yi >= 0) & (xi < mask.shape[1]) & (yi < mask.shape[0])
        for point_id, label in zip(point_ids[valid], mask[yi[valid], xi[valid]], strict=True):
            label = int(label)
            if label or args.include_background:
                observations[int(point_id)].append((label, 1))

    if missing_masks:
        raise FileNotFoundError(f"Missing {len(missing_masks)} masks (first: {', '.join(missing_masks[:5])})")

    rows = []
    label_counts: Counter[int] = Counter()
    for point_id, xyz, rgb, _track_images in read_points(args.model / "points3D.bin"):
        votes = Counter(label for label, weight in observations.get(point_id, []) for _ in range(weight))
        if not votes:
            label, confidence = 0, 0
        else:
            label, confidence = majority(votes)
            if confidence < args.min_votes:
                label = 0
        rows.append((*xyz, *rgb, label, confidence))
        label_counts[label] += 1

    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ("label", "<u2"), ("votes", "<u2"),
    ])
    output = np.asarray(rows, dtype=dtype)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    header = ("ply\nformat binary_little_endian 1.0\n" f"element vertex {len(output)}\n"
              "property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
              "property ushort label\nproperty ushort votes\nend_header\n").encode("ascii")
    with args.output.open("wb") as handle:
        handle.write(header)
        output.tofile(handle)
    stats = {"points": len(output), "label_counts": dict(sorted(label_counts.items())), "images": len(images)}
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Wrote {args.output} ({len(output):,} sparse points)")


if __name__ == "__main__":
    main()
