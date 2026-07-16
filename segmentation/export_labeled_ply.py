"""Export a class-coloured binary PLY from labels in original point order."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ply_io import chunk_ranges, vertex_memmap


OUTPUT_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
    ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("label", "<u2"),
])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--palette", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-size", type=int, default=1_000_000)
    args = parser.parse_args()

    points, layout = vertex_memmap(args.input)
    labels = np.load(args.labels, mmap_mode="r")
    labels = np.asarray(labels).reshape(-1)
    if len(labels) != layout.vertex_count:
        raise ValueError(f"labels has {len(labels):,} items; PLY has {layout.vertex_count:,} vertices")
    if labels.min(initial=0) < 0 or labels.max(initial=0) > np.iinfo(np.uint16).max:
        raise ValueError("labels must be unsigned 16-bit class IDs")
    palette_raw = json.loads(args.palette.read_text(encoding="utf-8"))
    palette = {int(key): np.asarray(value, dtype=np.uint8) for key, value in palette_raw.items()}
    if any(color.shape != (3,) for color in palette.values()):
        raise ValueError("every palette entry must be [red, green, blue]")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    header = "\n".join([
        "ply", "format binary_little_endian 1.0", f"element vertex {layout.vertex_count}",
        "property float x", "property float y", "property float z",
        "property float nx", "property float ny", "property float nz",
        "property uchar red", "property uchar green", "property uchar blue", "property ushort label", "end_header", "",
    ]).encode("ascii")
    with args.output.open("wb") as handle:
        handle.write(header)
        for start, end in chunk_ranges(layout.vertex_count, args.chunk_size):
            out = np.empty(end - start, dtype=OUTPUT_DTYPE)
            for field in ("x", "y", "z", "nx", "ny", "nz"):
                out[field] = points[field][start:end]
            chunk_labels = labels[start:end].astype(np.uint16, copy=False)
            out["label"] = chunk_labels
            colors = np.full((end - start, 3), (255, 0, 255), dtype=np.uint8)
            for class_id, color in palette.items():
                colors[chunk_labels == class_id] = color
            out["red"], out["green"], out["blue"] = colors.T
            out.tofile(handle)
            print(f"exported {end:,}/{layout.vertex_count:,} points")


if __name__ == "__main__":
    main()
