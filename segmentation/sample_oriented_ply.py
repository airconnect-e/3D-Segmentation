"""Deterministically subsample a COLMAP oriented RGB point cloud."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ply_io import VERTEX_DTYPE, chunk_ranges, vertex_memmap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=1_000_000)
    args = parser.parse_args()
    if args.stride < 1 or args.chunk_size < 1:
        raise ValueError("--stride and --chunk-size must be positive")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    vertices, layout = vertex_memmap(args.source.resolve())
    output_count = (layout.vertex_count + args.stride - 1) // args.stride
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {output_count}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.output.open("xb") as stream:
        stream.write(header)
        for start, end in chunk_ranges(layout.vertex_count, args.chunk_size):
            first = start + (-start % args.stride)
            if first < end:
                chunk = np.asarray(vertices[first:end:args.stride], dtype=VERTEX_DTYPE)
                chunk.tofile(stream)
                written += len(chunk)
            print(f"Sampled through {end:,}/{layout.vertex_count:,} source points", flush=True)
    if written != output_count:
        raise RuntimeError(f"Expected {output_count:,} points, wrote {written:,}")
    print(f"Wrote {written:,} oriented RGB points to {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
