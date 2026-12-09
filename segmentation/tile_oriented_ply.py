"""Split a full COLMAP oriented point cloud into overlapping ground-plane tiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ply_io import VERTEX_DTYPE, chunk_ranges, vertex_memmap


def ply_header(count: int) -> bytes:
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
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--grid-x", type=int, default=4)
    parser.add_argument("--grid-z", type=int, default=4)
    parser.add_argument(
        "--overlap", type=float, default=0.08,
        help="Overlap on each side as a fraction of one tile width.",
    )
    parser.add_argument("--chunk-size", type=int, default=1_000_000)
    args = parser.parse_args()
    if args.grid_x < 1 or args.grid_z < 1 or args.chunk_size < 1:
        raise ValueError("Grid sizes and chunk size must be positive")
    if not 0 <= args.overlap < 0.5:
        raise ValueError("--overlap must be in [0, 0.5)")

    source, layout = vertex_memmap(args.source.resolve())
    mins = np.full(3, np.inf, dtype=np.float64)
    maxs = np.full(3, -np.inf, dtype=np.float64)
    for start, end in chunk_ranges(layout.vertex_count, args.chunk_size):
        for axis, field in enumerate(("x", "y", "z")):
            values = source[field][start:end]
            mins[axis] = min(mins[axis], float(values.min()))
            maxs[axis] = max(maxs[axis], float(values.max()))

    x_edges = np.linspace(mins[0], maxs[0], args.grid_x + 1)
    z_edges = np.linspace(mins[2], maxs[2], args.grid_z + 1)
    x_margin = (x_edges[1] - x_edges[0]) * args.overlap
    z_margin = (z_edges[1] - z_edges[0]) * args.overlap
    tiles: list[dict] = []
    for iz in range(args.grid_z):
        for ix in range(args.grid_x):
            core = [x_edges[ix], x_edges[ix + 1], z_edges[iz], z_edges[iz + 1]]
            expanded = [
                max(mins[0], core[0] - x_margin),
                min(maxs[0], core[1] + x_margin),
                max(mins[2], core[2] - z_margin),
                min(maxs[2], core[3] + z_margin),
            ]
            tiles.append(
                {
                    "id": f"z{iz:02d}_x{ix:02d}",
                    "ix": ix,
                    "iz": iz,
                    "core": [float(v) for v in core],
                    "expanded": [float(v) for v in expanded],
                    "include_max_x": ix == args.grid_x - 1,
                    "include_max_z": iz == args.grid_z - 1,
                    "point_count": 0,
                }
            )

    print(f"Counting points for {len(tiles)} overlapping tiles", flush=True)
    for start, end in chunk_ranges(layout.vertex_count, args.chunk_size):
        x = np.asarray(source["x"][start:end])
        z = np.asarray(source["z"][start:end])
        for tile in tiles:
            xmin, xmax, zmin, zmax = tile["expanded"]
            tile["point_count"] += int(
                np.count_nonzero((x >= xmin) & (x <= xmax) & (z >= zmin) & (z <= zmax))
            )
        print(f"Counted through {end:,}/{layout.vertex_count:,}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output_dir / "tiles.json"
    if metadata_path.exists() or any(args.output_dir.glob("tile_*_points.ply*")):
        raise FileExistsError("Tile outputs already exist; refusing to overwrite")

    handles: dict[str, object] = {}
    partial_paths: dict[str, Path] = {}
    try:
        for tile in tiles:
            if tile["point_count"] == 0:
                continue
            final_path = args.output_dir / f"tile_{tile['id']}_points.ply"
            partial_path = final_path.with_suffix(".ply.part")
            handle = partial_path.open("xb")
            handle.write(ply_header(tile["point_count"]))
            handles[tile["id"]] = handle
            partial_paths[tile["id"]] = partial_path
            tile["point_cloud"] = final_path.name

        written = {tile_id: 0 for tile_id in handles}
        for start, end in chunk_ranges(layout.vertex_count, args.chunk_size):
            chunk = source[start:end]
            x = np.asarray(chunk["x"])
            z = np.asarray(chunk["z"])
            for tile in tiles:
                handle = handles.get(tile["id"])
                if handle is None:
                    continue
                xmin, xmax, zmin, zmax = tile["expanded"]
                mask = (x >= xmin) & (x <= xmax) & (z >= zmin) & (z <= zmax)
                selected = np.asarray(chunk[mask], dtype=VERTEX_DTYPE)
                selected.tofile(handle)
                written[tile["id"]] += len(selected)
            print(f"Wrote through {end:,}/{layout.vertex_count:,}", flush=True)
    finally:
        for handle in handles.values():
            handle.close()

    for tile in tiles:
        if tile["point_count"] == 0:
            continue
        if written[tile["id"]] != tile["point_count"]:
            raise RuntimeError(
                f"{tile['id']}: counted {tile['point_count']:,}, wrote {written[tile['id']]:,}"
            )
        partial = partial_paths[tile["id"]]
        partial.replace(args.output_dir / tile["point_cloud"])

    payload = {
        "source": str(args.source.resolve()),
        "source_points": layout.vertex_count,
        "grid_x": args.grid_x,
        "grid_z": args.grid_z,
        "overlap_fraction": args.overlap,
        "ground_axes": ["x", "z"],
        "bbox_xyz": {"min": mins.tolist(), "max": maxs.tolist()},
        "tiles": tiles,
    }
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
