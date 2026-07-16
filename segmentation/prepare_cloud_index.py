"""Create a disk-backed spatial tile index for a large fused COLMAP PLY."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from point_sources import open_point_source


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "--ply", dest="input", required=True, type=Path,
                        help="Binary PLY, LAS, LAZ, or COPC LAZ point cloud")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--tile-size", type=float, default=0.5,
                        help="Cubic tile size in the COLMAP coordinate units (default: 0.5)")
    parser.add_argument("--chunk-size", type=int, default=1_000_000)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.tile_size <= 0 or args.chunk_size <= 0:
        raise ValueError("tile-size and chunk-size must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    index_path = args.output_dir / "point_tiles.u32"
    manifest_path = args.output_dir / "cloud_manifest.json"
    if (index_path.exists() or manifest_path.exists()) and not args.force:
        raise FileExistsError(f"{args.output_dir} already contains an index; use --force to replace it")

    source = open_point_source(args.input)
    bounds_min = np.full(3, np.inf, dtype=np.float64)
    bounds_max = np.full(3, -np.inf, dtype=np.float64)
    chunks = []
    for chunk_id, chunk in enumerate(source.iter_chunks(args.chunk_size)):
        xyz = chunk.xyz
        bounds_min = np.minimum(bounds_min, xyz.min(axis=0))
        bounds_max = np.maximum(bounds_max, xyz.max(axis=0))
        chunks.append({
            "id": chunk_id,
            "point_start": chunk.start,
            "point_count": len(xyz),
            "bounds_min": xyz.min(axis=0).astype(float).tolist(),
            "bounds_max": xyz.max(axis=0).astype(float).tolist(),
        })

    tile_shape = np.maximum(1, np.ceil((bounds_max - bounds_min) / args.tile_size).astype(np.int64))
    tile_count = int(np.prod(tile_shape))
    if tile_count >= 2**32:
        raise ValueError("tile grid exceeds uint32 capacity; use a larger --tile-size")

    tile_ids = np.memmap(index_path, dtype="<u4", mode="w+", shape=(source.point_count,))
    for chunk in source.iter_chunks(args.chunk_size):
        xyz = chunk.xyz
        ijk = np.floor((xyz - bounds_min) / args.tile_size).astype(np.int64)
        ijk = np.clip(ijk, 0, tile_shape - 1)
        ids = (ijk[:, 0] * tile_shape[1] + ijk[:, 1]) * tile_shape[2] + ijk[:, 2]
        end = chunk.start + len(xyz)
        tile_ids[chunk.start:end] = ids.astype(np.uint32, copy=False)
        print(f"indexed {end:,}/{source.point_count:,} points")
    tile_ids.flush()

    manifest = {
        "source_cloud": str(args.input.resolve()),
        "point_count": source.point_count,
        "point_id_dtype": "uint64",
        "tile_size": args.tile_size,
        "bounds_min": bounds_min.tolist(),
        "bounds_max": bounds_max.tolist(),
        "tile_shape_xyz": tile_shape.tolist(),
        "tile_count": tile_count,
        "tile_index": index_path.name,
        "tile_index_dtype": "uint32",
        "chunks": chunks,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
