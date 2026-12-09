"""Crop a COLMAP Poisson triangle mesh to an X/Z tile core by face centroid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from export_labeled_mesh_obj import TRIANGLE_DTYPE, VERTEX_DTYPE, read_mesh_layout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--xmin", type=float, required=True)
    parser.add_argument("--xmax", type=float, required=True)
    parser.add_argument("--zmin", type=float, required=True)
    parser.add_argument("--zmax", type=float, required=True)
    parser.add_argument("--include-max-x", action="store_true")
    parser.add_argument("--include-max-z", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=500_000)
    args = parser.parse_args()
    if args.output.exists() or args.summary.exists():
        raise FileExistsError("Refusing to overwrite crop outputs")

    vertex_count, face_count, header_bytes, _ = read_mesh_layout(args.input.resolve())
    vertices = np.memmap(
        args.input.resolve(), mode="r", dtype=VERTEX_DTYPE,
        offset=header_bytes, shape=(vertex_count,),
    )
    faces = np.memmap(
        args.input.resolve(), mode="r", dtype=TRIANGLE_DTYPE,
        offset=header_bytes + vertex_count * VERTEX_DTYPE.itemsize,
        shape=(face_count,),
    )
    keep = np.zeros(face_count, dtype=np.bool_)
    used = np.zeros(vertex_count, dtype=np.bool_)
    for start in range(0, face_count, args.chunk_size):
        end = min(start + args.chunk_size, face_count)
        ids = np.column_stack(
            (faces["v0"][start:end], faces["v1"][start:end], faces["v2"][start:end])
        )
        cx = (
            vertices["x"][ids[:, 0]] + vertices["x"][ids[:, 1]] + vertices["x"][ids[:, 2]]
        ) / 3.0
        cz = (
            vertices["z"][ids[:, 0]] + vertices["z"][ids[:, 1]] + vertices["z"][ids[:, 2]]
        ) / 3.0
        x_ok = (cx >= args.xmin) & ((cx <= args.xmax) if args.include_max_x else (cx < args.xmax))
        z_ok = (cz >= args.zmin) & ((cz <= args.zmax) if args.include_max_z else (cz < args.zmax))
        local_keep = x_ok & z_ok
        keep[start:end] = local_keep
        if np.any(local_keep):
            used[ids[local_keep].reshape(-1)] = True

    kept_vertices = int(np.count_nonzero(used))
    kept_faces = int(np.count_nonzero(keep))
    mapping = np.full(vertex_count, -1, dtype=np.int32)
    mapping[used] = np.arange(kept_vertices, dtype=np.int32)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {kept_vertices}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float value\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {kept_faces}\n"
        "property list int int vertex_indices\nend_header\n"
    ).encode("ascii")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(header)
        for start in range(0, vertex_count, args.chunk_size):
            end = min(start + args.chunk_size, vertex_count)
            np.asarray(vertices[start:end][used[start:end]], dtype=VERTEX_DTYPE).tofile(stream)
        for start in range(0, face_count, args.chunk_size):
            end = min(start + args.chunk_size, face_count)
            selected = faces[start:end][keep[start:end]].copy()
            if len(selected):
                selected["v0"] = mapping[selected["v0"]]
                selected["v1"] = mapping[selected["v1"]]
                selected["v2"] = mapping[selected["v2"]]
                selected.tofile(stream)

    payload = {
        "input": str(args.input.resolve()),
        "output": str(args.output.resolve()),
        "input_vertices": vertex_count,
        "input_triangles": face_count,
        "vertices": kept_vertices,
        "triangles": kept_faces,
        "core_xz": [args.xmin, args.xmax, args.zmin, args.zmax],
    }
    args.summary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
