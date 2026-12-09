"""Transfer dense labels to a COLMAP triangle mesh and export a colored OBJ.

The input is the binary little-endian PLY emitted by COLMAP's Poisson mesher.
Background vertices retain their reconstructed RGB color. Semantic vertices use
the project's fixed crack/joint/patching palette. The labeled PLY preserves the
triangle faces and adds ``label`` and ``votes`` vertex properties; the OBJ uses
the widely-supported per-vertex RGB extension.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


VERTEX_DTYPE = np.dtype(
    [
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("value", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ]
)
LABELED_VERTEX_DTYPE = np.dtype(
    VERTEX_DTYPE.descr + [("label", "<u2"), ("votes", "<u2")]
)
TRIANGLE_DTYPE = np.dtype(
    [("count", "<i4"), ("v0", "<i4"), ("v1", "<i4"), ("v2", "<i4")]
)
PALETTE = np.asarray(
    [[0, 0, 0], [235, 65, 55], [70, 205, 105], [245, 165, 45]],
    dtype=np.uint8,
)
CLASS_NAMES = ["background", "crack", "joint", "patching"]


def read_mesh_layout(path: Path) -> tuple[int, int, int, bytes]:
    header = bytearray()
    with path.open("rb") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"{path} has no end_header marker")
            header.extend(line)
            if line.rstrip() == b"end_header":
                break
            if len(header) > 1024 * 1024:
                raise ValueError("Unexpectedly large PLY header")

    lines = header.decode("ascii", errors="strict").splitlines()
    required = [
        "format binary_little_endian 1.0",
        "property float x", "property float y", "property float z",
        "property float value",
        "property uchar red", "property uchar green", "property uchar blue",
        "property list int int vertex_indices",
    ]
    missing = [item for item in required if item not in lines]
    if missing:
        raise ValueError(f"Unsupported mesh PLY layout; missing: {missing}")
    vertex_line = next(line for line in lines if line.startswith("element vertex "))
    face_line = next(line for line in lines if line.startswith("element face "))
    vertex_count = int(vertex_line.rsplit(" ", 1)[1])
    face_count = int(face_line.rsplit(" ", 1)[1])
    vertex_bytes = vertex_count * VERTEX_DTYPE.itemsize
    face_bytes = face_count * TRIANGLE_DTYPE.itemsize
    expected_size = len(header) + vertex_bytes + face_bytes
    if path.stat().st_size != expected_size:
        raise ValueError(
            "Only triangle-only COLMAP PLY meshes are supported: "
            f"expected {expected_size:,} bytes, found {path.stat().st_size:,}"
        )
    faces = np.memmap(
        path, mode="r", dtype=TRIANGLE_DTYPE,
        offset=len(header) + vertex_bytes, shape=(face_count,),
    )
    if face_count and np.any(faces["count"] != 3):
        raise ValueError("Mesh contains non-triangle faces")
    return vertex_count, face_count, len(header), bytes(header)


def labeled_header(header: bytes) -> bytes:
    marker = b"element face "
    position = header.find(marker)
    if position < 0:
        raise ValueError("PLY header has no face element")
    properties = b"property ushort label\nproperty ushort votes\n"
    return header[:position] + properties + header[position:]


def transfer_labels(
    mesh_path: Path,
    dense_init_dir: Path,
    output_path: Path,
    summary_path: Path,
    chunk_size: int,
    workers: int,
) -> dict:
    vertex_count, face_count, header_bytes, header = read_mesh_layout(mesh_path)
    vertices = np.memmap(
        mesh_path, mode="r", dtype=VERTEX_DTYPE,
        offset=header_bytes, shape=(vertex_count,),
    )
    dense_xyz = np.load(dense_init_dir / "xyz.npy", mmap_mode="r")
    dense_labels = np.load(dense_init_dir / "labels.npy", mmap_mode="r")
    dense_votes = np.load(dense_init_dir / "votes.npy", mmap_mode="r")
    if not (len(dense_xyz) == len(dense_labels) == len(dense_votes)):
        raise ValueError("Dense initialization arrays have inconsistent lengths")

    print(f"Building KD-tree from {len(dense_xyz):,} labeled dense points", flush=True)
    tree = cKDTree(
        np.asarray(dense_xyz, dtype=np.float32),
        compact_nodes=True,
        balanced_tree=True,
    )
    counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)
    distance_samples: list[np.ndarray] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite {output_path}")

    out_header = labeled_header(header)
    with output_path.open("xb") as output:
        output.write(out_header)
        for start in range(0, vertex_count, chunk_size):
            end = min(start + chunk_size, vertex_count)
            query = np.column_stack(
                (vertices["x"][start:end], vertices["y"][start:end], vertices["z"][start:end])
            )
            distances, nearest = tree.query(query, k=1, workers=workers)
            labels = np.asarray(dense_labels[nearest], dtype=np.uint16)
            votes = np.asarray(dense_votes[nearest], dtype=np.uint16)
            if labels.max(initial=0) >= len(PALETTE):
                raise ValueError("Dense labels contain an unknown class")

            out = np.empty(end - start, dtype=LABELED_VERTEX_DTYPE)
            for name in VERTEX_DTYPE.names:
                out[name] = vertices[name][start:end]
            semantic = labels > 0
            if np.any(semantic):
                colors = PALETTE[labels[semantic]]
                out["red"][semantic] = colors[:, 0]
                out["green"][semantic] = colors[:, 1]
                out["blue"][semantic] = colors[:, 2]
            out["label"] = labels
            out["votes"] = votes
            out.tofile(output)
            counts += np.bincount(labels, minlength=len(counts))[:len(counts)]
            stride = max(1, len(distances) // 10_000)
            distance_samples.append(np.asarray(distances[::stride], dtype=np.float32))
            print(f"Labeled {end:,}/{vertex_count:,} mesh vertices", flush=True)

        face_offset = header_bytes + vertex_count * VERTEX_DTYPE.itemsize
        with mesh_path.open("rb") as source:
            source.seek(face_offset)
            shutil.copyfileobj(source, output, length=16 * 1024 * 1024)

    sampled = np.concatenate(distance_samples) if distance_samples else np.zeros(1)
    payload = {
        "source_mesh": str(mesh_path.resolve()),
        "output_labeled_mesh": str(output_path.resolve()),
        "vertices": vertex_count,
        "triangles": face_count,
        "label_counts": {
            CLASS_NAMES[index]: int(value) for index, value in enumerate(counts)
        },
        "nearest_distance_p50": float(np.percentile(sampled, 50)),
        "nearest_distance_p95": float(np.percentile(sampled, 95)),
        "nearest_distance_p99": float(np.percentile(sampled, 99)),
        "colors": "original RGB for background; fixed palette for semantic classes",
    }
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def export_obj(labeled_ply: Path, obj_path: Path, chunk_size: int) -> None:
    vertex_count, face_count, header_bytes, _ = read_labeled_mesh_layout(labeled_ply)
    vertices = np.memmap(
        labeled_ply, mode="r", dtype=LABELED_VERTEX_DTYPE,
        offset=header_bytes, shape=(vertex_count,),
    )
    face_offset = header_bytes + vertex_count * LABELED_VERTEX_DTYPE.itemsize
    faces = np.memmap(
        labeled_ply, mode="r", dtype=TRIANGLE_DTYPE,
        offset=face_offset, shape=(face_count,),
    )
    mtl_path = obj_path.with_suffix(".mtl")
    if obj_path.exists() or mtl_path.exists():
        raise FileExistsError("Refusing to overwrite an existing OBJ or MTL")
    mtl_path.write_text(
        "newmtl vertex_color\nKa 0 0 0\nKd 1 1 1\nKs 0 0 0\nillum 1\n",
        encoding="ascii",
    )
    with obj_path.open("x", encoding="ascii", newline="\n") as output:
        output.write(f"mtllib {mtl_path.name}\n")
        output.write("# Per-vertex RGB: background is original color; semantic areas use class colors.\n")
        for start in range(0, vertex_count, chunk_size):
            end = min(start + chunk_size, vertex_count)
            values = np.column_stack(
                [
                    vertices["x"][start:end], vertices["y"][start:end], vertices["z"][start:end],
                    vertices["red"][start:end].astype(np.float32) / 255.0,
                    vertices["green"][start:end].astype(np.float32) / 255.0,
                    vertices["blue"][start:end].astype(np.float32) / 255.0,
                ]
            )
            np.savetxt(output, values, fmt="v %.6f %.6f %.6f %.6f %.6f %.6f")
            print(f"OBJ vertices {end:,}/{vertex_count:,}", flush=True)
        output.write("usemtl vertex_color\n")
        for start in range(0, face_count, chunk_size):
            end = min(start + chunk_size, face_count)
            indices = np.column_stack(
                [faces["v0"][start:end], faces["v1"][start:end], faces["v2"][start:end]]
            ).astype(np.int64)
            indices += 1
            np.savetxt(output, indices, fmt="f %d %d %d")
            print(f"OBJ triangles {end:,}/{face_count:,}", flush=True)


def read_labeled_mesh_layout(path: Path) -> tuple[int, int, int, bytes]:
    header = bytearray()
    with path.open("rb") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"{path} has no end_header marker")
            header.extend(line)
            if line.rstrip() == b"end_header":
                break
    lines = header.decode("ascii").splitlines()
    required = ["property ushort label", "property ushort votes"]
    if any(item not in lines for item in required):
        raise ValueError("PLY does not contain mesh labels")
    vertex_line = next(line for line in lines if line.startswith("element vertex "))
    face_line = next(line for line in lines if line.startswith("element face "))
    vertex_count = int(vertex_line.rsplit(" ", 1)[1])
    face_count = int(face_line.rsplit(" ", 1)[1])
    expected = len(header) + vertex_count * LABELED_VERTEX_DTYPE.itemsize + face_count * TRIANGLE_DTYPE.itemsize
    if path.stat().st_size != expected:
        raise ValueError(f"Labeled mesh size mismatch: expected {expected:,}, found {path.stat().st_size:,}")
    return vertex_count, face_count, len(header), bytes(header)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--dense-init-dir", type=Path, required=True)
    parser.add_argument("--labeled-ply", type=Path, required=True)
    parser.add_argument("--obj", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=250_000)
    parser.add_argument("--workers", type=int, default=-1)
    args = parser.parse_args()
    if args.chunk_size < 1:
        raise ValueError("--chunk-size must be positive")

    payload = transfer_labels(
        args.mesh.resolve(), args.dense_init_dir.resolve(), args.labeled_ply.resolve(),
        args.summary.resolve(), args.chunk_size, args.workers,
    )
    print(json.dumps(payload, indent=2), flush=True)
    export_obj(args.labeled_ply.resolve(), args.obj.resolve(), args.chunk_size)
    print(f"OBJ ready: {args.obj.resolve()}", flush=True)


if __name__ == "__main__":
    main()
