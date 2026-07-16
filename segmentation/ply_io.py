"""Streaming reader for this project's binary COLMAP fused PLY files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


VERTEX_DTYPE = np.dtype(
    [
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ]
)


@dataclass(frozen=True)
class PlyLayout:
    vertex_count: int
    header_bytes: int


def read_layout(path: str | Path) -> PlyLayout:
    """Validate the binary PLY layout emitted by COLMAP stereo fusion."""
    path = Path(path)
    header = bytearray()
    with path.open("rb") as handle:
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"{path} has no end_header marker")
            header.extend(line)
            if line.rstrip() == b"end_header":
                break
            if len(header) > 1024 * 1024:
                raise ValueError(f"{path} has an unexpectedly large PLY header")

    text = header.decode("ascii", errors="strict")
    lines = text.splitlines()
    if "format binary_little_endian 1.0" not in lines:
        raise ValueError("Only binary_little_endian PLY files are supported")
    vertex_line = next((line for line in lines if line.startswith("element vertex ")), None)
    if vertex_line is None:
        raise ValueError("PLY has no vertex element")
    vertex_count = int(vertex_line.rsplit(" ", 1)[1])
    expected = [
        "property float x", "property float y", "property float z",
        "property float nx", "property float ny", "property float nz",
        "property uchar red", "property uchar green", "property uchar blue",
    ]
    if any(item not in lines for item in expected):
        raise ValueError("PLY must contain XYZ, normals, and RGB fields")
    return PlyLayout(vertex_count=vertex_count, header_bytes=len(header))


def vertex_memmap(path: str | Path, mode: str = "r") -> tuple[np.memmap, PlyLayout]:
    layout = read_layout(path)
    vertices = np.memmap(
        Path(path), dtype=VERTEX_DTYPE, mode=mode, offset=layout.header_bytes,
        shape=(layout.vertex_count,),
    )
    return vertices, layout


def chunk_ranges(count: int, chunk_size: int):
    for start in range(0, count, chunk_size):
        yield start, min(start + chunk_size, count)
