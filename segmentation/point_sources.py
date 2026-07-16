"""Chunked point-cloud readers used by scalable segmentation preparation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from ply_io import chunk_ranges, vertex_memmap


@dataclass(frozen=True)
class PointChunk:
    """A contiguous point-ID range.  Arrays are never larger than chunk_size."""

    start: int
    xyz: np.ndarray
    normals: np.ndarray
    rgb: np.ndarray


class BinaryPlySource:
    def __init__(self, path: Path):
        self.path = path
        self._vertices, layout = vertex_memmap(path)
        self.point_count = layout.vertex_count

    def iter_chunks(self, chunk_size: int) -> Iterator[PointChunk]:
        for start, end in chunk_ranges(self.point_count, chunk_size):
            vertices = self._vertices[start:end]
            yield PointChunk(
                start=start,
                xyz=np.column_stack((vertices["x"], vertices["y"], vertices["z"])),
                normals=np.column_stack((vertices["nx"], vertices["ny"], vertices["nz"])),
                rgb=np.column_stack((vertices["red"], vertices["green"], vertices["blue"])),
            )


class LasSource:
    """Streaming LAS/LAZ reader.  Normals are zero when the source has none."""

    def __init__(self, path: Path):
        try:
            import laspy
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "LAS/LAZ support requires 'laspy[lazrs]'. Install segmentation/requirements.txt."
            ) from exc
        self._laspy = laspy
        self.path = path
        with laspy.open(path) as reader:
            self.point_count = int(reader.header.point_count)
            names = set(reader.header.point_format.dimension_names)
        self._has_rgb = {"red", "green", "blue"}.issubset(names)

    def iter_chunks(self, chunk_size: int) -> Iterator[PointChunk]:
        start = 0
        with self._laspy.open(self.path) as reader:
            for points in reader.chunk_iterator(chunk_size):
                count = len(points)
                xyz = np.column_stack((points.x, points.y, points.z)).astype(np.float32, copy=False)
                if self._has_rgb:
                    # LAS stores colour as uint16; convert to PLY-compatible uint8.
                    rgb = np.column_stack((points.red, points.green, points.blue))
                    rgb = (rgb.astype(np.uint32) // 257).astype(np.uint8)
                else:
                    rgb = np.zeros((count, 3), dtype=np.uint8)
                yield PointChunk(
                    start=start,
                    xyz=xyz,
                    normals=np.zeros((count, 3), dtype=np.float32),
                    rgb=rgb,
                )
                start += count


def open_point_source(path: str | Path):
    path = Path(path)
    suffixes = "".join(path.suffixes).lower()
    if suffixes == ".ply":
        return BinaryPlySource(path)
    if suffixes in {".las", ".laz", ".copc.laz"}:
        return LasSource(path)
    raise ValueError("Supported point-cloud inputs are binary .ply, .las, .laz, and .copc.laz")
