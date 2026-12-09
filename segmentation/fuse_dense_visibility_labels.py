"""Fuse YOLO masks directly onto every COLMAP fused dense point.

COLMAP's ``fused.ply.vis`` records the images that contributed to each fused
point.  This script streams that file in point-order, reprojects each point
into those exact source images, samples their class-ID masks, and writes a new
PLY with ``label`` and ``votes`` fields.  It never uses a downsampled fog-map
cloud as an intermediary.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "export" / "colmap_pipeline"))
from view_colmap_scene import intrinsics, qvec_to_rotmat, read_cameras, read_images  # noqa: E402
from ply_io import VERTEX_DTYPE, read_layout  # noqa: E402


PALETTE = np.asarray([[0, 0, 0], [235, 65, 55], [70, 205, 105], [245, 165, 45]], dtype=np.uint8)
OUTPUT_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
    ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ("label", "<u2"), ("votes", "<u2"),
])


def patch_match_image_names(path: Path) -> list[str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) % 2:
        raise ValueError(f"{path} must contain image/source line pairs")
    return lines[::2]


class MaskCache:
    def __init__(self, directory: Path, names: list[str], capacity: int) -> None:
        self.directory = directory
        self.names = names
        self.capacity = capacity
        self.items: OrderedDict[int, np.ndarray] = OrderedDict()

    def get(self, image_index: int) -> np.ndarray:
        cached = self.items.pop(image_index, None)
        if cached is not None:
            self.items[image_index] = cached
            return cached
        path = self.directory / f"{Path(self.names[image_index]).stem}.png"
        with Image.open(path) as image:
            cached = np.asarray(image, dtype=np.uint8)
        if cached.ndim != 2:
            raise ValueError(f"{path} must be a grayscale class-ID mask")
        self.items[image_index] = cached
        if len(self.items) > self.capacity:
            self.items.popitem(last=False)
        return cached


def scan_visibility_block(tokens: np.memmap, cursor: int, max_points: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Decode a variable-length fused.ply.vis block into point/image pairs."""
    starts = np.empty(max_points, dtype=np.int64)
    counts = np.empty(max_points, dtype=np.uint32)
    point_count = 0
    total_observations = 0
    token_count = len(tokens)
    while point_count < max_points and cursor < token_count:
        count = int(tokens[cursor])
        next_cursor = cursor + count + 1
        if next_cursor > token_count:
            raise ValueError("fused.ply.vis ended inside an image-visibility record")
        starts[point_count] = cursor + 1
        counts[point_count] = count
        total_observations += count
        cursor = next_cursor
        point_count += 1
    starts = starts[:point_count]
    counts = counts[:point_count]
    image_indexes = np.empty(total_observations, dtype=np.uint32)
    point_indexes = np.empty(total_observations, dtype=np.uint32)
    write = 0
    for local_point, (start, count) in enumerate(zip(starts, counts, strict=True)):
        end = write + int(count)
        image_indexes[write:end] = tokens[start:start + count]
        point_indexes[write:end] = local_point
        write = end
    return image_indexes, point_indexes, cursor


def output_header(point_count: int) -> bytes:
    return ("ply\nformat binary_little_endian 1.0\n" f"element vertex {point_count}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property float nx\nproperty float ny\nproperty float nz\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "property ushort label\nproperty ushort votes\nend_header\n").encode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fused-ply", required=True, type=Path)
    parser.add_argument("--visibility", required=True, type=Path, help="COLMAP fused.ply.vis")
    parser.add_argument("--model", required=True, type=Path, help="Dense workspace sparse model")
    parser.add_argument("--patch-match-config", required=True, type=Path)
    parser.add_argument("--masks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-points", type=int, default=250_000)
    parser.add_argument("--mask-cache", type=int, default=96)
    parser.add_argument("--max-points", type=int, default=0, help="Test aid: fuse only this prefix; 0 means every fused point")
    args = parser.parse_args()
    if args.chunk_points < 1 or args.mask_cache < 1 or args.max_points < 0:
        raise ValueError("chunk-points/mask-cache must be positive and max-points must be non-negative")
    for path in (args.fused_ply, args.visibility, args.model, args.patch_match_config, args.masks):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output}")

    layout = read_layout(args.fused_ply)
    with args.visibility.open("rb") as handle:
        visibility_points = int(np.fromfile(handle, dtype="<u8", count=1)[0])
    if visibility_points != layout.vertex_count:
        raise ValueError(f"Visibility has {visibility_points:,} records but fused PLY has {layout.vertex_count:,} vertices")
    total_points = min(layout.vertex_count, args.max_points) if args.max_points else layout.vertex_count
    vertices = np.memmap(args.fused_ply, mode="r", offset=layout.header_bytes, dtype=VERTEX_DTYPE, shape=(layout.vertex_count,))
    tokens = np.memmap(args.visibility, mode="r", offset=8, dtype="<u4")
    names = patch_match_image_names(args.patch_match_config)
    cameras = read_cameras(args.model / "cameras.bin")
    images_by_name = {image["name"]: image for image in read_images(args.model / "images.bin")}
    if len(names) == 0 or any(name not in images_by_name for name in names):
        missing = next(name for name in names if name not in images_by_name)
        raise ValueError(f"Patch-match image is absent from model: {missing}")
    mask_cache = MaskCache(args.masks, names, args.mask_cache)
    camera_cache = []
    for name in names:
        image = images_by_name[name]
        camera = cameras[image["camera_id"]]
        camera_cache.append((qvec_to_rotmat(image["qvec"]), image["tvec"], intrinsics(camera), int(camera["width"]), int(camera["height"])))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cursor = 0
    point_start = 0
    label_counts = np.zeros(4, dtype=np.int64)
    with args.output.open("xb") as handle:
        handle.write(output_header(total_points))
        while point_start < total_points:
            requested = min(args.chunk_points, total_points - point_start)
            image_indexes, local_points, cursor = scan_visibility_block(tokens, cursor, requested)
            points = np.column_stack((vertices["x"][point_start:point_start + requested], vertices["y"][point_start:point_start + requested], vertices["z"][point_start:point_start + requested])).astype(np.float64)
            votes = np.zeros((requested, 4), dtype=np.uint8)
            for image_index in np.unique(image_indexes):
                image_index = int(image_index)
                selected = np.flatnonzero(image_indexes == image_index)
                local = local_points[selected]
                rotation, tvec, (fx, fy, cx, cy), width, height = camera_cache[image_index]
                camera_xyz = (rotation @ points[local].T + tvec[:, None]).T
                z = camera_xyz[:, 2]
                u = np.rint(fx * camera_xyz[:, 0] / np.where(z > 0, z, 1.0) + cx).astype(np.int64)
                v = np.rint(fy * camera_xyz[:, 1] / np.where(z > 0, z, 1.0) + cy).astype(np.int64)
                valid = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
                if not np.any(valid):
                    continue
                mask = mask_cache.get(image_index)
                sampled = mask[v[valid], u[valid]]
                keep = (sampled > 0) & (sampled < 4)
                if np.any(keep):
                    vote_points = local[valid][keep]
                    vote_labels = sampled[keep]
                    votes[vote_points, vote_labels] += 1
            max_votes = votes.max(axis=1)
            labels = votes.argmax(axis=1).astype(np.uint16)
            labels[max_votes == 0] = 0
            out = np.empty(requested, dtype=OUTPUT_DTYPE)
            for field in ("x", "y", "z", "nx", "ny", "nz", "red", "green", "blue"):
                out[field] = vertices[field][point_start:point_start + requested]
            semantic = labels > 0
            if np.any(semantic):
                out["red"][semantic], out["green"][semantic], out["blue"][semantic] = PALETTE[labels[semantic]].T
            out["label"] = labels
            out["votes"] = max_votes
            out.tofile(handle)
            label_counts += np.bincount(labels, minlength=4)
            point_start += requested
            if point_start % (args.chunk_points * 10) == 0 or point_start == total_points:
                print(f"fused {point_start:,}/{total_points:,} points; labels: {label_counts.tolist()}", flush=True)
    print(f"Created {args.output} with labels: {label_counts.tolist()}")


if __name__ == "__main__":
    main()
