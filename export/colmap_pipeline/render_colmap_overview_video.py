"""Render a stable COLMAP overview video without an OpenGL dependency.

The video keeps the sampled dense cloud in true RGB, draws the full camera
path, marks the current camera with a yellow frustum, and overlays fused class
1 (crack) sparse points in red.  The green points are the exact sparse tracks
observed by the current COLMAP image.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from animate_colmap_poses import (  # noqa: E402
    frustum_geometry,
    overview_basis,
    read_dense_ply_sample,
    read_sparse_labels,
    read_sparse_tracks,
)
from view_colmap_scene import camera_center, read_cameras, read_images  # noqa: E402


def make_projection(points: np.ndarray, centers: np.ndarray, width: int, height: int, margin: int, oblique: float):
    """Return a fixed orthographic scene projector with a small side tilt."""
    scene_center, normal, travel, _ = overview_basis(points, centers, seed=42)
    if np.dot(np.mean(centers, axis=0) - scene_center, normal) < 0:
        normal *= -1.0
    side = np.cross(normal, travel)
    side /= np.linalg.norm(side)
    eye_direction = normal + side * oblique
    eye_direction /= np.linalg.norm(eye_direction)
    forward = -eye_direction
    right = travel - forward * np.dot(travel, forward)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)

    def local(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        relative = xyz - scene_center
        return relative @ right, relative @ up, relative @ eye_direction

    all_xyz = np.vstack((points, centers))
    xx, yy, _ = local(all_xyz)
    lo_x, hi_x = np.quantile(xx, (0.005, 0.995))
    lo_y, hi_y = np.quantile(yy, (0.005, 0.995))
    span_x = max(float(hi_x - lo_x), 1e-6)
    span_y = max(float(hi_y - lo_y), 1e-6)
    scale = min((width - margin * 2) / span_x, (height - margin * 2) / span_y)
    mid_x, mid_y = (lo_x + hi_x) / 2.0, (lo_y + hi_y) / 2.0

    def project(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y, depth = local(xyz)
        u = np.rint((x - mid_x) * scale + width / 2.0).astype(np.int32)
        v = np.rint(height / 2.0 - (y - mid_y) * scale).astype(np.int32)
        return u, v, depth

    return project


def paint_points(frame: np.ndarray, xyz: np.ndarray, rgb: np.ndarray, project, radius: int = 0) -> None:
    """Paint far-to-near so a front point owns each overlapping pixel."""
    u, v, depth = project(xyz)
    height, width = frame.shape[:2]
    valid = (u >= 0) & (u < width) & (v >= 0) & (v < height) & np.isfinite(depth)
    if not np.any(valid):
        return
    u, v, depth, rgb = u[valid], v[valid], depth[valid], rgb[valid]
    order = np.argsort(depth)
    if radius == 0:
        frame[v[order], u[order]] = rgb[order]
        return
    for x, y, color in zip(u[order], v[order], rgb[order], strict=True):
        cv2.circle(frame, (int(x), int(y)), radius, tuple(int(value) for value in color.tolist()), -1, cv2.LINE_AA)


def draw_line(frame: np.ndarray, xyz: np.ndarray, project, color: tuple[int, int, int], thickness: int) -> None:
    u, v, _ = project(xyz)
    points = np.column_stack((u, v)).reshape((-1, 1, 2))
    if len(points) >= 2:
        cv2.polylines(frame, [points], False, color, thickness, cv2.LINE_AA)


def resolve_ffmpeg() -> str:
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    raise RuntimeError("FFmpeg must be on PATH to encode this MP4")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="COLMAP model with cameras.bin/images.bin/points3D.bin")
    parser.add_argument("--dense-ply", required=True, type=Path, help="COLMAP fused RGB dense PLY")
    parser.add_argument("--segmented-sparse-ply", required=True, type=Path, help="fuse_sparse_masks.py output used for red crack points")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-points", type=int, default=800_000, help="Deterministic dense RGB point sample")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--point-size", type=int, default=1)
    parser.add_argument("--crack-size", type=int, default=2)
    parser.add_argument("--camera-size", type=float, default=0.0)
    parser.add_argument("--oblique", type=float, default=0.45, help="Side tilt of the fixed overview")
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--max-frames", type=int, default=0, help="Render only this many poses (smoke-test aid); 0 renders all")
    args = parser.parse_args()
    if args.max_points < 1 or args.width < 16 or args.height < 16 or args.fps <= 0 or args.point_size < 1 or args.crack_size < 1 or args.oblique < 0 or args.max_frames < 0 or not 0 <= args.crf <= 51:
        raise ValueError("Invalid render dimensions, point count, point size, fps, oblique value, or CRF")
    for path in (args.model, args.dense_ply, args.segmented_sparse_ply):
        if not path.exists():
            raise FileNotFoundError(path)

    cameras = read_cameras(args.model / "cameras.bin")
    images = read_images(args.model / "images.bin")
    if args.max_frames:
        images = images[: args.max_frames]
    sparse_xyz, _sparse_rgb, observed = read_sparse_tracks(args.model / "points3D.bin", images)
    labels = read_sparse_labels(args.segmented_sparse_ply, len(sparse_xyz))
    crack_xyz = sparse_xyz[labels == 1]
    dense_xyz, dense_rgb = read_dense_ply_sample(args.dense_ply, args.max_points, seed=42)
    # Keep the source RGB but apply display gamma so dark asphalt remains
    # visible against the near-black background.
    dense_rgb = np.rint(np.sqrt(dense_rgb.astype(np.float32) / 255.0) * 255.0).astype(np.uint8)
    centers = np.asarray([camera_center(image)[0] for image in images])
    project = make_projection(dense_xyz, centers, args.width, args.height, margin=56, oblique=args.oblique)

    base = np.full((args.height, args.width, 3), (10, 12, 18), dtype=np.uint8)
    paint_points(base, dense_xyz, dense_rgb, project, radius=args.point_size - 1)
    paint_points(base, crack_xyz, np.tile((255, 42, 28), (len(crack_xyz), 1)).astype(np.uint8), project, radius=args.crack_size)
    path_points = centers
    path_u, path_v, _ = project(path_points)
    path_2d = np.column_stack((path_u, path_v)).reshape((-1, 1, 2))
    if len(path_2d) > 1:
        cv2.polylines(base, [path_2d], False, (210, 45, 34), 2, cv2.LINE_AA)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = resolve_ffmpeg()
    command = [
        ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{args.width}x{args.height}", "-r", str(args.fps), "-i", "-", "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf), "-pix_fmt", "yuv420p", str(args.output),
    ]
    print(f"Rendering {len(images):,} images at {args.width}x{args.height}; RGB dense sample: {len(dense_xyz):,}; red cracks: {len(crack_xyz):,}.")
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for index, image in enumerate(images):
            frame = base.copy()
            if index > 0:
                cv2.polylines(frame, [path_2d[: index + 1]], False, (255, 65, 48), 2, cv2.LINE_AA)
            frustum_points, frustum_lines = frustum_geometry(
                image, cameras, args.camera_size if args.camera_size > 0 else np.linalg.norm(np.ptp(dense_xyz, axis=0)) * 0.025
            )
            fu, fv, _ = project(frustum_points)
            for first, second in frustum_lines:
                cv2.line(frame, (int(fu[first]), int(fv[first])), (int(fu[second]), int(fv[second])), (255, 210, 32), 2, cv2.LINE_AA)
            track = observed.get(image["id"], np.empty(0, dtype=np.uint32))
            if len(track):
                paint_points(frame, sparse_xyz[track], np.tile((40, 255, 105), (len(track), 1)).astype(np.uint8), project, radius=1)
            cv2.putText(frame, f"Image {index + 1} / {len(images)}", (36, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (235, 238, 242), 2, cv2.LINE_AA)
            process.stdin.write(frame.tobytes())
            if (index + 1) % 50 == 0 or index + 1 == len(images):
                print(f"Rendered {index + 1:,} / {len(images):,} frames")
    finally:
        process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("FFmpeg failed while encoding the overview video")
    print(f"Created {args.output}")


if __name__ == "__main__":
    main()
