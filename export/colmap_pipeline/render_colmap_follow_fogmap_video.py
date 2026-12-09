"""Render a third-person floating camera following COLMAP's fog-map sequence.

Dense points are revealed only when their retained per-image COLMAP depth map
is processed. A virtual camera stays above and behind the current camera pose,
looks along the trajectory, and redraws the accumulated RGB/semantic cloud.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from animate_colmap_poses import frustum_geometry, overview_basis, read_dense_ply_sample  # noqa: E402
from render_colmap_fogmap_video import add_legend, ffmpeg_path  # noqa: E402
from render_dense_visibility_video import PALETTE, frame_points, load_rgb, read_depth  # noqa: E402
from view_colmap_scene import camera_center, read_cameras, read_images  # noqa: E402


def normalized(vector: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if length < 1e-9:
        raise ValueError("Cannot normalize a zero-length camera direction")
    return vector / length


def follow_projector(
    center: np.ndarray, tangent: np.ndarray, up: np.ndarray, diagonal: float,
    width: int, height: int, fov_degrees: float, follow_back: float,
    follow_height: float, look_ahead: float,
):
    """Return a perspective projector for a smooth elevated trailing camera."""
    eye = center - tangent * (diagonal * follow_back) + up * (diagonal * follow_height)
    target = center + tangent * (diagonal * look_ahead)
    forward = normalized(target - eye)
    right = normalized(np.cross(forward, up))
    screen_up = normalized(np.cross(right, forward))
    focal = (width / 2.0) / np.tan(np.deg2rad(fov_degrees) / 2.0)

    def project(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        relative = xyz - eye
        xx, yy, zz = relative @ right, relative @ screen_up, relative @ forward
        valid = zz > diagonal * 0.0005
        safe_z = np.where(valid, zz, 1.0)
        u = np.rint(focal * xx / safe_z + width / 2.0).astype(np.int32)
        v = np.rint(height / 2.0 - focal * yy / safe_z).astype(np.int32)
        u[~valid], v[~valid] = -10_000, -10_000
        return u, v, zz

    return project


def paint_cloud(frame: np.ndarray, xyz: np.ndarray, colors: np.ndarray, project) -> None:
    u, v, depth = project(xyz)
    height, width = frame.shape[:2]
    valid = (depth > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if not np.any(valid):
        return
    u, v, depth, colors = u[valid], v[valid], depth[valid], colors[valid]
    # Far-to-near assignment gives a lightweight z-buffer without OpenGL.
    order = np.argsort(depth)[::-1]
    frame[v[order], u[order]] = colors[order]


def draw_trajectory(frame: np.ndarray, centers: np.ndarray, project) -> None:
    if len(centers) < 2:
        return
    u, v, depth = project(centers)
    for index in range(len(centers) - 1):
        if depth[index] > 0 and depth[index + 1] > 0:
            cv2.line(frame, (int(u[index]), int(v[index])), (int(u[index + 1]), int(v[index + 1])), (255, 70, 50), 2, cv2.LINE_AA)


def write_ply(path: Path, xyz: np.ndarray, colors: np.ndarray) -> None:
    """Write the complete accumulated fog cloud without downsampling it for video."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(xyz)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    ).encode("ascii")
    with path.open("wb") as handle:
        handle.write(header)
        for start in range(0, len(xyz), 1_000_000):
            end = min(start + 1_000_000, len(xyz))
            values = np.empty(end - start, dtype=dtype)
            values["x"], values["y"], values["z"] = xyz[start:end].T.astype(np.float32)
            values["red"], values["green"], values["blue"] = colors[start:end].T
            values.tofile(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--depth-maps", required=True, type=Path)
    parser.add_argument("--images-dir", required=True, type=Path)
    parser.add_argument("--masks", required=True, type=Path)
    parser.add_argument("--overview-ply", required=True, type=Path, help="Used only to estimate scene size/up direction")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sample-step", type=int, default=10)
    parser.add_argument("--overview-points", type=int, default=120_000)
    parser.add_argument("--max-cloud-points", type=int, default=250_000, help="Maximum persistent voxelized fog points")
    parser.add_argument("--render-max-points", type=int, default=250_000, help="Maximum representative points redrawn per video frame")
    parser.add_argument("--save-cloud", type=Path, help="Optional PLY containing every accumulated fog point, not just the video sample")
    parser.add_argument("--voxel-size", type=float, default=0.0, help="World-space fog voxel size; 0 derives it from scene size")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--fov", type=float, default=68.0)
    parser.add_argument("--follow-back", type=float, default=0.065, help="Trailing distance as a fraction of scene diagonal")
    parser.add_argument("--follow-height", type=float, default=0.035, help="Camera height as a fraction of scene diagonal")
    parser.add_argument("--look-ahead", type=float, default=0.07, help="Look-ahead distance as a fraction of scene diagonal")
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--max-frames", type=int, default=0, help="Smoke-test aid; 0 renders every image")
    args = parser.parse_args()
    if args.sample_step < 1 or args.overview_points < 1 or args.max_cloud_points < 1 or args.render_max_points < 1 or args.render_max_points > args.max_cloud_points or args.voxel_size < 0 or args.width < 16 or args.height < 16 or args.fps <= 0 or args.follow_back <= 0 or args.follow_height < 0 or args.look_ahead < 0 or not 10 <= args.fov <= 150 or args.max_frames < 0 or not 0 <= args.crf <= 51:
        raise ValueError("Invalid point, camera, frame, or encoding setting")
    for path in (args.model, args.depth_maps, args.images_dir, args.masks, args.overview_ply):
        if not path.exists():
            raise FileNotFoundError(path)

    cameras = read_cameras(args.model / "cameras.bin")
    images = read_images(args.model / "images.bin")
    if args.max_frames:
        images = images[: args.max_frames]
    overview_xyz, _ = read_dense_ply_sample(args.overview_ply, args.overview_points, seed=42)
    centers = np.asarray([camera_center(image)[0] for image in images])
    _scene_center, up, _travel, diagonal = overview_basis(overview_xyz, centers, seed=42)
    if np.dot(np.mean(centers, axis=0) - _scene_center, up) < 0:
        up *= -1.0
    bounds_low = np.quantile(overview_xyz, 0.002, axis=0)
    bounds_high = np.quantile(overview_xyz, 0.998, axis=0)
    voxel_size = args.voxel_size if args.voxel_size > 0 else diagonal / 420.0
    grid_shape = np.maximum(np.ceil((bounds_high - bounds_low) / voxel_size).astype(np.int64) + 3, 3)

    cloud_xyz = np.empty((args.max_cloud_points, 3), dtype=np.float64)
    cloud_colors = np.empty((args.max_cloud_points, 3), dtype=np.uint8)
    render_xyz = np.empty((args.render_max_points, 3), dtype=np.float64)
    render_colors = np.empty((args.render_max_points, 3), dtype=np.uint8)
    occupied: set[int] = set()
    cloud_count = 0
    render_count = 0
    sampled_count = 0
    rng = np.random.default_rng(42)
    frustum_depth = diagonal * 0.025

    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg_path(), "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{args.width}x{args.height}", "-r", str(args.fps), "-i", "-", "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf), "-pix_fmt", "yuv420p", str(args.output),
    ]
    print(f"Rendering floating follow fog map for {len(images):,} images; voxel size {voxel_size:.5g}.", flush=True)
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for index, image in enumerate(images):
            depth = read_depth(args.depth_maps / f"{image['name']}.geometric.bin")
            rgb = load_rgb(args.images_dir / image["name"], depth.shape)
            with Image.open(args.masks / f"{Path(image['name']).stem}.png") as handle:
                mask = np.asarray(handle)
            points, colors = frame_points(depth, rgb, mask, image, cameras[image["camera_id"]], args.sample_step, use_semantic=True)
            labels = mask[::args.sample_step, ::args.sample_step]
            valid_depth = np.isfinite(depth[::args.sample_step, ::args.sample_step]) & (depth[::args.sample_step, ::args.sample_step] > 0)
            labels = labels[valid_depth]
            colors = np.rint(np.sqrt(colors.astype(np.float32) / 255.0) * 255.0).astype(np.uint8)
            for class_id in (1, 2, 3):
                colors[labels == class_id] = PALETTE[class_id]

            cells = np.floor((points - bounds_low) / voxel_size).astype(np.int64)
            inside = np.all((cells >= 0) & (cells < grid_shape), axis=1)
            cells, points, colors = cells[inside], points[inside], colors[inside]
            keys = (cells[:, 0] * grid_shape[1] + cells[:, 1]) * grid_shape[2] + cells[:, 2]
            unique_keys, unique_indexes = np.unique(keys, return_index=True)
            for key, point_index in zip(unique_keys, unique_indexes, strict=True):
                if cloud_count >= args.max_cloud_points:
                    break
                key = int(key)
                if key not in occupied:
                    occupied.add(key)
                    cloud_xyz[cloud_count] = points[point_index]
                    cloud_colors[cloud_count] = colors[point_index]
                    cloud_count += 1
                    sampled_count += 1
                    if render_count < args.render_max_points:
                        render_xyz[render_count] = points[point_index]
                        render_colors[render_count] = colors[point_index]
                        render_count += 1
                    else:
                        # Reservoir sampling preserves coverage from both early
                        # and late camera poses while keeping every video frame
                        # feasible to rasterize on CPU.
                        slot = int(rng.integers(sampled_count))
                        if slot < args.render_max_points:
                            render_xyz[slot] = points[point_index]
                            render_colors[slot] = colors[point_index]

            before, after = max(0, index - 3), min(len(centers) - 1, index + 6)
            tangent = centers[after] - centers[before]
            tangent -= up * np.dot(tangent, up)
            if np.linalg.norm(tangent) < 1e-8:
                tangent = camera_center(image)[1][:, 2]
            tangent = normalized(tangent)
            project = follow_projector(
                centers[index], tangent, up, diagonal, args.width, args.height, args.fov,
                args.follow_back, args.follow_height, args.look_ahead,
            )
            frame = np.full((args.height, args.width, 3), (10, 12, 18), dtype=np.uint8)
            paint_cloud(frame, render_xyz[:render_count], render_colors[:render_count], project)
            draw_trajectory(frame, centers[: index + 1], project)
            frustum_points, frustum_lines = frustum_geometry(image, cameras, frustum_depth)
            fu, fv, fd = project(frustum_points)
            for first, second in frustum_lines:
                if fd[first] > 0 and fd[second] > 0:
                    cv2.line(frame, (int(fu[first]), int(fv[first])), (int(fu[second]), int(fv[second])), (255, 210, 32), 2, cv2.LINE_AA)
            cv2.putText(frame, f"Image {index + 1} / {len(images)}", (34, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (235, 238, 242), 2, cv2.LINE_AA)
            add_legend(frame)
            process.stdin.write(frame.tobytes())
            if (index + 1) % 50 == 0 or index + 1 == len(images):
                print(f"Rendered {index + 1:,} / {len(images):,}; persistent fog points: {cloud_count:,}", flush=True)
    finally:
        process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("FFmpeg failed while encoding the floating follow video")
    if args.save_cloud:
        write_ply(args.save_cloud, cloud_xyz[:cloud_count], cloud_colors[:cloud_count])
        print(f"Created full accumulated cloud: {args.save_cloud}")
    print(f"Created {args.output}")


if __name__ == "__main__":
    main()
