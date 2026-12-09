"""Render a dense, per-image-accurate COLMAP visibility video.

Every rendered point is unprojected from the current image's COLMAP geometric
depth map.  Unlike projecting a fused PLY back into a camera, this retains
the actual MVS visibility source for that image.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from view_colmap_scene import intrinsics, qvec_to_rotmat, read_cameras, read_images  # noqa: E402


PALETTE = np.asarray([[52, 52, 58], [235, 65, 55], [70, 205, 105], [245, 165, 45]], dtype=np.uint8)


def load_rgb(path: Path, target_shape: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    if rgb.shape[0] != target_shape[0] or rgb.shape[1] != target_shape[1]:
        resized = Image.fromarray(rgb)
        rgb = np.asarray(resized.resize((target_shape[1], target_shape[0]), Image.Resampling.BILINEAR))
    return rgb


def read_depth(path: Path) -> np.ndarray:
    """Read COLMAP's width&height&channels& float32 depth-map format."""
    with path.open("rb") as handle:
        header = bytearray()
        while header.count(b"&") < 3:
            char = handle.read(1)
            if not char:
                raise ValueError(f"Invalid COLMAP depth-map header: {path}")
            header.extend(char)
        width, height, channels = (int(value) for value in header[:-1].decode("ascii").split("&"))
        values = np.fromfile(handle, dtype="<f4")
    expected = width * height * channels
    if len(values) != expected:
        raise ValueError(f"{path} has {len(values)} values; expected {expected}")
    return np.transpose(values.reshape((width, height, channels), order="F"), (1, 0, 2)).squeeze()


def render(points: np.ndarray, colors: np.ndarray, image: dict, camera: dict, width: int, height: int, fov_scale: float) -> np.ndarray:
    fx, fy, cx, cy = intrinsics(camera)
    fx *= fov_scale
    fy *= fov_scale
    sx = width / float(camera["width"])
    sy = height / float(camera["height"])
    rotation = qvec_to_rotmat(image["qvec"])  # world -> camera
    tvec = image["tvec"]
    camera_points = (rotation @ points.T + tvec[:, None]).T
    z = camera_points[:, 2]
    valid = z > 0.01
    x = camera_points[:, 0]
    y = camera_points[:, 1]
    x = x[valid]
    y = y[valid]
    z = z[valid]
    u = np.rint(((fx * x / z) + cx) * sx).astype(np.int32)
    v = np.rint(((fy * y / z) + cy) * sy).astype(np.int32)

    colors = colors[valid]
    valid = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, z, colors = u[valid], v[valid], z[valid], colors[valid]
    # Far-to-near assignment makes the nearest sample win at each output pixel.
    order = np.argsort(z)[::-1]
    frame = np.full((height, width, 3), (12, 15, 22), dtype=np.uint8)
    frame[v[order], u[order]] = colors[order]
    return frame


def frame_points(depth: np.ndarray, rgb: np.ndarray, mask: np.ndarray | None, image: dict, camera: dict, step: int, use_semantic: bool) -> tuple[np.ndarray, np.ndarray]:
    if rgb.shape[0:2] != depth.shape:
        rgb = rgb[: depth.shape[0], : depth.shape[1]]
    if mask is not None and mask.shape != depth.shape:
        raise ValueError(f"Mask/depth size mismatch for {image['name']}: {mask.shape} vs {depth.shape}")
    yy, xx = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
    z = depth[yy, xx]
    valid = np.isfinite(z) & (z > 0)
    xx, yy, z = xx[valid], yy[valid], z[valid]
    fx, fy, cx, cy = intrinsics(camera)
    camera_points = np.column_stack(((xx - cx) / fx * z, (yy - cy) / fy * z, z))
    rotation = qvec_to_rotmat(image["qvec"])
    world_points = (rotation.T @ (camera_points - image["tvec"]).T).T
    point_colors = rgb[yy, xx]
    if use_semantic and mask is not None:
        labels = np.clip(mask[yy, xx].astype(np.int64), 0, len(PALETTE) - 1)
        labels = labels.astype(np.uint8)
        point_colors = point_colors.astype(np.uint8, copy=True)
        point_colors[labels > 0] = PALETTE[labels[labels > 0]]
    return world_points, point_colors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Undistorted dense workspace sparse model")
    parser.add_argument("--depth-maps", required=True, type=Path)
    parser.add_argument("--masks", type=Path, default=None, help="Optional semantic masks. If omitted, render uses RGB only.")
    parser.add_argument("--images-dir", type=Path, default=None, help="Source RGB images folder. Defaults to <model>/../images.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--use-segmentation", action="store_true", help="Overlay semantic palette only on non-background mask pixels; keep RGB elsewhere")
    parser.add_argument("--accumulate", action="store_true", help="Keep previously visible points in the frame and add newly visible points each camera step")
    parser.add_argument("--accumulate-max-points", type=int, default=0, help="Limit accumulated points; 0 disables cap")
    parser.add_argument("--frame-stride", type=int, default=5, help="Render every Nth camera (default 5)")
    parser.add_argument("--fov-scale", type=float, default=1.0, help="Scale focal lengths before projection. <1.0 gives farther view, >1.0 gives closer view.")
    parser.add_argument("--sample-step", type=int, default=6, help="Use every Nth depth pixel (default 6)")
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--target-seconds", type=float, default=0.0, help="If >0, override fps to target total duration (seconds)")
    parser.add_argument("--width", type=int, default=0, help="Output width (0 uses source camera width)")
    parser.add_argument("--height", type=int, default=0, help="Output height (0 uses source camera height)")
    args = parser.parse_args()
    if args.frame_stride < 1 or args.sample_step < 1 or args.fps <= 0:
        raise ValueError("frame-stride, sample-step, and fps must be positive")
    if args.accumulate_max_points < 0:
        raise ValueError("--accumulate-max-points must be >= 0")
    if args.fov_scale <= 0:
        raise ValueError("--fov-scale must be positive")
    if args.target_seconds < 0:
        raise ValueError("--target-seconds must be zero or positive")
    if args.use_segmentation and args.masks is None:
        raise ValueError("use-segmentation requires --masks")
    source_images = args.images_dir if args.images_dir else args.model.parent / "images"
    cameras = read_cameras(args.model / "cameras.bin")
    images = read_images(args.model / "images.bin")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = args.output.parent / f"{args.output.stem}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    if not images:
        raise ValueError("No registered images found in COLMAP model")
    camera_ref = cameras[images[0]["camera_id"]]
    width = args.width if args.width > 0 else int(camera_ref["width"])
    height = args.height if args.height > 0 else int(camera_ref["height"])
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    total_frames = (len(images) + args.frame_stride - 1) // args.frame_stride
    fps = args.fps if args.target_seconds <= 0 else max(1.0, float(total_frames) / float(args.target_seconds))
    rng = np.random.default_rng(42)
    accum_points = np.empty((0, 3), dtype=np.float64)
    accum_colors = np.empty((0, 3), dtype=np.uint8)
    frame_count = 0
    ffmpeg = "ffmpeg"
    for index, image in enumerate(images[::args.frame_stride]):
        stem = Path(image["name"]).stem
        depth = read_depth(args.depth_maps / f"{image['name']}.geometric.bin")
        image_path = source_images / image["name"]
        rgb = load_rgb(image_path, depth.shape)
        mask = None
        if args.masks is not None:
            with Image.open(args.masks / f"{stem}.png") as mask_image:
                mask = np.asarray(mask_image)
        points, colors = frame_points(depth, rgb, mask, image, cameras[image["camera_id"]], args.sample_step, args.use_segmentation)
        if args.accumulate:
            if accum_points.size == 0:
                accum_points = points.copy()
                accum_colors = colors.copy()
            else:
                accum_points = np.vstack((accum_points, points))
                accum_colors = np.vstack((accum_colors, colors))
            if args.accumulate_max_points > 0 and len(accum_points) > args.accumulate_max_points:
                keep = rng.choice(len(accum_points), size=args.accumulate_max_points, replace=False)
                accum_points = accum_points[keep]
                accum_colors = accum_colors[keep]
            render_points = accum_points
            render_colors = accum_colors
        else:
            render_points = points
            render_colors = colors
        frame = render(render_points, render_colors, image, cameras[image["camera_id"]], width, height, args.fov_scale)
        Image.fromarray(frame).save(frames_dir / f"frame_{frame_count:06d}.png")
        frame_count += 1
        if frame_count % 25 == 0 or index + args.frame_stride >= len(images):
            print(f"rendered {frame_count}/{(len(images) + args.frame_stride - 1) // args.frame_stride} frames")
    subprocess.run([
        ffmpeg,
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frames_dir / "frame_%06d.png"),
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(args.output),
    ], check=True)
    print(f"Created {args.output} from {frame_count} exact depth-map frames at {fps:.3f} fps")


if __name__ == "__main__":
    main()
