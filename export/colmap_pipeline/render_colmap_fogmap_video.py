"""Render a dense COLMAP fog-map overview with all YOLO segmentation classes.

Each output frame unprojects that image's retained COLMAP geometric depth map.
The resulting dense points are painted into a fixed overview and never removed,
so the point cloud genuinely grows in camera order.  Class-ID masks colour only
their own points: crack=red, joint=green, patching=orange; all other points
retain source RGB.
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
from render_colmap_overview_video import draw_line, make_projection, paint_points  # noqa: E402
from render_dense_visibility_video import PALETTE, frame_points, load_rgb, read_depth  # noqa: E402
from animate_colmap_poses import frustum_geometry, read_dense_ply_sample  # noqa: E402
from view_colmap_scene import camera_center, read_cameras, read_images  # noqa: E402


def ffmpeg_path() -> str:
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    raise RuntimeError("FFmpeg must be available on PATH")


def add_legend(frame: np.ndarray) -> None:
    labels = (("crack", PALETTE[1]), ("joint", PALETTE[2]), ("patching", PALETTE[3]))
    x, y = 34, 84
    for text, color in labels:
        cv2.rectangle(frame, (x, y - 15), (x + 22, y + 7), tuple(int(value) for value in color), -1)
        cv2.putText(frame, text, (x + 32, y + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 238, 242), 1, cv2.LINE_AA)
        y += 30


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Dense workspace sparse model")
    parser.add_argument("--depth-maps", required=True, type=Path, help="COLMAP stereo/depth_maps directory")
    parser.add_argument("--images-dir", required=True, type=Path, help="Undistorted RGB images directory")
    parser.add_argument("--masks", required=True, type=Path, help="YOLO semantic class-ID PNG directory")
    parser.add_argument("--overview-ply", required=True, type=Path, help="Fused dense PLY used only to fit the fixed overview camera")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sample-step", type=int, default=8, help="Use every Nth depth pixel per source image")
    parser.add_argument("--overview-points", type=int, default=300_000, help="Dense PLY sample used only for stable framing")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--oblique", type=float, default=0.45)
    parser.add_argument("--camera-size", type=float, default=0.0)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--max-frames", type=int, default=0, help="Render only this many images for a smoke test; 0 renders all")
    args = parser.parse_args()
    if args.sample_step < 1 or args.overview_points < 1 or args.width < 16 or args.height < 16 or args.fps <= 0 or args.oblique < 0 or args.max_frames < 0 or not 0 <= args.crf <= 51:
        raise ValueError("Invalid sample step, overview point count, dimensions, fps, oblique, or CRF")
    for path in (args.model, args.depth_maps, args.images_dir, args.masks, args.overview_ply):
        if not path.exists():
            raise FileNotFoundError(path)

    cameras = read_cameras(args.model / "cameras.bin")
    images = read_images(args.model / "images.bin")
    if args.max_frames:
        images = images[: args.max_frames]
    overview_xyz, _overview_rgb = read_dense_ply_sample(args.overview_ply, args.overview_points, seed=42)
    centers = np.asarray([camera_center(image)[0] for image in images])
    project = make_projection(overview_xyz, centers, args.width, args.height, margin=56, oblique=args.oblique)
    path_u, path_v, _ = project(centers)
    path_2d = np.column_stack((path_u, path_v)).reshape((-1, 1, 2))
    scene_diagonal = float(np.linalg.norm(np.ptp(overview_xyz, axis=0)))
    frustum_depth = args.camera_size if args.camera_size > 0 else scene_diagonal * 0.025

    canvas = np.full((args.height, args.width, 3), (10, 12, 18), dtype=np.uint8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg_path(), "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{args.width}x{args.height}", "-r", str(args.fps), "-i", "-", "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf), "-pix_fmt", "yuv420p", str(args.output),
    ]
    print(f"Rendering dense fog map from {len(images):,} camera depth maps; sample step: {args.sample_step}.", flush=True)
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for index, image in enumerate(images):
            depth = read_depth(args.depth_maps / f"{image['name']}.geometric.bin")
            rgb = load_rgb(args.images_dir / image["name"], depth.shape)
            with Image.open(args.masks / f"{Path(image['name']).stem}.png") as mask_image:
                mask = np.asarray(mask_image)
            points, colors = frame_points(depth, rgb, mask, image, cameras[image["camera_id"]], args.sample_step, use_semantic=True)
            # Display gamma improves dark asphalt but does not alter semantic palette.
            colors = np.rint(np.sqrt(colors.astype(np.float32) / 255.0) * 255.0).astype(np.uint8)
            labels = mask[::args.sample_step, ::args.sample_step]
            valid = np.isfinite(depth[::args.sample_step, ::args.sample_step]) & (depth[::args.sample_step, ::args.sample_step] > 0)
            labels = labels[valid]
            for class_id in (1, 2, 3):
                colors[labels == class_id] = PALETTE[class_id]
            paint_points(canvas, points, colors, project)

            frame = canvas.copy()
            if len(path_2d) > 1:
                cv2.polylines(frame, [path_2d], False, (175, 40, 30), 1, cv2.LINE_AA)
                if index > 0:
                    cv2.polylines(frame, [path_2d[: index + 1]], False, (255, 70, 50), 2, cv2.LINE_AA)
            frustum_points, frustum_lines = frustum_geometry(image, cameras, frustum_depth)
            fu, fv, _ = project(frustum_points)
            for first, second in frustum_lines:
                cv2.line(frame, (int(fu[first]), int(fv[first])), (int(fu[second]), int(fv[second])), (255, 210, 32), 2, cv2.LINE_AA)
            cv2.putText(frame, f"Image {index + 1} / {len(images)}", (34, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (235, 238, 242), 2, cv2.LINE_AA)
            add_legend(frame)
            process.stdin.write(frame.tobytes())
            if (index + 1) % 50 == 0 or index + 1 == len(images):
                print(f"Rendered {index + 1:,} / {len(images):,} frames", flush=True)
    finally:
        process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("FFmpeg failed while encoding the fog-map video")
    print(f"Created {args.output}")


if __name__ == "__main__":
    main()
