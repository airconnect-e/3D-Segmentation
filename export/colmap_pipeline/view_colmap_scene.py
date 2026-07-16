"""Interactive Open3D viewer for a COLMAP sparse model and camera trajectory.

Works with the COLMAP binary files in this project and needs only:
    pip install open3d numpy

Usage:
    python view_colmap_scene.py --model ..\..\data\scenes\sparse\0
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np


# COLMAP camera-model IDs and parameter counts.
CAMERA_MODEL_PARAMS = {
    0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12,
}


def unpack(handle, format_string: str):
    size = struct.calcsize("<" + format_string)
    data = handle.read(size)
    if len(data) != size:
        raise EOFError("Unexpected end of a COLMAP binary file")
    return struct.unpack("<" + format_string, data)


def read_cameras(path: Path) -> dict[int, dict]:
    cameras = {}
    with path.open("rb") as handle:
        count = unpack(handle, "Q")[0]
        for _ in range(count):
            camera_id, model_id, width, height = unpack(handle, "iiQQ")
            parameter_count = CAMERA_MODEL_PARAMS.get(model_id)
            if parameter_count is None:
                raise ValueError(f"Unsupported COLMAP camera model ID: {model_id}")
            params = np.asarray(unpack(handle, "d" * parameter_count), dtype=np.float64)
            cameras[camera_id] = {"width": width, "height": height, "params": params, "model_id": model_id}
    return cameras


def read_images(path: Path) -> list[dict]:
    images = []
    with path.open("rb") as handle:
        count = unpack(handle, "Q")[0]
        for _ in range(count):
            fields = unpack(handle, "idddddddi")
            image_id, *pose, camera_id = fields
            name = bytearray()
            while True:
                char = handle.read(1)
                if not char:
                    raise EOFError("Unexpected end while reading a COLMAP image name")
                if char == b"\x00":
                    break
                name.extend(char)
            point_count = unpack(handle, "Q")[0]
            handle.seek(point_count * 24, 1)  # x, y, point3D_id for each observation
            images.append({
                "id": image_id,
                "qvec": np.asarray(pose[:4], dtype=np.float64),
                "tvec": np.asarray(pose[4:7], dtype=np.float64),
                "camera_id": camera_id,
                "name": name.decode("utf-8"),
            })
    return images


def read_points(path: Path, max_points: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Read sparse points while keeping a deterministic random subset for display."""
    rng = np.random.default_rng(seed)
    xyz_parts, rgb_parts = [], []
    with path.open("rb") as handle:
        count = unpack(handle, "Q")[0]
        keep_probability = min(1.0, max_points / count) if max_points else 1.0
        for _ in range(count):
            point_id, x, y, z, red, green, blue, error, track_length = unpack(handle, "QdddBBBdQ")
            del point_id, error
            handle.seek(track_length * 8, 1)  # IMAGE_ID, POINT2D_IDX pairs
            if rng.random() <= keep_probability:
                xyz_parts.append((x, y, z))
                rgb_parts.append((red, green, blue))
    return np.asarray(xyz_parts, dtype=np.float64), np.asarray(rgb_parts, dtype=np.float64) / 255.0


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = qvec / np.linalg.norm(qvec)
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
        [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
        [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
    ])


def camera_center(image: dict) -> tuple[np.ndarray, np.ndarray]:
    rotation = qvec_to_rotmat(image["qvec"])  # world -> camera
    center = -rotation.T @ image["tvec"]
    return center, rotation.T  # camera -> world rotation


def intrinsics(camera: dict) -> tuple[float, float, float, float]:
    params = camera["params"]
    if camera["model_id"] in {0, 2, 3}:  # SIMPLE_PINHOLE/SIMPLE_RADIAL/RADIAL
        focal = float(params[0])
        return focal, focal, float(params[1]), float(params[2])
    return float(params[0]), float(params[1]), float(params[2]), float(params[3])


def make_viewer(points: np.ndarray, colors: np.ndarray, images: list[dict], cameras: dict[int, dict], args) -> None:
    try:
        import open3d as o3d
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Install the viewer dependencies with: pip install open3d numpy") from exc

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(colors)

    centers = np.asarray([camera_center(image)[0] for image in images])
    scene_diagonal = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    frustum_depth = args.camera_size if args.camera_size > 0 else scene_diagonal * 0.025
    selected = images[::args.camera_stride]
    if args.max_cameras and len(selected) > args.max_cameras:
        selected = [selected[index] for index in np.linspace(0, len(selected) - 1, args.max_cameras, dtype=int)]

    frustum_points, frustum_lines = [], []
    for image in selected:
        center, camera_to_world = camera_center(image)
        camera = cameras[image["camera_id"]]
        fx, fy, cx, cy = intrinsics(camera)
        width, height = camera["width"], camera["height"]
        corners = np.array([
            [0.0, 0.0, 0.0],
            [(0 - cx) / fx * frustum_depth, (0 - cy) / fy * frustum_depth, frustum_depth],
            [(width - cx) / fx * frustum_depth, (0 - cy) / fy * frustum_depth, frustum_depth],
            [(width - cx) / fx * frustum_depth, (height - cy) / fy * frustum_depth, frustum_depth],
            [(0 - cx) / fx * frustum_depth, (height - cy) / fy * frustum_depth, frustum_depth],
        ])
        offset = len(frustum_points)
        frustum_points.extend((camera_to_world @ corners.T).T + center)
        frustum_lines.extend([(offset, offset + i) for i in range(1, 5)])
        frustum_lines.extend([(offset + 1, offset + 2), (offset + 2, offset + 3), (offset + 3, offset + 4), (offset + 4, offset + 1)])

    frustums = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(np.asarray(frustum_points)),
        lines=o3d.utility.Vector2iVector(np.asarray(frustum_lines)),
    )
    frustums.colors = o3d.utility.Vector3dVector(np.tile((0.1, 0.8, 1.0), (len(frustum_lines), 1)))
    path = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(centers),
        lines=o3d.utility.Vector2iVector(np.column_stack((np.arange(len(centers) - 1), np.arange(1, len(centers))))),
    )
    path.colors = o3d.utility.Vector3dVector(np.tile((1.0, 0.2, 0.1), (max(0, len(centers) - 1), 1)))

    visualizer = o3d.visualization.Visualizer()
    visualizer.create_window(window_name="COLMAP sparse cloud + cameras", width=1600, height=900)
    visualizer.add_geometry(cloud)
    visualizer.add_geometry(frustums)
    visualizer.add_geometry(path)
    options = visualizer.get_render_option()
    options.background_color = np.array((0.06, 0.06, 0.08))
    options.point_size = args.point_size
    visualizer.run()
    visualizer.destroy_window()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path, help="COLMAP model directory containing cameras.bin/images.bin/points3D.bin")
    parser.add_argument("--max-points", type=int, default=300_000)
    parser.add_argument("--camera-stride", type=int, default=10, help="Draw every Nth camera frustum")
    parser.add_argument("--max-cameras", type=int, default=120)
    parser.add_argument("--camera-size", type=float, default=0.0, help="Frustum depth in scene units; 0 chooses automatically")
    parser.add_argument("--point-size", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--summary", action="store_true", help="Parse and print counts without opening the GUI")
    args = parser.parse_args()
    if args.camera_stride < 1 or args.max_points < 1:
        raise ValueError("camera-stride and max-points must be positive")

    cameras = read_cameras(args.model / "cameras.bin")
    images = read_images(args.model / "images.bin")
    points, colors = read_points(args.model / "points3D.bin", args.max_points, args.seed)
    print(f"cameras: {len(cameras)}, registered images: {len(images)}, displayed sparse points: {len(points):,}")
    if args.summary:
        return
    make_viewer(points, colors, images, cameras, args)


if __name__ == "__main__":
    main()
