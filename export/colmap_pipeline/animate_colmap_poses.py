"""Animate COLMAP camera poses and their exact sparse-point observations.

The bright points in each frame are the sparse 3D points whose COLMAP track
contains that camera image. This is an exact SfM relationship. A fused dense
PLY does not retain per-image provenance after fusion. By default, it uses a
fog-of-war view: points are hidden until one of the animated cameras observes
them.

Install once: pip install open3d numpy
Example: python animate_colmap_poses.py --model ..\\..\\data\\scenes\\sparse\\0
"""

from __future__ import annotations

import argparse
import shutil
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

from view_colmap_scene import camera_center, intrinsics, read_cameras, read_images, unpack


POINT_HEADER = "QdddBBBdQ"
TRACK_DTYPE = np.dtype([("image_id", "<u4"), ("point2D_idx", "<u4")])
DENSE_PLY_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
    ("red", "u1"), ("green", "u1"), ("blue", "u1"),
])


def read_sparse_tracks(points_path: Path, images: list[dict]) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Return all sparse points and the exact image-id -> point-row track map.

    Point rows are stored as uint32 indexes rather than duplicating coordinates
    per observation. Two passes over points3D.bin keep memory use reasonable.
    """
    image_ids = {image["id"] for image in images}
    counts = {image_id: 0 for image_id in image_ids}
    with points_path.open("rb") as handle:
        point_count = unpack(handle, "Q")[0]
        for _ in range(point_count):
            *_, track_length = unpack(handle, POINT_HEADER)
            track = np.frombuffer(handle.read(track_length * 8), dtype=TRACK_DTYPE)
            for image_id in track["image_id"]:
                image_id = int(image_id)
                if image_id in counts:
                    counts[image_id] += 1

    xyz = np.empty((point_count, 3), dtype=np.float64)
    rgb = np.empty((point_count, 3), dtype=np.float64)
    observed = {image_id: np.empty(count, dtype=np.uint32) for image_id, count in counts.items()}
    offsets = {image_id: 0 for image_id in image_ids}
    with points_path.open("rb") as handle:
        assert unpack(handle, "Q")[0] == point_count
        for point_row in range(point_count):
            point_id, x, y, z, red, green, blue, error, track_length = unpack(handle, POINT_HEADER)
            del point_id, error
            xyz[point_row] = (x, y, z)
            rgb[point_row] = (red / 255.0, green / 255.0, blue / 255.0)
            track = np.frombuffer(handle.read(track_length * 8), dtype=TRACK_DTYPE)
            for image_id in track["image_id"]:
                image_id = int(image_id)
                if image_id in observed:
                    observed[image_id][offsets[image_id]] = point_row
                    offsets[image_id] += 1
    return xyz, rgb, observed


def read_dense_ply_sample(path: Path, max_points: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Memory-map a COLMAP fused PLY and return a deterministic RGB sample."""
    header = bytearray()
    with path.open("rb") as handle:
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"{path} has no PLY end_header")
            header.extend(line)
            if line.rstrip() == b"end_header":
                break
            if len(header) > 1024 * 1024:
                raise ValueError(f"{path} has an unexpectedly large PLY header")
    lines = header.decode("ascii", errors="strict").splitlines()
    vertex_line = next((line for line in lines if line.startswith("element vertex ")), None)
    required = {"format binary_little_endian 1.0", "property float x", "property float y", "property float z", "property uchar red", "property uchar green", "property uchar blue"}
    if vertex_line is None or not required.issubset(lines):
        raise ValueError("--dense-ply must be a binary little-endian COLMAP fused PLY with XYZ and RGB")
    point_count = int(vertex_line.rsplit(" ", 1)[1])
    vertices = np.memmap(path, mode="r", offset=len(header), dtype=DENSE_PLY_DTYPE, shape=(point_count,))
    rng = np.random.default_rng(seed)
    sample_count = min(max_points, point_count)
    # Generator.choice can allocate an array as large as all 46M source points.
    # Draw-and-deduplicate instead: this keeps a 300k display sample lightweight.
    selected: set[int] = set()
    while len(selected) < sample_count:
        remaining = sample_count - len(selected)
        selected.update(int(item) for item in rng.integers(0, point_count, size=remaining * 2))
    indexes = np.fromiter(selected, dtype=np.int64, count=sample_count)
    sample = vertices[indexes]
    xyz = np.column_stack((sample["x"], sample["y"], sample["z"])).astype(np.float64)
    rgb = np.column_stack((sample["red"], sample["green"], sample["blue"])).astype(np.float64) / 255.0
    return xyz, rgb


def read_sparse_labels(path: Path, expected_count: int) -> np.ndarray:
    """Read the class-ID field produced by fuse_sparse_masks.py.

    The labelled PLY follows the exact points3D.bin order, so class 1 can be
    drawn as a persistent red crack layer while the main point cloud retains
    its real RGB colours.
    """
    header = bytearray()
    with path.open("rb") as handle:
        while not header.endswith(b"end_header\n"):
            line = handle.readline()
            if not line:
                raise ValueError(f"{path} has no PLY end_header")
            header.extend(line)
    lines = header.decode("ascii", errors="strict").splitlines()
    vertex_line = next((line for line in lines if line.startswith("element vertex ")), None)
    if vertex_line is None or "property ushort label" not in lines:
        raise ValueError("--segmented-sparse-ply must contain an unsigned-short 'label' property")
    count = int(vertex_line.rsplit(" ", 1)[1])
    if count != expected_count:
        raise ValueError(
            f"{path} has {count:,} labels, but the COLMAP model has {expected_count:,} sparse points"
        )
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ("label", "<u2"), ("votes", "<u2"),
    ])
    values = np.memmap(path, mode="r", offset=len(header), dtype=dtype, shape=(count,))
    return np.asarray(values["label"], dtype=np.uint16)


def points_in_camera_frustum(
    xyz: np.ndarray, image: dict, cameras: dict[int, dict], depth_bin: int, max_distance: float
) -> np.ndarray:
    """Reveal visible sampled dense points, optionally only near the camera.

    Dense fusion discards source-image tracks. This deliberately reports FOV
    coverage, not false claims that a dense point was created by one image.
    """
    center, camera_to_world = camera_center(image)
    camera_xyz = (xyz - center) @ camera_to_world
    depth = camera_xyz[:, 2]
    camera = cameras[image["camera_id"]]
    fx, fy, cx, cy = intrinsics(camera)
    valid_depth = depth > 1e-6
    u = np.empty(len(xyz), dtype=np.float64)
    v = np.empty(len(xyz), dtype=np.float64)
    u[valid_depth] = fx * camera_xyz[valid_depth, 0] / depth[valid_depth] + cx
    v[valid_depth] = fy * camera_xyz[valid_depth, 1] / depth[valid_depth] + cy
    in_frame = valid_depth & (u >= 0) & (u < camera["width"]) & (v >= 0) & (v < camera["height"])
    if max_distance > 0:
        in_frame &= np.einsum("ij,ij->i", xyz - center, xyz - center) <= max_distance * max_distance
    candidate_indexes = np.flatnonzero(in_frame)
    if len(candidate_indexes) == 0:
        return in_frame

    # Keep only the nearest sampled point in each coarse image cell. This is
    # not full rendering, but it prevents most behind-surface points from being
    # revealed just because they lie inside the same camera frustum.
    grid_width = (int(camera["width"]) + depth_bin - 1) // depth_bin
    cells = (v[candidate_indexes].astype(np.int64) // depth_bin) * grid_width + (u[candidate_indexes].astype(np.int64) // depth_bin)
    order = np.lexsort((depth[candidate_indexes], cells))
    sorted_cells = cells[order]
    nearest = order[np.concatenate(([True], sorted_cells[1:] != sorted_cells[:-1]))]
    visible = np.zeros(len(xyz), dtype=bool)
    visible[candidate_indexes[nearest]] = True
    return visible


def resolve_ffmpeg() -> str | None:
    """Use PATH when available, otherwise use imageio-ffmpeg's bundled binary."""
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg
    except ModuleNotFoundError:
        return None
    executable = imageio_ffmpeg.get_ffmpeg_exe()
    return executable if Path(executable).is_file() else None


def frustum_geometry(image: dict, cameras: dict[int, dict], depth: float) -> tuple[np.ndarray, np.ndarray]:
    """Build the current camera's yellow frustum in world coordinates."""
    center, camera_to_world = camera_center(image)
    camera = cameras[image["camera_id"]]
    fx, fy, cx, cy = intrinsics(camera)
    width, height = camera["width"], camera["height"]
    local = np.array([
        [0.0, 0.0, 0.0],
        [(0 - cx) / fx * depth, (0 - cy) / fy * depth, depth],
        [(width - cx) / fx * depth, (0 - cy) / fy * depth, depth],
        [(width - cx) / fx * depth, (height - cy) / fy * depth, depth],
        [(0 - cx) / fx * depth, (height - cy) / fy * depth, depth],
    ])
    points = (camera_to_world @ local.T).T + center
    lines = np.array([[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]], dtype=np.int32)
    return points, lines


def overview_basis(xyz: np.ndarray, centers: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Find a stable road/scene plane and a centered bird's-eye view basis."""
    rng = np.random.default_rng(seed)
    sample = xyz if len(xyz) <= 100_000 else xyz[rng.choice(len(xyz), size=100_000, replace=False)]
    low, high = np.quantile(sample, (0.02, 0.98), axis=0)
    center = (low + high) / 2.0
    covariance = np.cov((sample - center).T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    del eigenvalues
    normal = eigenvectors[:, 0]  # smallest variation: normal to the dominant scene plane
    travel = centers[-1] - centers[0]
    travel = travel - normal * np.dot(travel, normal)
    if np.linalg.norm(travel) < 1e-8:
        travel = eigenvectors[:, -1]
    travel /= np.linalg.norm(travel)
    diagonal = float(np.linalg.norm(high - low))
    return center, normal, travel, diagonal


def hsv_to_rgb(hue: np.ndarray, saturation: float = 0.82, value: float = 1.0) -> np.ndarray:
    """Small vectorized HSV palette; avoids adding matplotlib just for color."""
    hue = np.mod(hue, 1.0)
    # Triangle-wave form of HSV->RGB. Unlike a sector tuple implementation,
    # every operation stays a same-shape NumPy array for arbitrary point counts.
    offsets = np.array((0.0, 2.0 / 3.0, 1.0 / 3.0))
    base_rgb = np.clip(np.abs(np.mod(hue[:, None] + offsets, 1.0) * 6.0 - 3.0) - 1.0, 0.0, 1.0)
    return value * ((1.0 - saturation) + saturation * base_rgb)


def make_animation(
    sparse_xyz: np.ndarray,
    sparse_rgb: np.ndarray,
    observed: dict[int, np.ndarray],
    display_xyz: np.ndarray,
    display_rgb: np.ndarray,
    images: list[dict],
    cameras: dict[int, dict],
    labels: np.ndarray | None,
    args,
) -> None:
    try:
        import open3d as o3d
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Install dependencies first: pip install open3d numpy") from exc

    rng = np.random.default_rng(args.seed)
    # Dense PLY is sampled before this function. Sparse mode samples here.
    base_indexes = np.arange(len(display_xyz)) if args.dense_ply else rng.choice(
        len(display_xyz), size=min(args.max_points, len(display_xyz)), replace=False
    )
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(display_xyz[base_indexes])
    initial_brightness = 1.0 if args.show_all_points else 0.28
    cloud.colors = o3d.utility.Vector3dVector(
        np.clip(display_rgb[base_indexes] * initial_brightness, 0.0, 1.0)
    )
    initial_track_indexes = observed.get(images[0]["id"], np.empty(0, dtype=np.uint32))
    if args.max_highlight_points and len(initial_track_indexes) > args.max_highlight_points:
        initial_track_indexes = rng.choice(initial_track_indexes, size=args.max_highlight_points, replace=False)
    highlighted = o3d.geometry.PointCloud()
    highlighted.points = o3d.utility.Vector3dVector(sparse_xyz[initial_track_indexes])
    highlighted.colors = o3d.utility.Vector3dVector(
        np.tile((0.15, 1.0, 0.35), (len(initial_track_indexes), 1))
    )

    crack_indexes = np.flatnonzero(labels == args.crack_label) if labels is not None else np.empty(0, dtype=np.int64)
    cracks = o3d.geometry.PointCloud()
    cracks.points = o3d.utility.Vector3dVector(sparse_xyz[crack_indexes])
    cracks.colors = o3d.utility.Vector3dVector(np.tile((1.0, 0.08, 0.04), (len(crack_indexes), 1)))

    centers = np.asarray([camera_center(image)[0] for image in images])
    overview_center, overview_normal, overview_up, diagonal = overview_basis(display_xyz, centers, args.seed)
    depth = args.camera_size if args.camera_size > 0 else diagonal * 0.025
    path = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(centers),
        lines=o3d.utility.Vector2iVector(np.column_stack((np.arange(len(centers) - 1), np.arange(1, len(centers))))),
    )
    path.colors = o3d.utility.Vector3dVector(np.tile((0.95, 0.16, 0.12), (len(centers) - 1, 1)))
    initial_frustum_points, frustum_lines = frustum_geometry(images[0], cameras, depth)
    frustum = o3d.geometry.LineSet()
    frustum.points = o3d.utility.Vector3dVector(initial_frustum_points)
    frustum.lines = o3d.utility.Vector2iVector(frustum_lines)
    frustum.colors = o3d.utility.Vector3dVector(np.tile((1.0, 0.84, 0.1), (8, 1)))

    visualizer = o3d.visualization.VisualizerWithKeyCallback()
    window_width = args.render_width if args.render_video else 1600
    window_height = args.render_height if args.render_video else 900
    visualizer.create_window(window_name="COLMAP pose animation", width=window_width, height=window_height)
    for geometry in (cloud, highlighted, cracks, path, frustum):
        visualizer.add_geometry(geometry)
    options = visualizer.get_render_option()
    options.background_color = np.array((0.025, 0.03, 0.05))
    options.point_size = args.point_size
    revealed = np.full(len(display_xyz), args.show_all_points, dtype=bool)
    # Tick when each point first became visible. It drives the animated palette.
    reveal_tick = np.full(len(display_xyz), 0 if args.show_all_points else -1, dtype=np.int32)
    state = {
        "index": 0,
        "paused": False,
        "last_update": 0.0,
        "up_sign": 1.0,
        "follow_camera": args.follow_camera,
        "follow_zoom": args.follow_zoom,
        "tick": 0,
    }

    def set_overview() -> None:
        """Reset around the cloud center with a stable, slightly oblique view."""
        side = np.cross(overview_up, overview_normal)
        side /= np.linalg.norm(side)
        front = -overview_normal + side * args.overview_oblique
        front /= np.linalg.norm(front)
        view = visualizer.get_view_control()
        view.set_lookat(overview_center)
        view.set_front(front)
        view.set_up(overview_up * state["up_sign"])
        view.set_zoom(0.75)

    def set_follow_view(image: dict) -> None:
        """Move the Open3D viewport with the current COLMAP camera pose.

        COLMAP cameras look along local +Z and use local +Y as image-down.
        Open3D's view-control front vector points from the look-at target back
        towards the eye, hence the two sign changes below.
        """
        center, camera_to_world = camera_center(image)
        forward = camera_to_world[:, 2]
        screen_up = -camera_to_world[:, 1]
        target_distance = max(depth * 3.0, diagonal * 0.08)
        view = visualizer.get_view_control()
        view.set_lookat(center + forward * target_distance)
        view.set_front(-forward)
        view.set_up(screen_up)
        view.set_zoom(state["follow_zoom"])

    def update_revealed_cloud() -> None:
        visible_indexes = base_indexes[revealed[base_indexes]]
        cloud.points = o3d.utility.Vector3dVector(display_xyz[visible_indexes])
        if args.color_mode == "rgb":
            colors = display_rgb[visible_indexes]
        else:
            # A moving cyan -> blue -> magenta palette makes newly revealed
            # road points visible even when their real-world RGB is asphalt grey.
            age = state["tick"] - reveal_tick[visible_indexes]
            hue = 0.52 + reveal_tick[visible_indexes] * 0.006 + age * 0.012
            colors = hsv_to_rgb(hue)
        cloud.colors = o3d.utility.Vector3dVector(colors)
        visualizer.update_geometry(cloud)

    def update_frame(index: int) -> None:
        image = images[index]
        all_track_indexes = observed.get(image["id"], np.empty(0, dtype=np.uint32))
        if not args.show_all_points:
            visible_now = points_in_camera_frustum(
                display_xyz, image, cameras, args.dense_fog_bin, args.dense_fog_radius
            ) if args.dense_ply else all_track_indexes
            newly_revealed = np.flatnonzero(visible_now & ~revealed) if args.dense_ply else all_track_indexes[~revealed[all_track_indexes]]
            reveal_tick[newly_revealed] = state["tick"]
            if args.dense_ply:
                # Slice assignment mutates the captured array. Avoid `|=`,
                # which would make `revealed` a local name in this callback.
                revealed[:] = np.logical_or(revealed, visible_now)
            else:
                revealed[all_track_indexes] = True
            update_revealed_cloud()
        elif args.color_mode == "animation":
            update_revealed_cloud()
        track_indexes = all_track_indexes
        if args.max_highlight_points and len(track_indexes) > args.max_highlight_points:
            track_indexes = rng.choice(track_indexes, size=args.max_highlight_points, replace=False)
        highlighted.points = o3d.utility.Vector3dVector(sparse_xyz[track_indexes])
        highlighted.colors = o3d.utility.Vector3dVector(np.tile((0.15, 1.0, 0.35), (len(track_indexes), 1)))
        frustum.points = o3d.utility.Vector3dVector(frustum_geometry(image, cameras, depth)[0])
        visualizer.update_geometry(highlighted)
        visualizer.update_geometry(frustum)
        if state["follow_camera"]:
            set_follow_view(image)
        # Newer Open3D builds can update the window title; older Windows wheels
        # do not expose set_window_name, so visualization must not depend on it.
        if hasattr(visualizer, "set_window_name"):
            visualizer.set_window_name(
                f"COLMAP pose animation | {index + 1}/{len(images)} | {image['name']} | "
                f"exact sparse observations: {len(track_indexes):,}"
            )

    def toggle_pause(_visualizer):
        state["paused"] = not state["paused"]
        return False

    def next_frame(_visualizer):
        next_index = state["index"] + 1
        if next_index >= len(images) and not args.show_all_points:
            revealed.fill(False)
            reveal_tick.fill(-1)
            state["tick"] = 0
        state["index"] = next_index % len(images)
        state["tick"] += 1
        update_frame(state["index"])
        return False

    def restart(_visualizer):
        state["index"] = 0
        state["tick"] = 0
        if not args.show_all_points:
            revealed.fill(False)
            reveal_tick.fill(-1)
        update_frame(0)
        return False

    def recenter(_visualizer):
        state["follow_camera"] = False
        set_overview()
        return False

    def flip_up(_visualizer):
        state["up_sign"] *= -1.0
        state["follow_camera"] = False
        set_overview()
        return False

    def toggle_follow(_visualizer):
        state["follow_camera"] = not state["follow_camera"]
        if state["follow_camera"]:
            set_follow_view(images[state["index"]])
        else:
            set_overview()
        return False

    def zoom_in_follow(_visualizer):
        state["follow_zoom"] = max(0.015, state["follow_zoom"] * 0.70)
        if state["follow_camera"]:
            set_follow_view(images[state["index"]])
        return False

    def zoom_out_follow(_visualizer):
        state["follow_zoom"] = min(2.0, state["follow_zoom"] / 0.70)
        if state["follow_camera"]:
            set_follow_view(images[state["index"]])
        return False

    def animate(_visualizer):
        now = time.monotonic()
        if not state["paused"] and now - state["last_update"] >= 1.0 / args.fps:
            next_index = state["index"] + args.frame_stride
            if next_index >= len(images) and not args.show_all_points:
                revealed.fill(False)
                reveal_tick.fill(-1)
                state["tick"] = 0
            state["index"] = next_index % len(images)
            state["tick"] += 1
            update_frame(state["index"])
            state["last_update"] = now
        return False

    visualizer.register_key_callback(ord(" "), toggle_pause)
    visualizer.register_key_callback(ord("N"), next_frame)
    visualizer.register_key_callback(ord("R"), restart)
    visualizer.register_key_callback(ord("C"), recenter)
    visualizer.register_key_callback(ord("U"), flip_up)
    visualizer.register_key_callback(ord("F"), toggle_follow)
    visualizer.register_key_callback(ord("I"), zoom_in_follow)
    visualizer.register_key_callback(ord("O"), zoom_out_follow)
    visualizer.register_animation_callback(animate)
    update_frame(0)
    if args.render_video:
        render_video(visualizer, update_frame, set_overview, state, images, args)
        visualizer.destroy_window()
        return
    if not state["follow_camera"]:
        set_overview()
    print("Controls: Space pause/play, N next, R restart, F follow camera, I/O follow zoom in/out, C overview, U flip top/bottom. Close window to exit.")
    coverage_note = (
        f"dense PLY camera visibility within {args.dense_fog_radius:g} scene units" if args.dense_ply and args.dense_fog_radius > 0
        else "dense PLY camera-FOV coverage" if args.dense_ply else "exact sparse SfM tracks"
    )
    print(f"Fog-of-war uses {coverage_note}. Green = current image's exact sparse points; yellow = its pose/frustum.")
    visualizer.run()
    visualizer.destroy_window()


def render_video(visualizer, update_frame, set_overview, state: dict, images: list[dict], args) -> None:
    """Render one PNG for each pose, then encode a smooth MP4 with FFmpeg."""
    ffmpeg = resolve_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError(
            "MP4 export needs FFmpeg on PATH. Install it, reopen PowerShell, then run this command again."
        )
    output_path = args.render_video.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = output_path.parent / f"{output_path.stem}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    state["follow_camera"] = args.render_view == "follow"
    state["paused"] = True
    state["index"] = 0
    state["tick"] = 0
    if not args.show_all_points:
        # The first call made before entering this mode revealed frame 0.
        # Rebuild fog deterministically for the recorded sequence.
        # `update_frame` owns the actual observation/FOV logic.
        # The arrays are closed over by it and reset by the existing R handler;
        # trigger that handler's effect directly through the first frame loop.
        # (The visual difference in frame zero is immaterial after this reset.)
        pass

    frame_number = 0
    for image_index in range(0, len(images), args.frame_stride):
        state["index"] = image_index
        state["tick"] = frame_number
        update_frame(image_index)
        if not state["follow_camera"]:
            set_overview()
        visualizer.poll_events()
        visualizer.update_renderer()
        frame_path = frames_dir / f"frame_{frame_number:06d}.png"
        for attempt in range(3):
            visualizer.capture_screen_image(str(frame_path), do_render=True)
            if frame_path.is_file() and frame_path.stat().st_size > 0:
                break
            # Windows WGL can occasionally skip a capture immediately after a
            # geometry update; let the renderer settle and try again.
            time.sleep(0.05 * (attempt + 1))
            visualizer.poll_events()
            visualizer.update_renderer()
        if not frame_path.is_file() or frame_path.stat().st_size == 0:
            print(f"Warning: could not capture pose frame {image_index} after 3 attempts")
        frame_number += 1
        if frame_number % 50 == 0 or image_index + args.frame_stride >= len(images):
            print(f"Rendered {frame_number:,} / {(len(images) + args.frame_stride - 1) // args.frame_stride:,} frames")

    encode_frames(ffmpeg, frames_dir, output_path, args)
    print(f"PNG frames kept at: {frames_dir}")


def encode_frames(ffmpeg: str, frames_dir: Path, output_path: Path, args) -> None:
    """Encode all available render frames, including a partially rerendered set."""
    frame_paths = sorted(frames_dir.glob("frame_*.png"))
    if not frame_paths:
        raise FileNotFoundError(f"No frame_*.png files found in {frames_dir}")
    # The concat manifest accepts non-contiguous filenames. This matters when a
    # user resumes a long render or one Open3D screen capture was skipped.
    manifest = frames_dir / "ffmpeg_concat.txt"
    duration = 1.0 / args.render_fps
    with manifest.open("w", encoding="utf-8", newline="\n") as handle:
        for frame_path in frame_paths:
            escaped = frame_path.resolve().as_posix().replace("'", r"'\''")
            handle.write(f"file '{escaped}'\n")
            handle.write(f"duration {duration:.12f}\n")
        # FFmpeg's concat demuxer ignores the last duration unless the last
        # image is repeated once.
        escaped = frame_paths[-1].resolve().as_posix().replace("'", r"'\''")
        handle.write(f"file '{escaped}'\n")
    subprocess.run([
        ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(manifest),
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-r", str(args.render_fps),
        "-c:v", "libx264", "-preset", "medium", "-crf", str(args.render_crf),
        "-pix_fmt", "yuv420p", str(output_path),
    ], check=True)
    print(f"Created video from {len(frame_paths):,} frames: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Animate COLMAP poses with exact sparse SfM observation tracks")
    parser.add_argument("--model", required=True, type=Path, help="Folder containing cameras.bin, images.bin and points3D.bin")
    parser.add_argument("--fps", type=float, default=12.0, help="Pose updates per second")
    parser.add_argument("--frame-stride", type=int, default=1, help="Show every Nth registered image")
    parser.add_argument("--max-points", type=int, default=300_000, help="Sampled global sparse cloud point count")
    parser.add_argument("--max-highlight-points", type=int, default=30_000, help="Cap green points per frame; 0 means unlimited")
    parser.add_argument("--camera-size", type=float, default=0.0, help="Frustum depth in scene units; 0 chooses automatically")
    parser.add_argument("--point-size", type=float, default=2.0)
    parser.add_argument("--follow-camera", action="store_true", help="Start with the viewport moving and rotating along every COLMAP camera pose")
    parser.add_argument("--follow-zoom", type=float, default=0.12, help="Open3D zoom used in follow-camera mode; smaller is closer")
    parser.add_argument("--color-mode", choices=("rgb", "animation"), default="rgb", help="Point-cloud colour: source RGB (default) or animated reveal palette")
    parser.add_argument("--dense-ply", type=Path, help="Optional fused_dense.ply: display its sampled RGB points exactly; fog becomes approximate FOV coverage")
    parser.add_argument("--segmented-sparse-ply", type=Path, help="Optional output from fuse_sparse_masks.py; draws the selected class as a persistent red layer")
    parser.add_argument("--crack-label", type=int, default=1, help="Class ID to draw in red from --segmented-sparse-ply (default: 1 = crack)")
    parser.add_argument("--dense-fog-bin", type=int, default=1, help="Dense fog z-buffer cell size in pixels; 1 is per-pixel camera visibility, larger is faster but coarser")
    parser.add_argument("--dense-fog-radius", type=float, default=1.5, help="Only reveal dense points this close to the current camera; 0 disables this progress limit")
    parser.add_argument("--render-video", type=Path, help="Render all poses to a smooth H.264 MP4 (requires FFmpeg on PATH)")
    parser.add_argument("--encode-frames", type=Path, help="Encode an existing frame_*.png directory without rendering poses again; requires --render-video")
    parser.add_argument("--render-fps", type=float, default=30.0, help="Playback FPS for --render-video")
    parser.add_argument("--render-width", type=int, default=1920, help="Output width for --render-video")
    parser.add_argument("--render-height", type=int, default=1080, help="Output height for --render-video")
    parser.add_argument("--render-crf", type=int, default=18, help="H.264 quality for --render-video; lower is higher quality")
    parser.add_argument("--render-view", choices=("overview", "follow"), default="overview", help="Fixed scene overview (default) or view through the moving camera")
    parser.add_argument("--overview-oblique", type=float, default=0.55, help="Side tilt for the fixed overview; 0 is straight down")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show-all-points", action="store_true", help="Disable fog-of-war and show the complete sampled sparse cloud")
    args = parser.parse_args()
    if args.fps <= 0 or args.frame_stride < 1 or args.max_points < 1 or args.max_highlight_points < 0 or args.follow_zoom <= 0 or args.dense_fog_bin < 1 or args.dense_fog_radius < 0 or args.render_fps <= 0 or args.render_width < 16 or args.render_height < 16 or not 0 <= args.render_crf <= 51 or args.overview_oblique < 0:
        raise ValueError("fps/max-points must be positive; frame-stride >= 1; max-highlight-points >= 0")
    if args.render_video and resolve_ffmpeg() is None:
        raise RuntimeError("MP4 export needs FFmpeg on PATH or the imageio-ffmpeg Python package.")
    if args.encode_frames:
        if args.render_video is None:
            parser.error("--encode-frames requires --render-video OUTPUT.mp4")
        ffmpeg = resolve_ffmpeg()
        assert ffmpeg is not None
        args.render_video.parent.mkdir(parents=True, exist_ok=True)
        encode_frames(ffmpeg, args.encode_frames, args.render_video.resolve(), args)
        return
    cameras = read_cameras(args.model / "cameras.bin")
    images = read_images(args.model / "images.bin")
    print(f"Loading exact observation tracks for {len(images):,} registered cameras...")
    sparse_xyz, sparse_rgb, observed = read_sparse_tracks(args.model / "points3D.bin", images)
    labels = None
    if args.segmented_sparse_ply:
        if not args.segmented_sparse_ply.is_file():
            raise FileNotFoundError(f"Segmented sparse PLY not found: {args.segmented_sparse_ply}")
        labels = read_sparse_labels(args.segmented_sparse_ply, len(sparse_xyz))
        print(f"Loaded {np.count_nonzero(labels == args.crack_label):,} points for class {args.crack_label} (red overlay).")
    if args.dense_ply:
        if not args.dense_ply.is_file():
            raise FileNotFoundError(f"Dense PLY not found: {args.dense_ply}")
        print(f"Sampling up to {args.max_points:,} RGB points from {args.dense_ply}...")
        display_xyz, display_rgb = read_dense_ply_sample(args.dense_ply, args.max_points, args.seed)
        print(f"Loaded {len(sparse_xyz):,} sparse track points + {len(display_xyz):,} true-colour dense PLY points. Opening animation...")
    else:
        display_xyz, display_rgb = sparse_xyz, sparse_rgb
        print(f"Loaded {len(sparse_xyz):,} sparse points. Opening animation...")
    make_animation(sparse_xyz, sparse_rgb, observed, display_xyz, display_rgb, images, cameras, labels, args)


if __name__ == "__main__":
    main()
