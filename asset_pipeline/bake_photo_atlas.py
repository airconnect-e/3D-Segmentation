"""Photo-texture one object mesh into a single large UV atlas on the GPU.

``blender_clean_uv_bake.py`` gets texel positions out of Cycles, which holds
several full-atlas float images at once plus its own per-pixel bake records. At
16K (268 million texels) that does not fit a 32 GB machine. This script keeps
only the texels inside UV islands, rasterises them on the GPU, and projects the
undistorted COLMAP photographs straight onto them:

    UV mesh -> UV rasterisation (position, normal per texel)
         -> ray-cast depth per camera, plus PatchMatch depth if given (occlusion)
         -> best-view-weighted photo projection
         -> per-frame exposure gain + robust re-weighting
         -> pull-push gutter fill -> OBJ + MTL + BaseColor PNG, GLB (JPEG)

The mesh must be in COLMAP world coordinates and already carry one UV atlas,
as ``blender_uv_unwrap.py`` writes it. ``--dense`` must be the workspace
``image_undistorter`` wrote, so every camera is PINHOLE and no distortion model
is needed here.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as tnf
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))

from colmap_model import Camera, Frame, read_cameras, read_frames  # noqa: E402
from upright import camera_up, refine_up  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mesh", type=Path, required=True,
                        help="UV-unwrapped OBJ in COLMAP world coordinates.")
    parser.add_argument("--dense", type=Path, required=True,
                        help="image_undistorter workspace holding images/ and sparse/.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--texture-size", type=int, default=16384,
                        choices=(2048, 4096, 8192, 16384))
    parser.add_argument("--min-angle-deg", type=float, default=80.0,
                        help="Widest surface-to-view angle still accepted.")
    parser.add_argument("--cosine-exponent", type=float, default=4.0)
    parser.add_argument(
        "--keep-ratio", type=float, default=0.5,
        help="Blend only views whose weight is at least this fraction of the "
             "texel's best view. Averaging every view that sees a texel blurs "
             "it by the residual pose and surface error; 1.0 is pure best-view.",
    )
    parser.add_argument(
        "--robust-sigma", type=float, default=0.08,
        help="Linear-RGB distance at which a view that disagrees with the blend "
             "loses most of its weight. Suppresses people and other transients "
             "the mesh never contained. Zero skips the extra pass, and with it "
             "the per-frame exposure gain matching.",
    )
    parser.add_argument("--depth-scale", type=float, default=0.5,
                        help="Resolution of the occlusion depth maps relative to the photos.")
    parser.add_argument("--depth-tolerance", type=float, default=0.01,
                        help="Relative depth slack before a texel counts as hidden.")
    parser.add_argument(
        "--mvs", type=Path, default=None,
        help="PatchMatch workspace (stereo/depth_maps, sparse/) of the same model. Its "
             "geometric depth maps join the occlusion test, so leaves, cables and door "
             "edges the mesh lost still hide what is behind them in that photo.",
    )
    parser.add_argument("--mvs-tolerance", type=float, default=0.05,
                        help="Relative depth by which an MVS surface must lie in front "
                             "of a texel to hide it.")
    parser.add_argument("--border-margin", type=int, default=8)
    parser.add_argument("--exclude", default="",
                        help="Regex of image names to leave out of the projection.")
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=16_000_000,
                        help="Texels processed per GPU step.")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument(
        "--no-upright", action="store_true",
        help="Export in raw COLMAP coordinates instead of a Y-up frame whose "
             "ground sits at y=0.",
    )
    args = parser.parse_args()
    if not 0.0 < args.min_angle_deg < 90.0:
        parser.error("--min-angle-deg must be between 0 and 90")
    if not 0.0 < args.keep_ratio <= 1.0:
        parser.error("--keep-ratio must be in (0, 1]")
    if args.frame_stride < 1 or args.chunk < 1_000_000:
        parser.error("Invalid --frame-stride or --chunk")
    args.mesh = args.mesh.resolve()
    args.dense = args.dense.resolve()
    args.output_dir = args.output_dir.resolve()
    for label, path in (("--mesh", args.mesh), ("--dense images", args.dense / "images"),
                        ("--dense sparse", args.dense / "sparse")):
        if not path.exists():
            parser.error(f"{label} does not exist: {path}")
    if args.mvs is not None:
        args.mvs = args.mvs.resolve()
        for sub in ("stereo/depth_maps", "sparse"):
            if not (args.mvs / sub).exists():
                parser.error(f"--mvs has no {sub}: {args.mvs}")
    if not 0.0 < args.mvs_tolerance < 1.0:
        parser.error("--mvs-tolerance must be in (0, 1)")
    return args


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def srgb_to_linear(values: torch.Tensor) -> torch.Tensor:
    return torch.where(
        values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055).clamp_min(0) ** 2.4
    )


def linear_to_srgb(values: torch.Tensor) -> torch.Tensor:
    values = values.clamp(0.0, 1.0)
    return torch.where(
        values <= 0.0031308, values * 12.92, 1.055 * values ** (1.0 / 2.4) - 0.055
    )


def rasterize_uv(
    uv_px: torch.Tensor, size: int, budget: int = 32_000_000
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rasterise UV triangles, returning per-texel face id and barycentrics.

    A texel belongs to a triangle when its centre lies inside it. Each face's
    texel bounding box is enumerated directly, so the work is proportional to
    the covered area rather than to faces times atlas size.
    """
    device = uv_px.device
    face_map = torch.full((size * size,), -1, dtype=torch.int32, device=device)
    bary = torch.zeros((size * size, 2), dtype=torch.float32, device=device)

    xs, ys = uv_px[..., 0], uv_px[..., 1]
    x0 = torch.ceil(xs.min(1).values - 0.5).clamp(0, size - 1).long()
    x1 = torch.floor(xs.max(1).values - 0.5).clamp(0, size - 1).long()
    y0 = torch.ceil(ys.min(1).values - 0.5).clamp(0, size - 1).long()
    y1 = torch.floor(ys.max(1).values - 0.5).clamp(0, size - 1).long()
    width = (x1 - x0 + 1).clamp_min(0)
    height = (y1 - y0 + 1).clamp_min(0)
    ax, ay = xs[:, 0], ys[:, 0]
    bx, by = xs[:, 1], ys[:, 1]
    cx, cy = xs[:, 2], ys[:, 2]
    denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    counts = torch.where(denom.abs() > 1e-12, width * height, torch.zeros_like(width))
    cumulative = counts.cumsum(0)

    eps = 1e-5
    start = 0
    face_count = uv_px.shape[0]
    while start < face_count:
        base = int(cumulative[start - 1]) if start else 0
        stop = int(torch.searchsorted(cumulative, base + budget, right=True))
        stop = min(max(stop, start + 1), face_count)
        ids = torch.arange(start, stop, device=device)
        n = counts[start:stop]
        total = int(n.sum())
        start = stop
        if total == 0:
            continue
        face = torch.repeat_interleave(ids, n)
        local = torch.arange(total, device=device) - torch.repeat_interleave(n.cumsum(0) - n, n)
        w = width[face]
        tx = x0[face] + local % w
        ty = y0[face] + local // w
        px = tx.float() + 0.5
        py = ty.float() + 0.5
        d = denom[face]
        l0 = ((by[face] - cy[face]) * (px - cx[face]) + (cx[face] - bx[face]) * (py - cy[face])) / d
        l1 = ((cy[face] - ay[face]) * (px - cx[face]) + (ax[face] - cx[face]) * (py - cy[face])) / d
        inside = (l0 >= -eps) & (l1 >= -eps) & (1.0 - l0 - l1 >= -eps)
        target = ty[inside] * size + tx[inside]
        face_map[target] = face[inside].int()
        bary[target] = torch.stack((l0[inside], l1[inside]), dim=1)
    return face_map, bary


def texel_geometry(
    face_map: torch.Tensor,
    bary: torch.Tensor,
    vertices: torch.Tensor,
    faces: torch.Tensor,
    vertex_normals: torch.Tensor,
    chunk: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Interpolate world position and normal for every covered texel."""
    covered = torch.nonzero(face_map >= 0).squeeze(1)
    count = covered.numel()
    positions = torch.empty((count, 3), dtype=torch.float32, device=vertices.device)
    normals = torch.empty((count, 3), dtype=torch.float16, device=vertices.device)
    for start in range(0, count, chunk):
        index = covered[start:start + chunk]
        triangle = faces[face_map[index].long()]
        b = bary[index]
        w0, w1 = b[:, :1], b[:, 1:]
        w2 = 1.0 - w0 - w1
        positions[start:start + chunk] = (
            vertices[triangle[:, 0]] * w0 + vertices[triangle[:, 1]] * w1
            + vertices[triangle[:, 2]] * w2
        )
        normal = (
            vertex_normals[triangle[:, 0]] * w0 + vertex_normals[triangle[:, 1]] * w1
            + vertex_normals[triangle[:, 2]] * w2
        )
        normals[start:start + chunk] = tnf.normalize(normal, dim=1).half()
    return covered.int(), positions, normals


class DepthCaster:
    """Ray-cast the mesh's own depth from each camera, for the occlusion test."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(
            o3d.core.Tensor(vertices.astype(np.float32)),
            o3d.core.Tensor(faces.astype(np.uint32)),
        )
        self._directions: dict[tuple, np.ndarray] = {}

    def render(self, frame: Frame, camera: Camera, scale: float) -> np.ndarray:
        width = max(1, round(camera.width * scale))
        height = max(1, round(camera.height * scale))
        key = (camera.id, width, height)
        if key not in self._directions:
            fx, fy, cx, cy = camera.pinhole()
            u = (np.arange(width) + 0.5) * (camera.width / width)
            v = (np.arange(height) + 0.5) * (camera.height / height)
            uu, vv = np.meshgrid(u, v)
            # z = 1 in camera space, so the ray parameter t is camera depth.
            self._directions[key] = np.stack(
                ((uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)), axis=-1
            ).reshape(-1, 3)
        directions = self._directions[key] @ frame.rotation
        rays = np.empty((len(directions), 6), dtype=np.float32)
        rays[:, :3] = frame.center
        rays[:, 3:] = directions
        hit = self.scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        return hit.reshape(height, width)


def read_colmap_array(path: Path) -> np.ndarray:
    """A COLMAP dense array (depth or normal map) as (height, width[, channels])."""
    with path.open("rb") as handle:
        header = b""
        while header.count(b"&") < 3:
            header += handle.read(1)
        width, height, channels = (int(value) for value in header.split(b"&")[:3])
        data = np.fromfile(handle, dtype=np.float32)
    # Stored channel-major, then row-major.
    data = data.reshape(channels, height, width)
    return data[0] if channels == 1 else data.transpose(1, 2, 0)


class MvsOccluders:
    """PatchMatch depth maps resampled onto the occlusion-depth grid.

    The mesh only hides what it contains. MVS depth also holds the foreground
    Poisson dropped or never closed (leaves near the lens, thin cables, the
    edge of an open door with a hole in it); without it those photos paint
    the occluder onto the surface behind.
    """

    def __init__(self, workspace: Path, tolerance: float, mesh_tolerance: float) -> None:
        self.maps = workspace / "stereo" / "depth_maps"
        self.cameras = read_cameras(workspace / "sparse" / "cameras.bin")
        self.frames = {frame.name: frame for frame in read_frames(workspace / "sparse" / "images.bin")}
        # The projector keeps z <= stored * (1 + mesh_tolerance); an MVS
        # surface hides z > depth / (1 - tolerance). Store the value that makes
        # the first test the second.
        self.scale = 1.0 / ((1.0 - tolerance) * (1.0 + mesh_tolerance))
        self._grids: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def depth(self, frame: Frame, camera: Camera, height: int, width: int) -> np.ndarray | None:
        path = self.maps / f"{frame.name}.geometric.bin"
        mvs_frame = self.frames.get(frame.name)
        if mvs_frame is None or not path.exists():
            return None
        if not (np.allclose(mvs_frame.rotation, frame.rotation, atol=1e-6)
                and np.allclose(mvs_frame.center, frame.center, atol=1e-6)):
            raise ValueError(f"{frame.name}: --mvs pose differs from --dense; not the same model")
        depth = read_colmap_array(path)
        mvs_camera = self.cameras[mvs_frame.camera_id]
        key = (camera.id, mvs_camera.id, height, width, depth.shape)
        if key not in self._grids:
            fx, fy, cx, cy = camera.pinhole()
            mfx, mfy, mcx, mcy = mvs_camera.pinhole()
            # Grid cell centres in photo pixels, as DepthCaster samples them.
            u = (np.arange(width) + 0.5) * (camera.width / width)
            v = (np.arange(height) + 0.5) * (camera.height / height)
            uu, vv = np.meshgrid(u, v)
            # Same pose, so the normalised ray is shared; remap's pixel centres are integers.
            sx = depth.shape[1] / mvs_camera.width
            sy = depth.shape[0] / mvs_camera.height
            map_x = ((uu - cx) / fx * mfx + mcx) * sx - 0.5
            map_y = ((vv - cy) / fy * mfy + mcy) * sy - 0.5
            self._grids[key] = (map_x.astype(np.float32), map_y.astype(np.float32))
        map_x, map_y = self._grids[key]
        resampled = cv2.remap(depth, map_x, map_y, cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        return np.where(resampled > 0, resampled * self.scale, np.inf).astype(np.float32)


def prefetch_images(frames: list[Frame], images_dir: Path, depth: int = 6):
    """Yield (frame, RGB uint8 image) while the next few decode in the background."""

    def load(frame: Frame) -> np.ndarray | None:
        image = cv2.imread(str(images_dir / frame.name), cv2.IMREAD_COLOR)
        return None if image is None else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    with ThreadPoolExecutor(max_workers=4) as pool:
        pending: deque = deque()
        queue = iter(frames)
        for frame in queue:
            pending.append((frame, pool.submit(load, frame)))
            if len(pending) >= depth:
                break
        while pending:
            frame, future = pending.popleft()
            nxt = next(queue, None)
            if nxt is not None:
                pending.append((nxt, pool.submit(load, nxt)))
            yield frame, future.result()


class Projector:
    """Per-camera visibility and weighting for a fixed set of texels."""

    def __init__(self, positions, normals, args, device) -> None:
        self.positions = positions
        self.normals = normals
        self.chunk = args.chunk
        self.min_cosine = math.cos(math.radians(args.min_angle_deg))
        self.exponent = args.cosine_exponent
        self.tolerance = args.depth_tolerance
        self.margin = args.border_margin
        self.device = device

    def samples(self, frame: Frame, camera: Camera, depth: torch.Tensor):
        """Yield (texel index, u, v, weight, footprint) for each visible chunk."""
        device = self.device
        rotation = torch.as_tensor(frame.rotation, dtype=torch.float32, device=device)
        translation = torch.as_tensor(frame.translation, dtype=torch.float32, device=device)
        centre = torch.as_tensor(frame.center, dtype=torch.float32, device=device)
        fx, fy, cx, cy = camera.pinhole()
        focal = 0.5 * (fx + fy)
        width, height = camera.width, camera.height
        depth_h, depth_w = depth.shape
        for start in range(0, self.positions.shape[0], self.chunk):
            points = self.positions[start:start + self.chunk]
            local = torch.addmm(translation, points, rotation.T)
            z = local[:, 2]
            ok = z > 1e-6
            safe = torch.where(ok, z, torch.ones_like(z))
            u = fx * local[:, 0] / safe + cx
            v = fy * local[:, 1] / safe + cy
            ok &= (u >= self.margin) & (u < width - self.margin)
            ok &= (v >= self.margin) & (v < height - self.margin)
            index = torch.nonzero(ok).squeeze(1)
            if not index.numel():
                continue
            u, v, z = u[index], v[index], z[index]
            ray = centre - points[index]
            distance = ray.norm(dim=1).clamp_min(1e-12)
            cosine = (self.normals[start:start + self.chunk][index].float() * ray).sum(1) / distance
            keep = cosine >= self.min_cosine
            du = (u * (depth_w / width)).long().clamp_(0, depth_w - 1)
            dv = (v * (depth_h / height)).long().clamp_(0, depth_h - 1)
            surface = depth[dv, du].float()
            # A miss (inf) is a silhouette texel the ray grazed past; keep it.
            keep &= ~torch.isfinite(surface) | (z <= surface * (1.0 + self.tolerance))
            if not keep.any():
                continue
            index, u, v = index[keep], u[keep], v[keep]
            distance, cosine = distance[keep], cosine[keep]
            # cos^n favours head-on views; (f / d)^2 is the photo's sampling
            # density on the surface, so a closer or longer-lens view wins.
            weight = cosine ** self.exponent * (focal / distance) ** 2
            yield index + start, u, v, weight, distance / focal


def sample_colour(image: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Bilinear lookup in a (1, 3, H, W) image at COLMAP pixel coordinates."""
    height, width = image.shape[-2:]
    grid = torch.stack((u * (2.0 / width) - 1.0, v * (2.0 / height) - 1.0), dim=1)
    out = tnf.grid_sample(
        image, grid.view(1, 1, -1, 2), mode="bilinear",
        padding_mode="border", align_corners=False,
    )
    return out.view(3, -1).T


def pull_push(colour: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Fill every texel outside ``mask`` from a coverage-weighted image pyramid.

    ``colour`` is (3, H, W) and is filled in place. Gutters and the rare island
    texel no camera saw take the average of their nearest photographed texels,
    so bilinear filtering and mipmaps never pull in black.
    """
    weight = mask[None, None].float()
    level_colour = tnf.avg_pool2d((colour * mask)[None], 2)
    level_weight = tnf.avg_pool2d(weight, 2)
    del weight
    pyramid = [(level_colour, level_weight)]
    while level_colour.shape[-1] > 1:
        level_colour = tnf.avg_pool2d(level_colour, 2)
        level_weight = tnf.avg_pool2d(level_weight, 2)
        pyramid.append((level_colour, level_weight))
    fill = pyramid[-1][0] / pyramid[-1][1].clamp_min(1e-12)
    for level_colour, level_weight in reversed(pyramid[:-1]):
        up = tnf.interpolate(fill, size=level_colour.shape[-2:], mode="bilinear", align_corners=False)
        fill = torch.where(level_weight > 0, level_colour / level_weight.clamp_min(1e-12), up)
    del pyramid
    up = tnf.interpolate(fill, size=colour.shape[-2:], mode="bilinear", align_corners=False)[0]
    missing = ~mask
    for channel in range(3):
        colour[channel][missing] = up[channel][missing]
    return colour


def upright_transform(
    frames: list[Frame], vertices: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    """4x4 matrix taking COLMAP world to a Y-up frame with the ground at y=0.

    Up is the cameras' mean up axis refined against the mesh's own level and
    plumb surfaces (upright.py). The longest horizontal extent becomes +X.
    """
    corners = vertices[faces]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(cross, axis=1)
    valid = area > 0
    up, score, camera_score = refine_up(
        camera_up(np.array([frame.rotation for frame in frames])),
        cross[valid] / area[valid, None], area[valid],
    )
    log(f"Up axis: level/plumb surface {camera_score:.1%} -> {score:.1%}")
    centred = vertices - vertices.mean(axis=0)
    horizontal = centred - np.outer(centred @ up, up)
    _, _, vt = np.linalg.svd(horizontal[:: max(1, len(horizontal) // 200_000)], full_matrices=False)
    x_axis = vt[0] - (vt[0] @ up) * up
    x_axis /= np.linalg.norm(x_axis)
    z_axis = np.cross(x_axis, up)
    rotation = np.stack((x_axis, up, z_axis))
    rotated = vertices @ rotation.T
    low, high = rotated.min(axis=0), rotated.max(axis=0)
    offset = -np.array([(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2])
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = offset
    return matrix


def write_obj(path: Path, texture_name: str, vertices, normals, uvs, faces) -> None:
    material = path.with_suffix(".mtl")
    material.write_text(
        "newmtl baked\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nd 1\nillum 1\n"
        f"map_Kd {texture_name}\n",
        encoding="ascii",
    )
    with path.open("w", encoding="ascii", newline="\n") as handle:
        handle.write(f"mtllib {material.name}\n")
        np.savetxt(handle, vertices, fmt="v %.6f %.6f %.6f")
        np.savetxt(handle, uvs, fmt="vt %.7f %.7f")
        np.savetxt(handle, normals, fmt="vn %.4f %.4f %.4f")
        handle.write("usemtl baked\n")
        one = faces + 1
        np.savetxt(handle, np.repeat(one, 3, axis=1), fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")


def write_glb(path: Path, vertices, normals, uvs, faces, jpeg_path: Path) -> None:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    # Opening the JPEG keeps its format, so trimesh embeds JPEG instead of a
    # 16K PNG several times the size.
    image = Image.open(jpeg_path)
    # Double-sided: a photogrammetry surface has holes, and through them a
    # viewer would otherwise cull the far side and show nothing.
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=image, metallicFactor=0.0, roughnessFactor=0.85, doubleSided=True
    )
    mesh = trimesh.Trimesh(
        vertices=vertices, faces=faces, vertex_normals=normals,
        visual=trimesh.visual.TextureVisuals(uv=uvs, material=material), process=False,
    )
    mesh.export(path)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("bake_photo_atlas.py needs a CUDA GPU")
    device = torch.device("cuda")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    expected = [out / name for name in (
        "model.obj", "model.mtl", "BaseColor.png", "BaseColor.jpg", "model.glb", "bake_summary.json",
    )]
    existing = [path for path in expected if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing outputs: {existing}")
    size = args.texture_size
    started = time.time()

    # trimesh splits OBJ vertices at UV seams, so each vertex has exactly one UV.
    mesh = trimesh.load(args.mesh, process=False, force="mesh")
    uvs = getattr(mesh.visual, "uv", None)
    if uvs is None or len(uvs) != len(mesh.vertices):
        raise RuntimeError(f"{args.mesh} carries no per-vertex UVs; run blender_uv_unwrap.py first")
    uvs = np.asarray(uvs, dtype=np.float64)
    out_vertices = np.asarray(mesh.vertices, dtype=np.float64)
    uv_faces = np.asarray(mesh.faces, dtype=np.int64)
    out_normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    vertices, faces = out_vertices, uv_faces
    area = float(mesh.area)
    log(f"Mesh: {len(vertices):,} vertices, {len(faces):,} faces, area {area:.4f} u^2")
    outside = float(((uvs < 0.0) | (uvs > 1.0)).any(axis=1).mean())
    if outside > 0.0:
        raise RuntimeError(f"{outside:.2%} of UVs fall outside the unit square")

    # Image row 0 is the top of the texture, which is v = 1 in OBJ/glTF terms.
    uv_px = np.stack((uvs[:, 0] * size, (1.0 - uvs[:, 1]) * size), axis=1)
    uv_tri = torch.as_tensor(uv_px[uv_faces], dtype=torch.float32, device=device)
    log("Rasterising the UV atlas")
    face_map, bary = rasterize_uv(uv_tri, size)
    del uv_tri
    covered, positions, normals = texel_geometry(
        face_map, bary,
        torch.as_tensor(out_vertices, dtype=torch.float32, device=device),
        torch.as_tensor(uv_faces, dtype=torch.int64, device=device),
        torch.as_tensor(out_normals, dtype=torch.float32, device=device),
        args.chunk,
    )
    del face_map, bary
    torch.cuda.empty_cache()
    texel_count = covered.numel()
    log(f"  {texel_count:,} texels inside UV islands ({texel_count / size ** 2:.1%} of the atlas)")

    sparse = args.dense / "sparse"
    cameras = read_cameras(sparse / "cameras.bin")
    frames = sorted(read_frames(sparse / "images.bin"), key=lambda frame: frame.name)
    if args.exclude:
        pattern = re.compile(args.exclude)
        frames = [frame for frame in frames if not pattern.search(frame.name)]
    frames = frames[:: args.frame_stride]
    models = {cameras[frame.camera_id].model for frame in frames}
    if models - {"PINHOLE", "SIMPLE_PINHOLE"}:
        raise RuntimeError(f"--dense must hold undistorted PINHOLE cameras, got {sorted(models)}")
    log(f"Ray-casting occlusion depth for {len(frames)} cameras")
    caster = DepthCaster(vertices, faces)
    occluders = (MvsOccluders(args.mvs, args.mvs_tolerance, args.depth_tolerance)
                 if args.mvs is not None else None)
    depths = []
    with_mvs = 0
    for number, frame in enumerate(frames, start=1):
        depth = caster.render(frame, cameras[frame.camera_id], args.depth_scale)
        # Max-pooling the depth by one pixel tolerates the depth-map quantisation
        # on grazing surfaces; it can only reveal a texel, never hide one.
        depth_t = tnf.max_pool2d(torch.as_tensor(depth, device=device)[None, None], 3, stride=1, padding=1)
        if occluders is not None:
            mvs = occluders.depth(frame, cameras[frame.camera_id], *depth.shape)
            if mvs is not None:
                # Pooled the same way, which also drops isolated near outliers.
                mvs_t = tnf.max_pool2d(torch.as_tensor(mvs, device=device)[None, None], 3, stride=1, padding=1)
                depth_t = torch.minimum(depth_t, mvs_t)
                with_mvs += 1
        depths.append(depth_t[0, 0].half())
        if number % 100 == 0:
            log(f"  depth {number}/{len(frames)}")
    del caster
    if occluders is not None:
        log(f"  MVS occluders for {with_mvs} of {len(frames)} cameras")

    projector = Projector(positions, normals, args, device)
    best = torch.zeros(texel_count, dtype=torch.float32, device=device)
    footprint = torch.full((texel_count,), float("inf"), dtype=torch.float32, device=device)
    log("Pass 1/3: best view per texel")
    for frame, depth in zip(frames, depths):
        for index, _, _, weight, foot in projector.samples(frame, cameras[frame.camera_id], depth):
            best[index] = torch.maximum(best[index], weight)
            footprint[index] = torch.minimum(footprint[index], foot)

    accum = torch.zeros((texel_count, 3), dtype=torch.float32, device=device)
    weights = torch.zeros(texel_count, dtype=torch.float32, device=device)
    view_count = torch.zeros(texel_count, dtype=torch.int16, device=device)
    lut = srgb_to_linear(torch.arange(256, device=device, dtype=torch.float32) / 255.0)

    def blend(stage: str, mean: torch.Tensor | None) -> list[float]:
        """Accumulate the kept views; with ``mean``, gain-match and re-weight them.

        Phone video re-exposes continuously between a dark cabinet interior and
        sunlit metal, so the same surface differs in brightness between frames
        and the blend shows a seam wherever its best view changes. Against the
        first blend, each frame gets the per-channel gain that best matches it,
        and then loses weight wherever it still disagrees (a passer-by, glare).
        """
        accum.zero_()
        weights.zero_()
        view_count.zero_()
        gains: list[float] = []
        for number, ((frame, image), depth) in enumerate(
            zip(prefetch_images(frames, args.dense / "images"), depths), start=1
        ):
            camera = cameras[frame.camera_id]
            if image is None:
                continue
            if image.shape[0] != camera.height or image.shape[1] != camera.width:
                raise ValueError(f"{frame.name}: image size does not match its COLMAP camera")
            linear = lut[torch.as_tensor(image, device=device).long()].permute(2, 0, 1)[None].contiguous()
            samples = []
            for index, u, v, weight, _ in projector.samples(frame, camera, depth):
                keep = weight >= args.keep_ratio * best[index]
                if keep.any():
                    samples.append((index[keep], sample_colour(linear, u[keep], v[keep]), weight[keep]))
            if not samples:
                continue
            if mean is not None:
                # A ratio of weighted sums, not a least-squares slope: the slope
                # through the origin is biased low by the frame's own sampling
                # noise, which darkened a test atlas by 11%.
                fit = torch.zeros((2, 3), dtype=torch.float64, device=device)
                for index, colour, weight in samples:
                    fit[0] += (weight[:, None] * mean[index].float()).sum(0).double()
                    fit[1] += (weight[:, None] * colour).sum(0).double()
                gain = (fit[0] / fit[1].clamp_min(1e-12)).clamp(0.5, 2.0).float()
                gains.append(float(gain.mean()))
            for index, colour, weight in samples:
                if mean is not None:
                    colour = colour * gain
                    error = (colour - mean[index].float()).square().sum(1)
                    weight = weight * torch.exp(-error / (2.0 * args.robust_sigma ** 2))
                accum[index] += colour * weight[:, None]
                weights[index] += weight
                view_count[index] += 1
            if number % 100 == 0:
                log(f"  {stage}: {number}/{len(frames)} cameras")
        return gains

    log("Pass 2/3: best-view blend")
    blend("blend", None)
    mean = None
    gains: list[float] = []
    blended = weights > 0
    if args.robust_sigma > 0:
        mean = torch.zeros((texel_count, 3), dtype=torch.float16, device=device)
        mean[blended] = (accum[blended] / weights[blended, None]).half()
        log("Pass 3/3: gain-match each frame, re-weight views that disagree")
        gains = blend("robust", mean)
        if gains:
            log(f"  frame gain p5/p50/p95: {np.percentile(gains, [5, 50, 95]).round(3).tolist()}")
    photographed = weights > 0
    colour = torch.zeros((texel_count, 3), dtype=torch.float32, device=device)
    colour[photographed] = accum[photographed] / weights[photographed, None]
    if mean is not None:
        # A texel every view disagreed on loses all its weight; keep the plain
        # blend there rather than leaving it to the gutter fill.
        fallback = blended & ~photographed
        colour[fallback] = mean[fallback].float()
        photographed |= fallback
        del mean, fallback
    del blended
    stats_views = view_count[photographed].float()
    mean_views = float(stats_views.mean()) if stats_views.numel() else 0.0
    footprint_seen = footprint[torch.isfinite(footprint)]
    median_footprint = float(footprint_seen.median()) if footprint_seen.numel() else float("nan")
    photographed_count = int(photographed.sum())
    del accum, weights, view_count, best, depths, positions, normals, projector, stats_views, footprint_seen
    torch.cuda.empty_cache()

    log("Assembling the atlas and filling gutters")
    atlas = torch.zeros((3, size * size), dtype=torch.float32, device=device)
    mask = torch.zeros(size * size, dtype=torch.bool, device=device)
    for start in range(0, texel_count, args.chunk):
        index = covered[start:start + args.chunk].long()
        seen = photographed[start:start + args.chunk]
        atlas[:, index[seen]] = colour[start:start + args.chunk][seen].T
        mask[index[seen]] = True
    del colour, photographed, covered
    torch.cuda.empty_cache()
    atlas = pull_push(atlas.view(3, size, size), mask.view(size, size))
    del mask

    texture = np.empty((size, size, 3), dtype=np.uint8)
    for row in range(0, size, 1024):
        band = linear_to_srgb(atlas[:, row:row + 1024]) * 255.0 + 0.5
        texture[row:row + 1024] = band.to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    del atlas
    torch.cuda.empty_cache()
    bgr = np.ascontiguousarray(texture[:, :, ::-1])
    del texture
    log("Writing BaseColor.png and BaseColor.jpg")
    if not cv2.imwrite(str(out / "BaseColor.png"), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 4]):
        raise RuntimeError("Failed to write BaseColor.png")
    if not cv2.imwrite(str(out / "BaseColor.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality]):
        raise RuntimeError("Failed to write BaseColor.jpg")
    del bgr

    transform = np.eye(4) if args.no_upright else upright_transform(frames, vertices, faces)
    export_vertices = out_vertices @ transform[:3, :3].T + transform[:3, 3]
    export_normals = out_normals @ transform[:3, :3].T
    log("Writing model.obj and model.glb")
    write_obj(out / "model.obj", "BaseColor.png", export_vertices, export_normals, uvs, uv_faces)
    write_glb(out / "model.glb", export_vertices, export_normals, uvs, uv_faces, out / "BaseColor.jpg")

    texel_size = math.sqrt(area / max(1, texel_count))
    summary = {
        "mesh": str(args.mesh),
        "dense": str(args.dense),
        "texture_size": size,
        "vertices": int(len(out_vertices)),
        "triangles": int(len(uv_faces)),
        "surface_area_units2": round(area, 6),
        "texels_in_islands": texel_count,
        "atlas_fill_fraction": round(texel_count / size ** 2, 6),
        "texels_photographed": photographed_count,
        "photo_coverage_fraction": round(photographed_count / max(1, texel_count), 6),
        "mean_views_per_texel": round(mean_views, 3),
        "frame_gain_p5_p50_p95": (
            np.percentile(gains, [5, 50, 95]).round(4).tolist() if gains else None
        ),
        "cameras": len(frames),
        "texel_size_units": texel_size,
        # Smallest surface footprint of one source pixel over the views that
        # saw each texel. A texel finer than this stores interpolation, not
        # extra detail.
        "median_source_pixel_footprint_units": median_footprint,
        "texels_per_source_pixel_linear": round(median_footprint / texel_size, 3),
        "settings": {
            "min_angle_deg": args.min_angle_deg,
            "cosine_exponent": args.cosine_exponent,
            "keep_ratio": args.keep_ratio,
            "robust_sigma": args.robust_sigma,
            "depth_scale": args.depth_scale,
            "depth_tolerance": args.depth_tolerance,
            "mvs": str(args.mvs) if args.mvs is not None else None,
            "mvs_tolerance": args.mvs_tolerance if args.mvs is not None else None,
            "mvs_cameras": with_mvs if args.mvs is not None else 0,
            "border_margin": args.border_margin,
            "exclude": args.exclude,
            "frame_stride": args.frame_stride,
        },
        "export_transform_from_colmap": transform.tolist(),
        "export_frame": "COLMAP world" if args.no_upright else "Y-up, ground at y=0, units as COLMAP",
        "seconds": round(time.time() - started, 1),
    }
    (out / "bake_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
