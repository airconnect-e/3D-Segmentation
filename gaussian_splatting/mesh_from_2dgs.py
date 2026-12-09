"""Extract a triangle mesh from a trained 2D Gaussian Splatting scene.

gsplat trains 2D Gaussians and can render their depth, but it ships no mesh
export, so this closes the loop: render every training view's depth, fuse those
depths into a truncated signed distance field, and run marching cubes.

Why this beats meshing the 3DGS output: a 2D Gaussian is a surface element, so
its rendered depth lands on the surface instead of somewhere inside a blob of
volume. Fusing many views also averages away per-view noise, which is what makes
the result smoother than a single PatchMatch depth map while keeping the edges
that a depth prior sharpened.

The output is written in **COLMAP world coordinates**, not the trainer's
normalised space, so it drops straight into the existing tiling, cropping and
photo-texturing stages.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "gsplat" / "examples"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="ckpts/ckpt_*.pt written by simple_trainer_2dgs.py.")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="COLMAP scene used for training (images/ and sparse/0/).")
    parser.add_argument("--output", type=Path, required=True,
                        help="Destination .ply for the fused mesh.")
    parser.add_argument("--data-factor", type=int, default=1,
                        help="Must match the training run.")
    parser.add_argument(
        "--voxel-size", type=float, default=0.0,
        help="TSDF voxel size in COLMAP units. Zero derives it from the scene "
             "extent and --target-grid.",
    )
    parser.add_argument(
        "--target-grid", type=int, default=768,
        help="Voxels along the longest scene axis when --voxel-size is 0.",
    )
    parser.add_argument(
        "--truncation", type=float, default=4.0,
        help="TSDF truncation in voxels. Smaller keeps sharper edges; larger "
             "bridges noisier depth.",
    )
    parser.add_argument("--depth-mode", choices=("median", "expected"), default="median",
                        help="2DGS median depth is the sharper surface estimate.")
    parser.add_argument("--min-weight", type=float, default=2.0,
                        help="Discard voxels seen by fewer effective views.")
    parser.add_argument("--max-views", type=int, default=0,
                        help="Limit fused views; 0 uses all training views.")
    parser.add_argument("--view-stride", type=int, default=1)
    parser.add_argument("--near", type=float, default=0.0)
    parser.add_argument("--far", type=float, default=0.0,
                        help="Ignore rendered depth beyond this, in COLMAP units.")
    parser.add_argument("--alpha-threshold", type=float, default=0.5,
                        help="Ignore pixels whose rendered opacity is below this.")
    parser.add_argument(
        "--bounds", type=float, nargs=6, default=None,
        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
        help="Explicit COLMAP-space bounds to mesh. Use this to extract one "
             "tile at a time, which is how to reach a fine voxel size without "
             "an impossibly large grid.",
    )
    parser.add_argument(
        "--bounds-percentile", type=float, default=0.5,
        help="Percentile band of the COLMAP sparse points used for the default "
             "bounds, so a few stray points cannot inflate the grid.",
    )
    parser.add_argument(
        "--bounds-margin", type=float, default=0.05,
        help="Fraction of the bounded extent added as margin on every side.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk-voxels", type=int, default=8_000_000)
    args = parser.parse_args()
    if not 0.0 <= args.bounds_percentile < 50.0:
        parser.error("--bounds-percentile must be in [0, 50)")
    return args


def load_splats(checkpoint: Path, device: str) -> dict[str, torch.Tensor]:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    splats = payload["splats"] if "splats" in payload else payload
    required = ("means", "quats", "scales", "opacities")
    missing = [key for key in required if key not in splats]
    if missing:
        raise SystemExit(f"{checkpoint} has no {missing}; is this a 2DGS checkpoint?")
    return {key: value.to(device) for key, value in splats.items()}


def colour_tensor(splats: dict[str, torch.Tensor]) -> tuple[torch.Tensor, int | None]:
    """Spherical harmonics if present, otherwise flat colours."""
    if "sh0" in splats:
        sh0 = splats["sh0"]
        if "shN" in splats and splats["shN"].numel():
            coefficients = torch.cat([sh0, splats["shN"]], dim=1)
        else:
            coefficients = sh0
        degree = int(round(coefficients.shape[1] ** 0.5)) - 1
        return coefficients, max(0, degree)
    if "colors" in splats:
        return torch.sigmoid(splats["colors"]), None
    count = splats["means"].shape[0]
    grey = torch.full((count, 3), 0.5, device=splats["means"].device)
    return grey, None


def normalize_normals(
    normals: np.ndarray, vertices: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    """Make vertex normals unit length, rebuilding any the field could not give.

    marching_cubes returns the raw field gradient, which is zero at a handful of
    degenerate vertices. Those are filled from the incident triangles so every
    vertex carries a usable normal, which Poisson-style tools and Blender both
    assume.
    """
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    degenerate = (lengths[:, 0] < 1e-9)
    output = np.divide(normals, np.maximum(lengths, 1e-12))

    if degenerate.any():
        a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
        face_normals = np.cross(b - a, c - a)
        accumulated = np.zeros_like(vertices)
        for column in range(3):
            np.add.at(accumulated, faces[:, column], face_normals)
        accumulated_length = np.linalg.norm(accumulated, axis=1, keepdims=True)
        usable = degenerate & (accumulated_length[:, 0] > 1e-12)
        output[usable] = (
            accumulated[usable] / accumulated_length[usable]
        )
        # Nothing incident either: an isolated vertex, so pick a stable axis.
        stranded = degenerate & ~usable
        if stranded.any():
            output[stranded] = np.array([0.0, 0.0, 1.0])
            print(f"{int(stranded.sum())} vertices had no usable normal; set to +Z")
    return output


class TSDFVolume:
    """A dense truncated signed distance field on the GPU."""

    def __init__(
        self,
        minimum: np.ndarray,
        maximum: np.ndarray,
        voxel_size: float,
        truncation_voxels: float,
        device: str,
    ) -> None:
        self.voxel_size = float(voxel_size)
        self.truncation = float(truncation_voxels) * self.voxel_size
        self.origin = torch.tensor(minimum, dtype=torch.float32, device=device)
        extent = np.maximum(maximum - minimum, voxel_size)
        self.dims = tuple(int(np.ceil(value / voxel_size)) + 1 for value in extent)
        count = int(np.prod(self.dims))
        if count > 1_200_000_000:
            raise SystemExit(
                f"TSDF grid would hold {count:,} voxels. Raise --voxel-size or "
                "lower --target-grid."
            )
        self.device = device
        self.tsdf = torch.ones(count, dtype=torch.float32, device=device)
        self.weight = torch.zeros(count, dtype=torch.float32, device=device)
        print(
            f"TSDF grid: {self.dims[0]}x{self.dims[1]}x{self.dims[2]} "
            f"= {count:,} voxels, voxel {self.voxel_size:.6f}, "
            f"truncation {self.truncation:.6f} COLMAP units"
        )

    def voxel_centres(self, start: int, stop: int) -> torch.Tensor:
        index = torch.arange(start, stop, device=self.device)
        nz = self.dims[2]
        nynz = self.dims[1] * nz
        ix = torch.div(index, nynz, rounding_mode="floor")
        iy = torch.div(index % nynz, nz, rounding_mode="floor")
        iz = index % nz
        grid = torch.stack((ix, iy, iz), dim=1).float()
        return self.origin[None, :] + grid * self.voxel_size

    @torch.no_grad()
    def integrate(
        self,
        depth: torch.Tensor,
        world_to_camera: torch.Tensor,
        K: torch.Tensor,
        chunk: int,
    ) -> None:
        """Fuse one rendered depth map, in COLMAP units, into the field."""
        height, width = depth.shape
        total = self.tsdf.numel()
        for start in range(0, total, chunk):
            stop = min(start + chunk, total)
            points = self.voxel_centres(start, stop)
            local = points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
            z = local[:, 2]
            in_front = z > 1e-6
            if not bool(in_front.any()):
                continue
            u = torch.full_like(z, -1.0)
            v = torch.full_like(z, -1.0)
            safe = torch.where(in_front, z, torch.ones_like(z))
            u[in_front] = (K[0, 0] * local[in_front, 0] / safe[in_front] + K[0, 2])
            v[in_front] = (K[1, 1] * local[in_front, 1] / safe[in_front] + K[1, 2])
            ui = u.round().long()
            vi = v.round().long()
            inside = (
                in_front
                & (ui >= 0) & (ui < width)
                & (vi >= 0) & (vi < height)
            )
            if not bool(inside.any()):
                continue
            sampled = torch.zeros_like(z)
            sampled[inside] = depth[vi[inside], ui[inside]]
            valid = inside & (sampled > 0)
            if not bool(valid.any()):
                continue
            # Signed distance along the ray, normalised by the truncation band.
            distance = sampled - z
            inside_band = valid & (distance >= -self.truncation)
            if not bool(inside_band.any()):
                continue
            sdf = torch.clamp(distance / self.truncation, max=1.0)
            index = torch.nonzero(inside_band, as_tuple=False).squeeze(1) + start
            old_weight = self.weight[index]
            new_weight = old_weight + 1.0
            self.tsdf[index] = (
                self.tsdf[index] * old_weight + sdf[inside_band]
            ) / new_weight
            self.weight[index] = new_weight

    def extract(self, min_weight: float):
        from skimage.measure import marching_cubes

        field = self.tsdf.reshape(self.dims).cpu().numpy()
        weight = self.weight.reshape(self.dims).cpu().numpy()
        # An unseen voxel must not read as free space next to a seen one.
        field = np.where(weight >= min_weight, field, 1.0).astype(np.float32)
        seen = int((weight >= min_weight).sum())
        print(f"Voxels with weight >= {min_weight}: {seen:,}")
        if seen == 0:
            raise SystemExit("No voxel met --min-weight; nothing to mesh.")
        if not (field.min() < 0.0 < field.max()):
            raise SystemExit(
                "The field never crosses zero, so there is no surface to "
                "extract. Check --far, --alpha-threshold and the checkpoint."
            )
        vertices, faces, normals, _ = marching_cubes(field, level=0.0)
        vertices = vertices * self.voxel_size + self.origin.cpu().numpy()[None, :]
        normals = normalize_normals(-normals, vertices, faces)
        return vertices.astype(np.float32), faces.astype(np.int32), normals.astype(np.float32)


def write_ply(path: Path, vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        f"element face {len(faces)}\n"
        "property list int int vertex_indices\n"
        "end_header\n"
    )
    vertex_dtype = np.dtype([(name, "<f4") for name in ("x", "y", "z", "nx", "ny", "nz")])
    records = np.empty(len(vertices), dtype=vertex_dtype)
    for offset, name in enumerate(("x", "y", "z")):
        records[name] = vertices[:, offset]
    for offset, name in enumerate(("nx", "ny", "nz")):
        records[name] = normals[:, offset]
    face_dtype = np.dtype([("count", "<i4"), ("a", "<i4"), ("b", "<i4"), ("c", "<i4")])
    face_records = np.empty(len(faces), dtype=face_dtype)
    face_records["count"] = 3
    face_records["a"] = faces[:, 0]
    face_records["b"] = faces[:, 1]
    face_records["c"] = faces[:, 2]
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(records.tobytes())
        handle.write(face_records.tobytes())


def main() -> None:
    args = parse_args()
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    from datasets.colmap import Parser
    from gsplat.rendering import rasterization_2dgs

    splats = load_splats(args.checkpoint.resolve(), device)
    count = splats["means"].shape[0]
    print(f"Loaded {count:,} Gaussians from {args.checkpoint.name}")

    parser = Parser(
        data_dir=str(args.data_dir.resolve()),
        factor=args.data_factor,
        normalize=True,
        test_every=10**9,  # keep every view for fusion
    )
    transform = np.asarray(parser.transform, dtype=np.float64)
    # Depth is a length, so it rescales by the similarity's uniform factor.
    scene_scale = float(np.cbrt(abs(np.linalg.det(transform[:3, :3]))))
    inverse_transform = np.linalg.inv(transform)
    print(f"Scene normalisation scale: {scene_scale:.6f}")

    indices = list(range(0, len(parser.image_names), max(1, args.view_stride)))
    if args.max_views:
        indices = indices[: args.max_views]
    print(f"Fusing {len(indices)} of {len(parser.image_names)} views")

    colours, sh_degree = colour_tensor(splats)
    quats = splats["quats"]
    # The 2DGS rasterizer takes all three scale components, exactly as the
    # trainer passes them; it flattens the third axis itself.
    scales = torch.exp(splats["scales"])
    opacities = torch.sigmoid(splats["opacities"])
    if scales.shape[1] != 3:
        raise SystemExit(f"Expected 3 scale components, got {scales.shape[1]}")

    # Pass 1: render every view's depth and convert it to COLMAP units.
    rendered: list[tuple[torch.Tensor, np.ndarray, np.ndarray]] = []
    for order, index in enumerate(indices, start=1):
        camera_to_world = parser.camtoworlds[index]
        world_to_camera_norm = np.linalg.inv(camera_to_world)
        camera_id = parser.camera_ids[index]
        K = parser.Ks_dict[camera_id]
        width, height = parser.imsize_dict[camera_id]

        viewmats = torch.from_numpy(world_to_camera_norm).float()[None].to(device)
        Ks = torch.from_numpy(np.asarray(K)).float()[None].to(device)
        with torch.no_grad():
            (
                render,
                alphas,
                _render_normals,
                _normals_from_depth,
                _render_distort,
                render_median,
                _info,
            ) = rasterization_2dgs(
                means=splats["means"],
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colours,
                viewmats=viewmats,
                Ks=Ks,
                width=int(width),
                height=int(height),
                sh_degree=sh_degree,
                render_mode="RGB+ED",
                depth_mode=args.depth_mode,
            )
        # RGB+ED puts expected depth in the fourth channel; median depth comes
        # back on its own tensor and is the sharper surface estimate.
        if args.depth_mode == "median":
            depth_norm = render_median[0, ..., 0]
        else:
            depth_norm = render[0, ..., 3]
        alpha = alphas[0, ..., 0]
        depth_norm = torch.where(
            alpha >= args.alpha_threshold, depth_norm, torch.zeros_like(depth_norm)
        )
        depth_colmap = depth_norm / scene_scale
        if args.near > 0:
            depth_colmap = torch.where(depth_colmap >= args.near, depth_colmap, torch.zeros_like(depth_colmap))
        if args.far > 0:
            depth_colmap = torch.where(depth_colmap <= args.far, depth_colmap, torch.zeros_like(depth_colmap))

        # Camera pose back in COLMAP world coordinates.
        camera_to_world_colmap = inverse_transform @ camera_to_world
        world_to_camera_colmap = np.linalg.inv(camera_to_world_colmap)
        rendered.append((
            depth_colmap.contiguous(),
            world_to_camera_colmap,
            np.asarray(K, dtype=np.float64),
        ))

        if order % 100 == 0 or order == len(indices):
            print(f"  rendered {order}/{len(indices)}", flush=True)

    # Bounds come from the COLMAP sparse points, not from the rendered depth.
    # Rendered depth is only as trustworthy as the checkpoint, and an
    # undertrained one reports depths far outside the scene, which would inflate
    # the grid and coarsen the voxel size for everything.
    if args.bounds is not None:
        minimum = np.array(args.bounds[0::2], dtype=np.float64)
        maximum = np.array(args.bounds[1::2], dtype=np.float64)
        if not np.all(maximum > minimum):
            raise SystemExit(f"--bounds must have each max above its min: {args.bounds}")
        print("Bounds source: --bounds")
    else:
        sparse_colmap = (
            np.asarray(parser.points, dtype=np.float64) @ inverse_transform[:3, :3].T
            + inverse_transform[:3, 3]
        )
        low = args.bounds_percentile
        minimum = np.percentile(sparse_colmap, low, axis=0)
        maximum = np.percentile(sparse_colmap, 100.0 - low, axis=0)
        span = np.maximum(maximum - minimum, 1e-6)
        minimum = minimum - span * args.bounds_margin
        maximum = maximum + span * args.bounds_margin
        print(
            f"Bounds source: {len(sparse_colmap):,} COLMAP sparse points, "
            f"{low}-{100.0 - low} percentile plus {args.bounds_margin:.0%} margin"
        )
    print(
        f"Mesh bounds (COLMAP): {np.round(minimum, 4).tolist()} .. "
        f"{np.round(maximum, 4).tolist()}"
    )

    voxel_size = args.voxel_size
    if voxel_size <= 0:
        voxel_size = float((maximum - minimum).max() / max(16, args.target_grid))
    volume = TSDFVolume(minimum, maximum, voxel_size, args.truncation, device)

    for order, (depth, world_to_camera, K) in enumerate(rendered, start=1):
        volume.integrate(
            depth,
            torch.from_numpy(world_to_camera).float().to(device),
            torch.from_numpy(K).float().to(device),
            args.chunk_voxels,
        )
        if order % 50 == 0 or order == len(rendered):
            print(f"  fused {order}/{len(rendered)}", flush=True)

    vertices, faces, normals = volume.extract(args.min_weight)
    output = args.output.resolve()
    write_ply(output, vertices, faces, normals)

    summary = {
        "checkpoint": str(args.checkpoint),
        "gaussians": count,
        "views_fused": len(rendered),
        "depth_mode": args.depth_mode,
        "voxel_size_colmap_units": voxel_size,
        "bounds_min": [float(v) for v in minimum],
        "bounds_max": [float(v) for v in maximum],
        "truncation_voxels": args.truncation,
        "grid_dims": list(volume.dims),
        "min_weight": args.min_weight,
        "vertices": int(len(vertices)),
        "triangles": int(len(faces)),
        "coordinates": "original COLMAP world coordinates",
        "output": str(output),
    }
    summary_path = output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
