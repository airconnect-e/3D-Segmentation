"""Project source photographs onto a UV-unwrapped mesh to build a BaseColor map.

The caller supplies a per-texel world-space position and normal map (both in
COLMAP world coordinates) plus a loader that returns one source image as a
linear-light float array. This module selects the cameras that actually see the
surface, rejects back-facing and occluded texels, and accumulates a
view-weighted colour per texel.

Unlike a vertex-colour bake, the achievable detail here is limited by the source
photographs rather than by mesh vertex density.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from colmap_model import Camera, Frame, project


@dataclass
class ProjectionSettings:
    """Tunables for view selection and blending."""

    max_cameras: int = 120
    # Reject a texel whose normal is more than ~78 degrees off the view ray.
    min_cosine: float = 0.20
    # Higher values let the most perpendicular view dominate, reducing blur.
    cosine_exponent: float = 8.0
    border_margin_px: int = 8
    near_clip: float = 1e-4
    # Ignore cameras farther than this from the surface; zero disables the test.
    max_distance: float = 0.0
    occlusion: bool = True
    # Depth-buffer downscale factor; larger is faster but coarser.
    occlusion_scale: int = 4
    # Relative depth slack before a texel counts as hidden.
    occlusion_tolerance: float = 0.02
    # Texels sampled when ranking how much of the tile each camera sees.
    coverage_sample: int = 20000


@dataclass
class ProjectionReport:
    cameras_considered: int = 0
    cameras_used: int = 0
    texels_total: int = 0
    texels_covered: int = 0
    mean_views_per_texel: float = 0.0
    used_images: list[str] = field(default_factory=list)

    @property
    def coverage_fraction(self) -> float:
        return self.texels_covered / self.texels_total if self.texels_total else 0.0


def srgb_to_linear(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return np.where(
        values <= 0.04045,
        values / 12.92,
        np.power(np.maximum((values + 0.055) / 1.055, 0.0), 2.4),
    ).astype(np.float32)


def linear_to_srgb(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    return np.where(
        values <= 0.0031308,
        values * 12.92,
        1.055 * np.power(values, 1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def sample_bilinear(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Sample an (H, W, 3) image at floating-point pixel centres."""
    height, width = image.shape[:2]
    x = np.clip(u - 0.5, 0.0, width - 1.0)
    y = np.clip(v - 0.5, 0.0, height - 1.0)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    fx = (x - x0).astype(np.float32)[:, None]
    fy = (y - y0).astype(np.float32)[:, None]
    top = image[y0, x0] * (1.0 - fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (1.0 - fx) + image[y1, x1] * fx
    return top * (1.0 - fy) + bottom * fy


def _depth_buffer(
    pixels: np.ndarray,
    depth: np.ndarray,
    width: int,
    height: int,
    scale: int,
) -> np.ndarray:
    """Rasterise a coarse nearest-depth buffer from already-projected points."""
    buffer_w = max(1, width // scale)
    buffer_h = max(1, height // scale)
    buffer = np.full(buffer_h * buffer_w, np.inf, dtype=np.float32)
    # Drop anything that does not land on the sensor, so a point far outside the
    # frame cannot pile onto an edge cell and occlude what is really there.
    u = pixels[:, 0] / scale
    v = pixels[:, 1] / scale
    on_sensor = np.isfinite(u) & np.isfinite(v)
    on_sensor &= (u >= 0) & (u < buffer_w) & (v >= 0) & (v < buffer_h)
    if not on_sensor.any():
        return buffer.reshape(buffer_h, buffer_w)
    index = v[on_sensor].astype(np.int32) * buffer_w + u[on_sensor].astype(np.int32)
    np.minimum.at(buffer, index, depth[on_sensor].astype(np.float32))
    return buffer.reshape(buffer_h, buffer_w)


def _rank_cameras(
    points: np.ndarray,
    normals: np.ndarray,
    frames: Sequence[Frame],
    cameras: dict[int, Camera],
    settings: ProjectionSettings,
) -> list[tuple[float, Frame]]:
    """Score every frame by the fraction of a sampled texel set it can see."""
    count = len(points)
    step = max(1, count // max(1, settings.coverage_sample))
    sample_points = points[::step]
    sample_normals = normals[::step]
    if not len(sample_points):
        return []

    ranked: list[tuple[float, Frame]] = []
    for frame in frames:
        camera = cameras.get(frame.camera_id)
        if camera is None:
            continue
        pixels, depth = project(sample_points, frame, camera)
        visible = depth > settings.near_clip
        if not visible.any():
            continue
        margin = settings.border_margin_px
        visible &= (
            (pixels[:, 0] >= margin)
            & (pixels[:, 0] < camera.width - margin)
            & (pixels[:, 1] >= margin)
            & (pixels[:, 1] < camera.height - margin)
        )
        if not visible.any():
            continue
        direction = frame.center[None, :] - sample_points
        distance = np.linalg.norm(direction, axis=1)
        if settings.max_distance > 0.0:
            visible &= distance <= settings.max_distance
        with np.errstate(invalid="ignore", divide="ignore"):
            cosine = np.einsum("ij,ij->i", sample_normals, direction) / np.maximum(
                distance, 1e-12
            )
        visible &= cosine >= settings.min_cosine
        score = float(visible.mean())
        if score > 0.0:
            ranked.append((score, frame))
    ranked.sort(key=lambda item: (-item[0], item[1].name))
    return ranked


def project_photos(
    points: np.ndarray,
    normals: np.ndarray,
    frames: Sequence[Frame],
    cameras: dict[int, Camera],
    image_loader: Callable[[Frame], np.ndarray | None],
    settings: ProjectionSettings | None = None,
    chunk_size: int = 2_000_000,
    progress: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, ProjectionReport]:
    """Accumulate a view-weighted linear-light colour for every supplied texel.

    ``points`` and ``normals`` are (N, 3) arrays in COLMAP world coordinates.
    ``image_loader`` returns an (H, W, 3) linear float array, or None to skip.

    Returns the linear colour (N, 3), the number of contributing views (N,), and
    a report describing what was used.
    """
    settings = settings or ProjectionSettings()
    points = np.ascontiguousarray(points, dtype=np.float64)
    normals = np.ascontiguousarray(normals, dtype=np.float64)
    if points.shape != normals.shape or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points and normals must both be (N, 3) arrays")

    report = ProjectionReport(texels_total=len(points))
    ranked = _rank_cameras(points, normals, frames, cameras, settings)
    report.cameras_considered = len(ranked)
    selected = [frame for _, frame in ranked[: settings.max_cameras]]
    if not selected:
        return (
            np.zeros((len(points), 3), dtype=np.float32),
            np.zeros(len(points), dtype=np.int32),
            report,
        )

    accumulated = np.zeros((len(points), 3), dtype=np.float32)
    weights = np.zeros(len(points), dtype=np.float32)
    view_count = np.zeros(len(points), dtype=np.int32)

    for index, frame in enumerate(selected, start=1):
        camera = cameras[frame.camera_id]
        image = image_loader(frame)
        if image is None:
            continue
        if image.shape[0] != camera.height or image.shape[1] != camera.width:
            raise ValueError(
                f"{frame.name}: image is {image.shape[1]}x{image.shape[0]} but the "
                f"COLMAP camera is {camera.width}x{camera.height}"
            )

        depth_buffer = None
        if settings.occlusion:
            step = max(1, len(points) // 400_000)
            coarse_pixels, coarse_depth = project(points[::step], frame, camera)
            in_front = coarse_depth > settings.near_clip
            if in_front.any():
                depth_buffer = _depth_buffer(
                    coarse_pixels[in_front],
                    coarse_depth[in_front],
                    camera.width,
                    camera.height,
                    settings.occlusion_scale,
                )

        used_any = False
        for start in range(0, len(points), chunk_size):
            stop = min(start + chunk_size, len(points))
            chunk_points = points[start:stop]
            pixels, depth = project(chunk_points, frame, camera)
            keep = depth > settings.near_clip
            if not keep.any():
                continue
            margin = settings.border_margin_px
            keep &= (
                (pixels[:, 0] >= margin)
                & (pixels[:, 0] < camera.width - margin)
                & (pixels[:, 1] >= margin)
                & (pixels[:, 1] < camera.height - margin)
            )
            if not keep.any():
                continue

            direction = frame.center[None, :] - chunk_points
            distance = np.linalg.norm(direction, axis=1)
            if settings.max_distance > 0.0:
                keep &= distance <= settings.max_distance
            with np.errstate(invalid="ignore", divide="ignore"):
                cosine = np.einsum(
                    "ij,ij->i", normals[start:stop], direction
                ) / np.maximum(distance, 1e-12)
            keep &= cosine >= settings.min_cosine
            if not keep.any():
                continue

            if depth_buffer is not None:
                # Only points that already passed the in-image test are looked
                # up; points behind the camera project to values that cannot be
                # cast to an index at all.
                scale = settings.occlusion_scale
                inside = np.nonzero(keep)[0]
                bu = np.clip(
                    pixels[inside, 0] / scale, 0, depth_buffer.shape[1] - 1
                ).astype(np.int32)
                bv = np.clip(
                    pixels[inside, 1] / scale, 0, depth_buffer.shape[0] - 1
                ).astype(np.int32)
                nearest = depth_buffer[bv, bu]
                slack = np.maximum(
                    nearest * settings.occlusion_tolerance, settings.near_clip
                )
                keep[inside] = ~np.isfinite(nearest) | (
                    depth[inside] <= nearest + slack
                )
                if not keep.any():
                    continue

            local_index = np.nonzero(keep)[0]
            weight = np.power(
                cosine[local_index].astype(np.float32), settings.cosine_exponent
            ) / np.maximum(distance[local_index].astype(np.float32) ** 2, 1e-12)
            colour = sample_bilinear(
                image, pixels[local_index, 0], pixels[local_index, 1]
            )
            target = local_index + start
            np.add.at(accumulated, target, colour * weight[:, None])
            np.add.at(weights, target, weight)
            np.add.at(view_count, target, 1)
            used_any = True

        if used_any:
            report.cameras_used += 1
            report.used_images.append(frame.name)
        if progress is not None:
            progress(f"  view {index}/{len(selected)}: {frame.name}")

    covered = weights > 0.0
    result = np.zeros_like(accumulated)
    result[covered] = accumulated[covered] / weights[covered, None]
    report.texels_covered = int(covered.sum())
    report.mean_views_per_texel = (
        float(view_count[covered].mean()) if report.texels_covered else 0.0
    )
    return result, view_count, report


def fill_uncovered(
    colour: np.ndarray, covered: np.ndarray, fallback: np.ndarray
) -> np.ndarray:
    """Substitute a fallback colour wherever no camera contributed."""
    output = colour.copy()
    missing = ~covered
    if missing.any():
        output[missing] = fallback[missing]
    return output
