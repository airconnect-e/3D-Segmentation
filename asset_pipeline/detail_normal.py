"""Build a detail normal map from relief the AI depth sees and COLMAP does not.

Measured on this scene, cracks and joints carry **no** resolvable depth: in the
dense cloud their distance off the local road plane is 0.00023 and 0.00031
COLMAP units against a background roughness floor of 0.00018. They are flat. The
capture never resolved them, so no meshing choice can recover them, and baking a
normal map from the mesh reproduces that flatness.

Cracks are plainly visible in the photographs, though, which is how the
segmentation model finds them. A monocular network infers their relief from
appearance rather than triangulation, so it can supply the high-frequency height
the geometry lacks.

The residual is deliberately conservative::

    detail = highpass(aligned AI depth) - highpass(COLMAP geometric depth)

Where both agree the residual is zero and nothing is added. It is non-zero only
where the AI sees relief the stereo did not. Pixels COLMAP left empty are set to
zero rather than filled, because those holes are mostly sky and filling them
would invent geometry far from the road.

**This relief is inferred, not measured.** It belongs in a normal map so the
surface reads correctly to the eye. It must never be reported as a crack depth
measurement. That is why it is written to its own ``Normal_detail.png`` instead
of being merged into the geometric ``Normal.png``.

NumPy only, so it can be imported from inside Blender.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def read_colmap_depth_map(path: Path) -> np.ndarray:
    """Read a COLMAP ``*.bin`` depth or normal map, returning its first channel."""
    raw = Path(path).read_bytes()
    head = raw.split(b"&", 3)
    if len(head) != 4:
        raise ValueError(f"{path} is not a COLMAP binary map")
    width, height, channels = int(head[0]), int(head[1]), int(head[2])
    expected = width * height * channels
    values = np.frombuffer(head[3], dtype=np.float32, count=expected)
    return values.reshape(height, width, channels)[..., 0].astype(np.float32)


def gaussian_kernel(sigma: float) -> np.ndarray:
    radius = max(1, int(round(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    return kernel / kernel.sum()


def _box_blur_axis(data: np.ndarray, radius: int, axis: int) -> np.ndarray:
    """Running-sum box blur along one axis, independent of radius cost."""
    if radius < 1:
        return data
    moved = np.moveaxis(data, axis, 0)
    padded = np.pad(moved, [(radius + 1, radius)] + [(0, 0)] * (moved.ndim - 1), mode="edge")
    cumulative = np.cumsum(padded, axis=0, dtype=np.float64)
    window = 2 * radius + 1
    out = (cumulative[window:] - cumulative[:-window]) / window
    return np.moveaxis(out.astype(np.float32), 0, axis)


def blur_masked(image: np.ndarray, mask: np.ndarray, sigma: float, passes: int = 3) -> np.ndarray:
    """Gaussian-like blur that ignores masked-out pixels.

    Three box passes approximate a Gaussian closely enough for separating low
    from high frequency, and a running-sum box costs the same at any radius,
    which matters when this runs over hundreds of full-resolution frames.

    Blurring across an invalid region would drag its zeros into the valid
    neighbourhood and manufacture a step, so the values are normalised by the
    identically blurred mask instead of by the window size.
    """
    # Three boxes of width w approximate sigma with w = sqrt(4 sigma^2 + 1).
    radius = max(1, int(round((np.sqrt(4.0 * sigma * sigma + 1.0) - 1.0) / 2.0)))
    values = np.where(mask, image, 0.0).astype(np.float32)
    weights = mask.astype(np.float32)
    for _ in range(max(1, passes)):
        values = _box_blur_axis(_box_blur_axis(values, radius, 0), radius, 1)
        weights = _box_blur_axis(_box_blur_axis(weights, radius, 0), radius, 1)
    return np.where(weights > 1e-6, values / np.maximum(weights, 1e-6), 0.0).astype(np.float32)


def resize_bilinear(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Bilinear resample a 2D array onto a new grid."""
    if image.shape == (height, width):
        return image.astype(np.float32)
    source_h, source_w = image.shape
    y = (np.arange(height, dtype=np.float32) + 0.5) * (source_h / height) - 0.5
    x = (np.arange(width, dtype=np.float32) + 0.5) * (source_w / width) - 0.5
    y = np.clip(y, 0.0, source_h - 1.0)
    x = np.clip(x, 0.0, source_w - 1.0)
    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, source_h - 1)
    x1 = np.minimum(x0 + 1, source_w - 1)
    fy = (y - y0)[:, None]
    fx = (x - x0)[None, :]
    top = image[np.ix_(y0, x0)] * (1 - fx) + image[np.ix_(y0, x1)] * fx
    bottom = image[np.ix_(y1, x0)] * (1 - fx) + image[np.ix_(y1, x1)] * fx
    return (top * (1 - fy) + bottom * fy).astype(np.float32)


def resize_nearest_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    if mask.shape == (height, width):
        return mask.astype(bool)
    source_h, source_w = mask.shape
    y = np.clip(((np.arange(height) + 0.5) * source_h / height).astype(np.int32), 0, source_h - 1)
    x = np.clip(((np.arange(width) + 0.5) * source_w / width).astype(np.int32), 0, source_w - 1)
    return mask[np.ix_(y, x)].astype(bool)


def detail_residual(
    ai_depth: np.ndarray,
    ai_valid: np.ndarray,
    colmap_depth: np.ndarray,
    sigma: float,
    clamp: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Relief the AI depth carries that the COLMAP depth does not.

    Both inputs must already be in COLMAP world units and on the same grid.
    Returns the residual in those units plus the mask where it is meaningful.
    """
    height, width = colmap_depth.shape
    ai_depth = resize_bilinear(ai_depth, width, height)
    ai_valid = resize_nearest_mask(ai_valid, width, height)

    colmap_valid = colmap_depth > 0
    usable = ai_valid & colmap_valid & (ai_depth > 0)
    if not usable.any():
        return np.zeros((height, width), dtype=np.float32), usable

    ai_high = ai_depth - blur_masked(ai_depth, usable, sigma)
    colmap_high = colmap_depth - blur_masked(colmap_depth, usable, sigma)
    residual = np.where(usable, ai_high - colmap_high, 0.0).astype(np.float32)
    if clamp > 0:
        residual = np.clip(residual, -clamp, clamp)
    return residual, usable


def height_to_tangent_normal(
    height: np.ndarray,
    covered: np.ndarray,
    world_per_texel: np.ndarray,
    strength: float,
    max_tilt_deg: float = 30.0,
    auto_percentile: float = 95.0,
) -> tuple[np.ndarray, float]:
    """Convert a per-texel height field into a tangent-space normal map.

    ``world_per_texel`` is how far one texel step travels across the surface, in
    the same units as ``height``, so the slope is a true gradient rather than an
    arbitrary pixel difference. Gradients are taken only between texels that are
    both covered, which keeps UV island borders from producing a false cliff.
    """
    rows, columns = height.shape
    values = np.where(covered, height, 0.0).astype(np.float64)

    def directional_slope(axis: int) -> np.ndarray:
        forward = np.zeros_like(values)
        backward = np.zeros_like(values)
        pair_forward = np.zeros(values.shape, dtype=bool)
        pair_backward = np.zeros(values.shape, dtype=bool)
        if axis == 0:
            forward[:-1, :] = values[1:, :] - values[:-1, :]
            pair_forward[:-1, :] = covered[1:, :] & covered[:-1, :]
            backward[1:, :] = values[1:, :] - values[:-1, :]
            pair_backward[1:, :] = covered[1:, :] & covered[:-1, :]
        else:
            forward[:, :-1] = values[:, 1:] - values[:, :-1]
            pair_forward[:, :-1] = covered[:, 1:] & covered[:, :-1]
            backward[:, 1:] = values[:, 1:] - values[:, :-1]
            pair_backward[:, 1:] = covered[:, 1:] & covered[:, :-1]
        total = np.where(pair_forward, forward, 0.0) + np.where(pair_backward, backward, 0.0)
        count = pair_forward.astype(np.float64) + pair_backward.astype(np.float64)
        return np.where(count > 0, total / np.maximum(count, 1.0), 0.0)

    step = np.maximum(world_per_texel.astype(np.float64), 1e-9)
    slope_v = directional_slope(0) / step
    slope_u = directional_slope(1) / step

    limit = float(np.tan(np.radians(np.clip(max_tilt_deg, 0.1, 89.0))))
    magnitude = np.sqrt(slope_u * slope_u + slope_v * slope_v)

    # Auto-scale so a chosen percentile of the slope lands at the ceiling.
    # Without it the result depends on how finely a tile happens to be unwrapped:
    # a small tile whose texels cover 0.00026 units saturated every texel, while
    # a large one at 0.00252 sat comfortably below. Normalising keeps the same
    # visual weight across tiles and always leaves contrast inside the map.
    auto_scale = 1.0
    if auto_percentile > 0:
        active = magnitude[covered & (magnitude > 0)]
        if active.size:
            reference = float(np.percentile(active, np.clip(auto_percentile, 1.0, 100.0)))
            if reference > 1e-12:
                auto_scale = limit / reference
    gain = float(strength) * auto_scale
    slope_u = slope_u * gain
    slope_v = slope_v * gain

    # Bound the tilt rather than the height, so the tail above the percentile
    # cannot become a near-vertical facet that reads as noise.
    magnitude = np.sqrt(slope_u * slope_u + slope_v * slope_v)
    clamp = np.where(magnitude > limit, limit / np.maximum(magnitude, 1e-12), 1.0)
    slope_u = slope_u * clamp
    slope_v = slope_v * clamp

    normal = np.stack(
        (
            -slope_u,
            -slope_v,
            np.ones((rows, columns), dtype=np.float64),
        ),
        axis=2,
    )
    lengths = np.linalg.norm(normal, axis=2, keepdims=True)
    normal = normal / np.maximum(lengths, 1e-12)
    # Anything uncovered stays flat, which encodes to the neutral blue.
    normal[~covered] = (0.0, 0.0, 1.0)
    return normal.astype(np.float32), gain


def encode_normal(normal: np.ndarray) -> np.ndarray:
    """Pack a tangent-space normal into the usual [0, 1] image range."""
    return (np.clip(normal, -1.0, 1.0) * 0.5 + 0.5).astype(np.float32)


def texel_world_step(positions: np.ndarray, covered: np.ndarray, size: int) -> np.ndarray:
    """Distance travelled across the surface by one texel step, per texel.

    Derived from the baked position map, so it accounts for however the UV
    unwrap scaled each island.
    """
    grid = positions.reshape(size, size, 3)
    mask = covered.reshape(size, size)
    steps = []
    weights = []
    for axis in (0, 1):
        difference = np.zeros((size, size), dtype=np.float64)
        pair = np.zeros((size, size), dtype=bool)
        if axis == 0:
            difference[:-1, :] = np.linalg.norm(grid[1:, :] - grid[:-1, :], axis=2)
            pair[:-1, :] = mask[1:, :] & mask[:-1, :]
        else:
            difference[:, :-1] = np.linalg.norm(grid[:, 1:] - grid[:, :-1], axis=2)
            pair[:, :-1] = mask[:, 1:] & mask[:, :-1]
        steps.append(np.where(pair, difference, 0.0))
        weights.append(pair.astype(np.float64))
    total = steps[0] + steps[1]
    count = weights[0] + weights[1]
    step = np.where(count > 0, total / np.maximum(count, 1.0), 0.0)
    # Fill gaps with the island's typical step so borders stay sane.
    if (step > 0).any():
        step = np.where(step > 0, step, np.median(step[step > 0]))
    else:
        step = np.full((size, size), 1e-6)
    return step
