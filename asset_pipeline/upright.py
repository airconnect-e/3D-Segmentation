"""Estimate the gravity axis of a COLMAP reconstruction.

COLMAP's world frame is arbitrary. The mean camera "down" axis is a first guess
for a hand-held capture, but it inherits the operator's average pitch: on the
cabinet capture it was 12 degrees off, because far more frames looked down at
equipment than up at cables. Fitting a plane to the camera centres was worse
(34 degrees off), since a walk around an object is not a level circuit.

Built environments are mostly horizontal and vertical surfaces, so the guess is
refined to the direction that makes the most surface area either parallel or
perpendicular to it.
"""

from __future__ import annotations

import numpy as np


def camera_up(rotations: np.ndarray) -> np.ndarray:
    """Mean of the cameras' negated image-down (y) axes, world frame."""
    up = -np.asarray(rotations)[:, 1, :].mean(axis=0)
    return up / np.linalg.norm(up)


def manhattan_score(up: np.ndarray, normals: np.ndarray, weights: np.ndarray) -> float:
    """Weighted fraction of surface that is level or plumb with respect to ``up``."""
    alignment = np.abs(normals @ up)
    return float((weights * ((alignment > 0.97) | (alignment < 0.10))).sum() / weights.sum())


def refine_up(
    up: np.ndarray,
    normals: np.ndarray,
    weights: np.ndarray | None = None,
    max_angle_deg: float = 30.0,
    samples: int = 200_000,
) -> tuple[np.ndarray, float, float]:
    """Search a cone around ``up`` for the most Manhattan-aligned direction.

    Returns the refined axis, its score, and the score of the starting guess.
    """
    normals = np.asarray(normals, dtype=np.float64)
    weights = np.ones(len(normals)) if weights is None else np.asarray(weights, dtype=np.float64)
    if len(normals) > samples:
        pick = np.random.default_rng(0).choice(len(normals), samples, replace=False)
        normals, weights = normals[pick], weights[pick]
    start = manhattan_score(up, normals, weights)

    def cone(axis: np.ndarray, half_angle: float, count: int) -> np.ndarray:
        # Fibonacci points on the spherical cap, rotated onto ``axis``.
        index = np.arange(count) + 0.5
        cos_theta = 1.0 - index / count * (1.0 - np.cos(half_angle))
        sin_theta = np.sqrt(1.0 - cos_theta ** 2)
        phi = np.pi * (1.0 + 5 ** 0.5) * index
        local = np.stack((sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta), axis=1)
        helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x = np.cross(helper, axis)
        x /= np.linalg.norm(x)
        y = np.cross(axis, x)
        return local @ np.stack((x, y, axis))

    best, best_score = up, start
    for half_angle, count in ((np.radians(max_angle_deg), 3000), (np.radians(3.0), 600)):
        for candidate in cone(best, half_angle, count):
            score = manhattan_score(candidate, normals, weights)
            if score > best_score:
                best, best_score = candidate, score
    return best / np.linalg.norm(best), best_score, start
