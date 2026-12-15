"""The OpenCV camera model with lens distortion, in numpy (no cv2 dependency)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _distortion(dist_coeffs: ArrayLike | None) -> FloatArray:
    """(k1, k2, p1, p2, k3, k4, k5, k6), padded with zeros."""
    d = np.zeros(0) if dist_coeffs is None else np.asarray(dist_coeffs, dtype=float).ravel()
    if d.size not in (0, 4, 5, 8):
        raise ValueError("expected 4, 5 or 8 distortion coefficients")
    return np.concatenate([d, np.zeros(8 - d.size)])


def _distort(x: FloatArray, y: FloatArray, d: FloatArray) -> tuple[FloatArray, FloatArray]:
    k1, k2, p1, p2, k3, k4, k5, k6 = d
    r2 = x * x + y * y
    radial = (1 + k1 * r2 + k2 * r2**2 + k3 * r2**3) / (1 + k4 * r2 + k5 * r2**2 + k6 * r2**3)
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return xd, yd


def project_opencv(
    points: ArrayLike, camera_matrix: ArrayLike, dist_coeffs: ArrayLike | None = None
) -> FloatArray:
    """Project camera-frame points (N, 3) like ``cv2.projectPoints`` with zero rvec/tvec.

    Supports 4, 5 or 8 distortion coefficients (k1, k2, p1, p2[, k3[, k4, k5, k6]]).
    """
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    k = np.asarray(camera_matrix, dtype=float).reshape(3, 3)
    xd, yd = _distort(p[:, 0] / p[:, 2], p[:, 1] / p[:, 2], _distortion(dist_coeffs))
    u = k[0, 0] * xd + k[0, 1] * yd + k[0, 2]
    v = k[1, 1] * yd + k[1, 2]
    return np.stack([u, v], axis=-1)


def unproject_opencv(
    pixels: ArrayLike,
    camera_matrix: ArrayLike,
    dist_coeffs: ArrayLike | None = None,
    iterations: int = 50,
) -> FloatArray:
    """Unit viewing rays (N, 3) of pixels (N, 2); the inverse of :func:`project_opencv`.

    Removes the distortion by fixed-point iteration, which converges for the mild lenses
    used here.
    """
    uv = np.asarray(pixels, dtype=float).reshape(-1, 2)
    k = np.asarray(camera_matrix, dtype=float).reshape(3, 3)
    d = _distortion(dist_coeffs)
    yd = (uv[:, 1] - k[1, 2]) / k[1, 1]
    xd = (uv[:, 0] - k[0, 2] - k[0, 1] * yd) / k[0, 0]
    x, y = xd.copy(), yd.copy()
    for _ in range(iterations):
        x_again, y_again = _distort(x, y, d)
        x, y = x + (xd - x_again), y + (yd - y_again)
    rays = np.stack([x, y, np.ones_like(x)], axis=-1)
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)
