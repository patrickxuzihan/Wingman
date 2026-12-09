"""Coordinate frames, camera projection and derived angles (GUIDE.md, section 5.2).

Frames:

- Camera frame C: origin at the optical centre, x right, y down, z along the optical axis
  (OpenCV convention).
- Body frame B: origin at the drone's body centre, x forward, y left, z up (FLU).
- Observer level frame O: the body frame with roll and pitch removed, so z points up
  against gravity and x is the observer's heading projected onto the horizontal plane.
- World frame W: east-north-up (ENU). O and W differ only by the observer's yaw.

Attitude uses ZYX Euler angles in radians: R_WB = Rz(yaw) @ Ry(pitch) @ Rx(roll).

Image coordinates: pixel (u, v), u to the right, v down, pixel centres on integer
coordinates, so the top-left pixel centre is (0, 0).

All functions accept arrays of shape (..., 3) for 3D vectors and (..., 2) for pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def rot_x(angle_rad: float) -> FloatArray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(angle_rad: float) -> FloatArray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(angle_rad: float) -> FloatArray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def body_to_world_rotation(roll_rad: float, pitch_rad: float, yaw_rad: float) -> FloatArray:
    """R_WB for ZYX Euler angles."""
    return rot_z(yaw_rad) @ rot_y(pitch_rad) @ rot_x(roll_rad)


def body_to_level_rotation(roll_rad: float, pitch_rad: float) -> FloatArray:
    """R_OB: removes roll and pitch, keeps the heading."""
    return rot_y(pitch_rad) @ rot_x(roll_rad)


@dataclass(frozen=True, eq=False)
class CameraMount:
    """How a camera is fixed to the body.

    ``rotation_bc`` maps camera-frame vectors into the body frame (v_B = R_BC @ v_C) and
    ``translation_bc`` is the optical centre in the body frame, in metres.
    """

    rotation_bc: FloatArray
    translation_bc: FloatArray

    def __post_init__(self) -> None:
        rotation = np.asarray(self.rotation_bc, dtype=float)
        translation = np.asarray(self.translation_bc, dtype=float)
        if rotation.shape != (3, 3) or translation.shape != (3,):
            raise ValueError("rotation_bc must be 3x3 and translation_bc must have 3 entries")
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-9) or not np.isclose(
            np.linalg.det(rotation), 1.0, atol=1e-9
        ):
            raise ValueError("rotation_bc must be a proper rotation matrix")
        object.__setattr__(self, "rotation_bc", rotation)
        object.__setattr__(self, "translation_bc", translation)


# Forward-looking camera: optical axis along body x, image right = body right (-y),
# image down = body down (-z).
FORWARD_MOUNT = CameraMount(
    rotation_bc=np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
    translation_bc=np.zeros(3),
)

# Upward-looking camera: optical axis along body z, image right = body right (-y),
# image down = body forward (+x).
UP_MOUNT = CameraMount(
    rotation_bc=np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    translation_bc=np.zeros(3),
)


def camera_to_level(
    p_c: ArrayLike, mount: CameraMount, roll_rad: float = 0.0, pitch_rad: float = 0.0
) -> FloatArray:
    """Neighbour position relative to the camera (C) -> relative to the body centre (O)."""
    p_c = np.asarray(p_c, dtype=float)
    p_b = p_c @ mount.rotation_bc.T + mount.translation_bc
    return p_b @ body_to_level_rotation(roll_rad, pitch_rad).T


def level_to_camera(
    p_o: ArrayLike, mount: CameraMount, roll_rad: float = 0.0, pitch_rad: float = 0.0
) -> FloatArray:
    """Inverse of :func:`camera_to_level`."""
    p_o = np.asarray(p_o, dtype=float)
    p_b = p_o @ body_to_level_rotation(roll_rad, pitch_rad)
    return (p_b - mount.translation_bc) @ mount.rotation_bc


def level_to_world(d_o: ArrayLike, yaw_rad: float) -> FloatArray:
    """Rotate a relative vector from the level frame O into the world frame W."""
    return np.asarray(d_o, dtype=float) @ rot_z(yaw_rad).T


def world_to_level(d_w: ArrayLike, yaw_rad: float) -> FloatArray:
    """Rotate a relative vector from the world frame W into the level frame O."""
    return np.asarray(d_w, dtype=float) @ rot_z(yaw_rad)


@dataclass(frozen=True)
class PinholeCamera:
    """Pinhole camera without distortion. Pixel centres sit on integer coordinates."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("image size must be positive")
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("focal lengths must be positive")

    @classmethod
    def from_hfov(cls, width: int, height: int, hfov_deg: float) -> PinholeCamera:
        """Square pixels, principal point at the image centre."""
        if not 0.0 < hfov_deg < 180.0:
            raise ValueError("hfov_deg must be in (0, 180)")
        f = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
        return cls(width, height, float(f), float(f), (width - 1) / 2.0, (height - 1) / 2.0)

    @property
    def matrix(self) -> FloatArray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    def project(self, p_c: ArrayLike) -> FloatArray:
        """Camera-frame points (..., 3) -> pixels (..., 2). Points must have z > 0."""
        p_c = np.asarray(p_c, dtype=float)
        z = p_c[..., 2]
        if np.any(z <= 0.0):
            raise ValueError("cannot project points at or behind the camera (z <= 0)")
        u = self.fx * p_c[..., 0] / z + self.cx
        v = self.fy * p_c[..., 1] / z + self.cy
        return np.stack([u, v], axis=-1)

    def backproject(self, uv: ArrayLike, depth: ArrayLike) -> FloatArray:
        """Pixels (..., 2) and depth along the optical axis (...) -> camera-frame points."""
        uv = np.asarray(uv, dtype=float)
        z = np.asarray(depth, dtype=float)
        x = (uv[..., 0] - self.cx) / self.fx * z
        y = (uv[..., 1] - self.cy) / self.fy * z
        return np.stack([x, y, np.broadcast_to(z, x.shape)], axis=-1)

    def contains(self, uv: ArrayLike) -> NDArray[np.bool_]:
        """Whether pixel coordinates fall inside the image (pixel-centre extent)."""
        uv = np.asarray(uv, dtype=float)
        return (
            (uv[..., 0] >= 0.0)
            & (uv[..., 0] <= self.width - 1)
            & (uv[..., 1] >= 0.0)
            & (uv[..., 1] <= self.height - 1)
        )


@dataclass(frozen=True)
class DerivedAngles:
    """Quantities derived from a relative position in the level frame O."""

    distance_m: FloatArray
    horizontal_m: FloatArray
    elevation_deg: FloatArray
    azimuth_deg: FloatArray


def derived_angles(p_o: ArrayLike) -> DerivedAngles:
    """Distance r, horizontal distance d_h, elevation theta and azimuth phi.

    theta = atan2(z, d_h) is in [-90, 90] degrees; phi = atan2(y, x) is in (-180, 180]
    degrees, with 0 straight ahead and +90 to the left.
    """
    p_o = np.asarray(p_o, dtype=float)
    x, y, z = p_o[..., 0], p_o[..., 1], p_o[..., 2]
    horizontal = np.hypot(x, y)
    return DerivedAngles(
        distance_m=np.sqrt(x * x + y * y + z * z),
        horizontal_m=horizontal,
        elevation_deg=np.degrees(np.arctan2(z, horizontal)),
        azimuth_deg=np.degrees(np.arctan2(y, x)),
    )


def angle_between_deg(a: ArrayLike, b: ArrayLike) -> FloatArray:
    """Angle between two 3D vectors (..., 3), in degrees. Uses atan2 for stability."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.any(np.linalg.norm(a, axis=-1) == 0.0) or np.any(np.linalg.norm(b, axis=-1) == 0.0):
        raise ValueError("the angle with a zero vector is undefined")
    cross = np.linalg.norm(np.cross(a, b), axis=-1)
    dot = np.sum(a * b, axis=-1)
    return np.degrees(np.arctan2(cross, dot))
