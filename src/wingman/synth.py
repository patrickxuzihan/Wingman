"""Synthetic test frames: drones drawn at known positions, sizes and configurations.

Rendering is deliberately simple ("billboard"): each drone is an X-frame (a body disc,
two arms and four rotor discs) drawn facing the camera, centred on the projection of
its body centre and scaled to ``fx * span / depth`` pixels. Orientation and
perspective foreshortening are ignored. The goal is exact, known labels for testing
geometry, labels and metrics, not realism. Pure numpy; deterministic for a given seed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from wingman.annotations import DroneAnnotation, FrameAnnotation
from wingman.geometry import (
    FORWARD_MOUNT,
    CameraMount,
    PinholeCamera,
    camera_to_level,
    level_to_camera,
)

# Synthetic default, not a measured airframe size.
DEFAULT_SPAN_M = 0.1

# Shape proportions, as fractions of the drawn span (rotor tip to opposite rotor tip).
ROTOR_RADIUS_FRAC = 0.18
BODY_RADIUS_FRAC = 0.12
ARM_WIDTH_FRAC = 0.05
ROTOR_ALPHA = 0.6
MIN_DEPTH_M = 1e-3


@dataclass(frozen=True)
class RenderStyle:
    background_level: float = 160.0
    gradient: float = 30.0
    noise_std: float = 2.0
    drone_level: float = 30.0
    supersample: int = 4


def drone_half_extents_px(size_px: float, in_plane_angle_deg: float) -> tuple[float, float]:
    """Half-width and half-height of the drawn drone's bounding box."""
    rotor_r = ROTOR_RADIUS_FRAC * size_px
    reach = size_px / 2.0 - rotor_r
    angles = np.radians(in_plane_angle_deg + 90.0 * np.arange(4))
    return (
        float(np.max(np.abs(reach * np.cos(angles))) + rotor_r),
        float(np.max(np.abs(reach * np.sin(angles))) + rotor_r),
    )


def drone_alpha(
    dx: NDArray[np.float64], dy: NDArray[np.float64], size_px: float, in_plane_angle_deg: float
) -> NDArray[np.float64]:
    """Opacity of the drone at offsets (dx, dy) from its centre, in pixels."""
    rotor_r = ROTOR_RADIUS_FRAC * size_px
    reach = size_px / 2.0 - rotor_r
    half_arm = ARM_WIDTH_FRAC * size_px / 2.0
    solid = dx**2 + dy**2 <= (BODY_RADIUS_FRAC * size_px) ** 2
    rotor = np.zeros_like(solid)
    for k in range(4):
        a = np.radians(in_plane_angle_deg + 90.0 * k)
        c, s = np.cos(a), np.sin(a)
        rotor |= (dx - reach * c) ** 2 + (dy - reach * s) ** 2 <= rotor_r**2
        if k < 2:  # two arms, each through the centre
            along = dx * c + dy * s
            across = -dx * s + dy * c
            solid |= (np.abs(along) <= reach) & (np.abs(across) <= half_arm)
    return np.where(solid, 1.0, np.where(rotor, ROTOR_ALPHA, 0.0))


def _background(
    camera: PinholeCamera, style: RenderStyle, rng: np.random.Generator
) -> NDArray[np.float64]:
    ys, xs = np.mgrid[0 : camera.height, 0 : camera.width].astype(float)
    direction = rng.uniform(0.0, 2.0 * np.pi)
    ramp = (xs * np.cos(direction) + ys * np.sin(direction)) / max(camera.width, camera.height)
    return style.background_level + style.gradient * (ramp - ramp.mean())


def _draw(
    image: NDArray[np.float64],
    center_uv: NDArray[np.float64],
    size_px: float,
    in_plane_angle_deg: float,
    style: RenderStyle,
) -> None:
    hx, hy = drone_half_extents_px(size_px, in_plane_angle_deg)
    height, width = image.shape
    u, v = center_uv
    x0, x1 = max(int(np.floor(u - hx)) - 1, 0), min(int(np.ceil(u + hx)) + 1, width - 1)
    y0, y1 = max(int(np.floor(v - hy)) - 1, 0), min(int(np.ceil(v + hy)) + 1, height - 1)
    if x1 < x0 or y1 < y0:
        return
    n = style.supersample
    offsets = (np.arange(n) + 0.5) / n - 0.5
    px = np.arange(x0, x1 + 1, dtype=float)
    py = np.arange(y0, y1 + 1, dtype=float)
    sx = (px[:, None] + offsets[None, :]).ravel() - u
    sy = (py[:, None] + offsets[None, :]).ravel() - v
    alpha = drone_alpha(sx[None, :], sy[:, None], size_px, in_plane_angle_deg)
    alpha = alpha.reshape(py.size, n, px.size, n).mean(axis=(1, 3))
    region = image[y0 : y1 + 1, x0 : x1 + 1]
    region[...] = region * (1.0 - alpha) + style.drone_level * alpha


def render_frame(
    camera: PinholeCamera,
    neighbours_level: ArrayLike,
    *,
    span_m: float = DEFAULT_SPAN_M,
    mount: CameraMount = FORWARD_MOUNT,
    roll_rad: float = 0.0,
    pitch_rad: float = 0.0,
    in_plane_angle_deg: float = 45.0,
    style: RenderStyle | None = None,
    seed: int | np.random.SeedSequence | None = 0,
    frame_id: str = "frame_000000",
    sequence_id: str = "synthetic",
) -> tuple[NDArray[np.uint8], FrameAnnotation]:
    """Render neighbours given by their positions in the observer level frame O.

    Neighbours whose centre projects outside the image (or behind the camera) are not
    drawn and not labelled. Labels keep their input order; drawing goes far to near.
    """
    style = style or RenderStyle()
    if span_m <= 0:
        raise ValueError("span_m must be positive")
    rng = np.random.default_rng(seed)
    p_level = np.asarray(neighbours_level, dtype=float).reshape(-1, 3)
    p_camera = level_to_camera(p_level, mount, roll_rad, pitch_rad)

    image = _background(camera, style, rng)
    labels: list[tuple[float, DroneAnnotation]] = []
    for p_o, p_c in zip(p_level, p_camera, strict=True):
        if p_c[2] <= MIN_DEPTH_M:
            continue
        uv = camera.project(p_c)
        if not camera.contains(uv):
            continue
        size_px = camera.fx * span_m / p_c[2]
        hx, hy = drone_half_extents_px(size_px, in_plane_angle_deg)
        annotation = DroneAnnotation(
            center_uv=(uv[0], uv[1]),
            bbox_xyxy=(uv[0] - hx, uv[1] - hy, uv[0] + hx, uv[1] + hy),
            p_camera=(p_c[0], p_c[1], p_c[2]),
            p_level=(p_o[0], p_o[1], p_o[2]),
        )
        labels.append((float(p_c[2]), annotation))

    for depth, annotation in sorted(labels, key=lambda item: -item[0]):
        _draw(
            image,
            np.asarray(annotation.center_uv),
            camera.fx * span_m / depth,
            in_plane_angle_deg,
            style,
        )

    if style.noise_std > 0:
        image = image + rng.normal(0.0, style.noise_std, size=image.shape)
    pixels = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    frame = FrameAnnotation(
        frame_id=frame_id,
        sequence_id=sequence_id,
        width=camera.width,
        height=camera.height,
        drones=tuple(a for _, a in labels),
    )
    return pixels, frame


def sample_visible_positions(
    rng: np.random.Generator,
    camera: PinholeCamera,
    n: int,
    depth_range_m: tuple[float, float],
    *,
    margin_px: float = 0.0,
    mount: CameraMount = FORWARD_MOUNT,
    roll_rad: float = 0.0,
    pitch_rad: float = 0.0,
) -> NDArray[np.float64]:
    """Random neighbour positions (level frame O) whose centres project inside the image."""
    near, far = depth_range_m
    if not 0 < near <= far:
        raise ValueError("need 0 < near <= far")
    if not 0 <= margin_px < min(camera.width, camera.height) / 2:
        raise ValueError("margin_px is too large for the image")
    u = rng.uniform(margin_px, camera.width - 1 - margin_px, size=n)
    v = rng.uniform(margin_px, camera.height - 1 - margin_px, size=n)
    depth = rng.uniform(near, far, size=n)
    p_c = camera.backproject(np.stack([u, v], axis=-1), depth)
    return camera_to_level(p_c, mount, roll_rad, pitch_rad)


def make_frames(
    seed: int,
    n_frames: int,
    camera: PinholeCamera,
    *,
    neighbours_per_frame: Sequence[int] = (1, 2, 3),
    depth_range_m: tuple[float, float] = (0.3, 2.0),
    margin_px: float = 16.0,
    span_m: float = DEFAULT_SPAN_M,
    mount: CameraMount = FORWARD_MOUNT,
    sequence_id: str = "synthetic",
) -> list[tuple[NDArray[np.uint8], FrameAnnotation]]:
    """A reproducible list of synthetic frames with random visible neighbours."""
    frames = []
    for k, child in enumerate(np.random.SeedSequence(seed).spawn(n_frames)):
        rng = np.random.default_rng(child)
        n = int(rng.choice(np.asarray(neighbours_per_frame)))
        positions = sample_visible_positions(
            rng, camera, n, depth_range_m, margin_px=margin_px, mount=mount
        )
        frames.append(
            render_frame(
                camera,
                positions,
                span_m=span_m,
                mount=mount,
                in_plane_angle_deg=float(rng.uniform(0.0, 90.0)),
                seed=rng.integers(2**32),
                frame_id=f"{sequence_id}_{k:06d}",
                sequence_id=sequence_id,
            )
        )
    return frames
