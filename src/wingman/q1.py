"""Q1 model input and output: the training targets and how predictions are read back.

The network maps a 1x320x320 grayscale image to a grid with one cell per 8x8 pixels and
four values per cell:

0. confidence that a drone's centre lies in the cell,
1-2. where in the cell the centre is (0 to 1 in u and v),
3. natural logarithm of the distance to the camera, in metres.

A 3D position is the viewing ray of the centre pixel times the distance, so the lens
model stays outside the network. Everything here is numpy; the training code wraps it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from wingman.annotations import DroneAnnotation, FrameAnnotation
from wingman.datasets.imrclab import LabelledFrame, camera_to_level
from wingman.opencv_camera import unproject_opencv
from wingman.q1_config import Augment

STRIDE = 8
CHANNELS = 4
CONFIDENCE, OFFSET_U, OFFSET_V, LOG_DISTANCE = range(CHANNELS)

Float32 = NDArray[np.float32]


@dataclass(frozen=True, eq=False)
class Targets:
    """Training targets of one image. ``mask`` marks the cells that hold a drone centre."""

    confidence: Float32  # (H, W), 1 at a centre, falling off as a Gaussian around it
    regression: Float32  # (3, H, W): offset u, offset v, log distance
    mask: NDArray[np.bool_]  # (H, W)
    dropped: int  # drones lost because a nearer one shares the cell


def grid_shape(height: int, width: int) -> tuple[int, int]:
    if height % STRIDE or width % STRIDE:
        raise ValueError(f"image sides must be multiples of {STRIDE}")
    return height // STRIDE, width // STRIDE


def prepare_input(images: NDArray[np.uint8]) -> Float32:
    """Network input (N, 1, H, W) in [0, 1] from gray images (N, H, W)."""
    return images[:, None].astype(np.float32) / 255.0


def flip(
    image: NDArray[np.uint8], frame: FrameAnnotation
) -> tuple[NDArray[np.uint8], FrameAnnotation]:
    """Mirror left to right. Distances stay the same; level-frame positions are dropped."""
    last = frame.width - 1
    drones = []
    for d in frame.drones:
        x0, y0, x1, y1 = d.bbox_xyxy
        p_camera = None if d.p_camera is None else (-d.p_camera[0], *d.p_camera[1:])
        drones.append(
            replace(
                d,
                center_uv=(last - d.center_uv[0], d.center_uv[1]),
                bbox_xyxy=(last - x1, y0, last - x0, y1),
                p_camera=p_camera,
                p_level=None,
            )
        )
    return image[:, ::-1], replace(frame, drones=tuple(drones))


def augment(
    image: NDArray[np.uint8], frame: FrameAnnotation, settings: Augment, rng: np.random.Generator
) -> tuple[NDArray[np.uint8], FrameAnnotation]:
    """Random mirror, contrast, brightness and noise for training images."""
    if rng.random() < settings.flip_probability:
        image, frame = flip(image, frame)
    pixels = image.astype(np.float32)
    mean = pixels.mean()
    pixels = (pixels - mean) * rng.uniform(*settings.contrast) + mean
    pixels += rng.uniform(*settings.brightness)
    noise_std = rng.uniform(0.0, settings.max_noise_std)
    pixels += rng.standard_normal(pixels.shape, dtype=np.float32) * noise_std
    return np.clip(np.rint(pixels), 0, 255).astype(np.uint8), frame


def encode(frame: FrameAnnotation) -> Targets:
    h, w = grid_shape(frame.height, frame.width)
    confidence = np.zeros((h, w), dtype=np.float32)
    regression = np.zeros((3, h, w), dtype=np.float32)
    mask = np.zeros((h, w), dtype=bool)
    rows, cols = np.mgrid[0:h, 0:w]
    dropped = 0
    # Near to far, so the nearest drone keeps a shared cell.
    for drone in sorted(frame.drones, key=lambda d: d.distance_m or np.inf):
        if drone.p_camera is None:
            raise ValueError("Q1 targets need camera-frame positions")
        gu = (drone.center_uv[0] + 0.5) / STRIDE
        gv = (drone.center_uv[1] + 0.5) / STRIDE
        col = min(max(int(np.floor(gu)), 0), w - 1)
        row = min(max(int(np.floor(gv)), 0), h - 1)
        if mask[row, col]:
            dropped += 1
            continue
        sigma = max(drone.size_px / STRIDE / 6.0, 0.4)
        bump = np.exp(-((rows - row) ** 2 + (cols - col) ** 2) / (2 * sigma**2))
        confidence = np.maximum(confidence, bump.astype(np.float32))
        mask[row, col] = True
        regression[:, row, col] = (gu - col, gv - row, np.log(np.linalg.norm(drone.p_camera)))
    return Targets(confidence, regression, mask, dropped)


@dataclass(frozen=True)
class Detection:
    center_uv: tuple[float, float]
    distance_m: float
    score: float


def decode(output: ArrayLike, threshold: float, max_detections: int = 10) -> list[Detection]:
    """Detections from one (4, H, W) output whose confidence is already in [0, 1].

    A cell counts when its confidence is the largest of its 3x3 neighbourhood.
    """
    out = np.asarray(output, dtype=float)
    if out.ndim != 3 or out.shape[0] != CHANNELS:
        raise ValueError(f"expected a ({CHANNELS}, H, W) output")
    conf = out[CONFIDENCE]
    padded = np.pad(conf, 1, constant_values=-np.inf)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
    peaks = (conf >= windows.max(axis=(2, 3))) & (conf >= threshold)
    rows, cols = np.nonzero(peaks)
    order = np.argsort(-conf[rows, cols], kind="stable")[:max_detections]
    return [
        Detection(
            center_uv=(
                float((c + out[OFFSET_U, r, c]) * STRIDE - 0.5),
                float((r + out[OFFSET_V, r, c]) * STRIDE - 0.5),
            ),
            distance_m=float(np.exp(out[LOG_DISTANCE, r, c])),
            score=float(conf[r, c]),
        )
        for r, c in zip(rows[order], cols[order], strict=True)
    ]


def prediction_frame(
    frame: LabelledFrame, detections: Sequence[Detection], drone_width_m: float = 0.1
) -> FrameAnnotation:
    """Detections as 3D positions, in the same format and frame id as the ground truth.

    Boxes are only nominal (``drone_width_m`` at the predicted distance): Q1 metrics match
    on image centres and never use them.
    """
    drones = []
    for d in detections:
        ray = unproject_opencv([d.center_uv], frame.camera_matrix, frame.dist_coeffs)[0]
        p_camera = ray * d.distance_m
        p_level = camera_to_level(p_camera, frame.rvec, frame.tvec, frame.quaternion)[0]
        half = max(float(frame.camera_matrix[0, 0]) * drone_width_m / d.distance_m, 1.0) / 2
        u, v = d.center_uv
        drones.append(
            DroneAnnotation(
                center_uv=(u, v),
                bbox_xyxy=(u - half, v - half, u + half, v + half),
                p_camera=tuple(p_camera),
                p_level=tuple(p_level),
                score=d.score,
            )
        )
    truth = frame.annotation
    return FrameAnnotation(
        truth.frame_id, truth.sequence_id, truth.width, truth.height, tuple(drones)
    )
