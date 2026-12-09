"""Common annotation format for ground truth and predictions.

Dataset adapters and the synthetic generator both produce these objects, and the
metrics consume them. Configuration labels are not stored: they are always derived
from ``p_level`` with :func:`wingman.labels.configuration_label`.

Boxes are ``(x_min, y_min, x_max, y_max)`` in continuous pixel coordinates, where the
top-left pixel covers [-0.5, 0.5] x [-0.5, 0.5] and its centre is (0, 0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _floats(values: tuple[float, ...] | None, n: int, name: str) -> tuple[float, ...] | None:
    if values is None:
        return None
    out = tuple(float(v) for v in values)
    if len(out) != n or not all(math.isfinite(v) for v in out):
        raise ValueError(f"{name} must hold {n} finite numbers")
    return out


@dataclass(frozen=True)
class DroneAnnotation:
    """One neighbouring drone in one frame.

    ``p_camera`` and ``p_level`` are the neighbour's position relative to the camera
    (frame C) and to the observer's body centre (frame O), in metres. ``range_m`` is a
    distance given directly by a dataset (AOT gives range but no 3D position).
    ``score`` is only set on predictions.
    """

    center_uv: tuple[float, float]
    bbox_xyxy: tuple[float, float, float, float]
    p_camera: tuple[float, float, float] | None = None
    p_level: tuple[float, float, float] | None = None
    range_m: float | None = None
    score: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "center_uv", _floats(self.center_uv, 2, "center_uv"))
        box = _floats(self.bbox_xyxy, 4, "bbox_xyxy")
        assert box is not None
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("bbox_xyxy must have x_max > x_min and y_max > y_min")
        object.__setattr__(self, "bbox_xyxy", box)
        object.__setattr__(self, "p_camera", _floats(self.p_camera, 3, "p_camera"))
        object.__setattr__(self, "p_level", _floats(self.p_level, 3, "p_level"))
        if self.range_m is not None and not (math.isfinite(self.range_m) and self.range_m > 0):
            raise ValueError("range_m must be a positive number")

    @property
    def size_px(self) -> float:
        """Square root of the box area, in pixels."""
        x0, y0, x1, y1 = self.bbox_xyxy
        return math.sqrt((x1 - x0) * (y1 - y0))

    @property
    def distance_m(self) -> float | None:
        """``range_m`` if given, else the norm of ``p_level`` or ``p_camera``."""
        if self.range_m is not None:
            return self.range_m
        for p in (self.p_level, self.p_camera):
            if p is not None:
                return math.sqrt(sum(c * c for c in p))
        return None


@dataclass(frozen=True)
class FrameAnnotation:
    frame_id: str
    sequence_id: str
    width: int
    height: int
    drones: tuple[DroneAnnotation, ...] = ()

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("image size must be positive")
        object.__setattr__(self, "drones", tuple(self.drones))
