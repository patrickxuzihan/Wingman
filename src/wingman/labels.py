"""Configuration classes derived from relative position (GUIDE.md, section 5.3).

Ground truth and predictions are labelled by the same function, so the configuration
metric measures position errors that cross a class boundary, nothing else.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from wingman.geometry import derived_angles

ABOVE = "above"
BELOW = "below"
AHEAD = "ahead"
BEHIND = "behind"
SIDE = "side"
LEVEL_OFFSET = "level_offset"  # same level, diagonal (Srithar et al.: side-by-side with offset)
VERTICAL_OFFSET = "vertical_offset"  # clearly above or below, but not stacked
FAR = "far"

CONFIG_CLASSES: tuple[str, ...] = (
    ABOVE,
    BELOW,
    AHEAD,
    BEHIND,
    SIDE,
    LEVEL_OFFSET,
    VERTICAL_OFFSET,
)
ALL_LABELS: tuple[str, ...] = (*CONFIG_CLASSES, FAR)

# Numerical tolerance so that positions built exactly on a boundary land on the
# inclusive side despite floating-point rounding. Not a protocol parameter.
ANGLE_TOL_DEG = 1e-9
DISTANCE_TOL_M = 1e-12


@dataclass(frozen=True)
class ConfigurationThresholds:
    theta_v_deg: float
    theta_s_deg: float
    phi_0_deg: float
    r_cfg_m: float

    def __post_init__(self) -> None:
        if not 0.0 < self.theta_s_deg < self.theta_v_deg <= 90.0:
            raise ValueError("need 0 < theta_s_deg < theta_v_deg <= 90")
        if not 0.0 < self.phi_0_deg < 45.0:
            raise ValueError("need 0 < phi_0_deg < 45 so that the sectors do not overlap")
        if self.r_cfg_m <= 0.0:
            raise ValueError("r_cfg_m must be positive")


def configuration_label(p_o: ArrayLike, thresholds: ConfigurationThresholds) -> str:
    """Label one relative position (metres, level frame O). Rules apply in order."""
    p_o = np.asarray(p_o, dtype=float)
    if p_o.shape != (3,):
        raise ValueError("expected a single 3D position")
    angles = derived_angles(p_o)
    r = float(angles.distance_m)
    if r == 0.0:
        raise ValueError("relative position (0, 0, 0) has no configuration")
    theta = float(angles.elevation_deg)
    phi = abs(float(angles.azimuth_deg))
    t = thresholds

    if r > t.r_cfg_m + DISTANCE_TOL_M:
        return FAR
    if theta >= t.theta_v_deg - ANGLE_TOL_DEG:
        return ABOVE
    if theta <= -t.theta_v_deg + ANGLE_TOL_DEG:
        return BELOW
    if abs(theta) > t.theta_s_deg + ANGLE_TOL_DEG:
        return VERTICAL_OFFSET
    if phi <= t.phi_0_deg + ANGLE_TOL_DEG:
        return AHEAD
    if phi >= 180.0 - t.phi_0_deg - ANGLE_TOL_DEG:
        return BEHIND
    if abs(phi - 90.0) <= t.phi_0_deg + ANGLE_TOL_DEG:
        return SIDE
    return LEVEL_OFFSET


def configuration_labels(
    positions: Iterable[ArrayLike], thresholds: ConfigurationThresholds
) -> list[str]:
    return [configuration_label(p, thresholds) for p in positions]
