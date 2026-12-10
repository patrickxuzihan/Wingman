import numpy as np
import pytest

from wingman.labels import (
    ABOVE,
    AHEAD,
    BEHIND,
    BELOW,
    FAR,
    LEVEL_OFFSET,
    SIDE,
    VERTICAL_OFFSET,
    ConfigurationThresholds,
    configuration_label,
    configuration_labels,
)

T = ConfigurationThresholds(theta_v_deg=60.0, theta_s_deg=20.0, phi_0_deg=30.0, r_cfg_m=1.0)


def at(r: float, elevation_deg: float, azimuth_deg: float) -> np.ndarray:
    """Point in the level frame O from distance, elevation and azimuth."""
    th, ph = np.radians(elevation_deg), np.radians(azimuth_deg)
    return np.array([r * np.cos(th) * np.cos(ph), r * np.cos(th) * np.sin(ph), r * np.sin(th)])


@pytest.mark.parametrize(
    ("elevation", "azimuth", "expected"),
    [
        # rule 2: stacked; theta = theta_v is inclusive
        (90.0, 0.0, ABOVE),
        (60.0, 0.0, ABOVE),
        (60.0, 135.0, ABOVE),
        (59.9, 0.0, VERTICAL_OFFSET),
        (-60.0, 0.0, BELOW),
        (-59.9, 0.0, VERTICAL_OFFSET),
        (-90.0, 0.0, BELOW),
        # rule 3: |theta| > theta_s is a vertical offset; theta = theta_s still counts as level
        (20.0, 0.0, AHEAD),
        (-20.0, 0.0, AHEAD),
        (20.1, 0.0, VERTICAL_OFFSET),
        (-20.1, 90.0, VERTICAL_OFFSET),
        # rules 4-7 at the same level
        (0.0, 0.0, AHEAD),
        (0.0, 30.0, AHEAD),
        (0.0, -30.0, AHEAD),
        (0.0, 30.1, LEVEL_OFFSET),
        (0.0, 59.9, LEVEL_OFFSET),
        (0.0, 60.0, SIDE),
        (0.0, 90.0, SIDE),
        (0.0, -90.0, SIDE),
        (0.0, 120.0, SIDE),
        (0.0, 120.1, LEVEL_OFFSET),
        (0.0, 149.9, LEVEL_OFFSET),
        (0.0, 150.0, BEHIND),
        (0.0, -150.0, BEHIND),
        (0.0, 180.0, BEHIND),
        (10.0, 90.0, SIDE),
    ],
)
def test_boundaries(elevation: float, azimuth: float, expected: str) -> None:
    assert configuration_label(at(0.5, elevation, azimuth), T) == expected


def test_configuration_radius() -> None:
    assert configuration_label(at(1.0, 0.0, 0.0), T) == AHEAD  # r = R_cfg is inside
    assert configuration_label(at(1.0001, 0.0, 0.0), T) == FAR
    assert configuration_label(at(5.0, 90.0, 0.0), T) == FAR  # far wins over stacked


def test_zero_position_has_no_configuration() -> None:
    with pytest.raises(ValueError, match="no configuration"):
        configuration_label([0.0, 0.0, 0.0], T)


def test_label_list() -> None:
    assert configuration_labels([at(0.5, 0, 0), at(0.5, 0, 180)], T) == [AHEAD, BEHIND]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"theta_v_deg": 20.0, "theta_s_deg": 20.0, "phi_0_deg": 30.0, "r_cfg_m": 1.0},
        {"theta_v_deg": 95.0, "theta_s_deg": 20.0, "phi_0_deg": 30.0, "r_cfg_m": 1.0},
        {"theta_v_deg": 60.0, "theta_s_deg": 20.0, "phi_0_deg": 45.0, "r_cfg_m": 1.0},
        {"theta_v_deg": 60.0, "theta_s_deg": 20.0, "phi_0_deg": 30.0, "r_cfg_m": 0.0},
    ],
)
def test_invalid_thresholds(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ConfigurationThresholds(**kwargs)
