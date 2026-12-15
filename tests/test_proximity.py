import numpy as np
import pytest

from wingman.protocol import load_protocol
from wingman.proximity import (
    COLLISION,
    INTERFERENCE,
    Event,
    ProximityState,
    axis_gaps,
    extract_events,
    half_extents,
    interference_thresholds,
    proximity_state,
    proximity_states,
)

# Values chosen to be exact in binary floating point.
SPAN, HEIGHT = 0.5, 0.25
HALF = half_extents(SPAN, HEIGHT)  # (0.25, 0.25, 0.125)
TAU = interference_thresholds(SPAN, SPAN, (2.0, 2.0, 2.0))  # (1.0, 1.0, 1.0)


def state(dx: float, dy: float, dz: float) -> ProximityState:
    return proximity_state([dx, dy, dz], HALF, HALF, TAU)


def test_thresholds_scale_with_the_larger_span() -> None:
    np.testing.assert_allclose(TAU, [1.0, 1.0, 1.0])
    np.testing.assert_allclose(interference_thresholds(0.5, 1.0, (2.0, 2.0, 3.0)), [2, 2, 3])


def test_axis_gaps() -> None:
    np.testing.assert_allclose(axis_gaps([1.0, -0.75, 0.0], HALF, HALF), [0.5, 0.25, 0.0])


def test_touching_boxes_collide() -> None:
    assert state(0.5, 0.0, 0.0) == ProximityState.COLLISION
    assert state(0.5, 0.5, 0.25) == ProximityState.COLLISION


def test_overlapping_boxes_collide() -> None:
    assert state(0.1, -0.2, 0.05) == ProximityState.COLLISION


def test_all_gaps_below_threshold_is_interference() -> None:
    assert state(0.5 + 0.75, 0.5 + 0.75, 0.25 + 0.75) == ProximityState.INTERFERENCE


def test_one_axis_touching_is_interference_not_collision() -> None:
    assert state(0.5, 0.875, 0.0) == ProximityState.INTERFERENCE


def test_gap_equal_to_threshold_is_clear() -> None:
    assert state(0.5 + 1.0, 0.0, 0.0) == ProximityState.CLEAR
    assert state(0.5 + 0.9375, 0.0, 0.0) == ProximityState.INTERFERENCE


def test_one_axis_beyond_threshold_is_clear() -> None:
    assert state(0.0, 0.0, 0.25 + 1.5) == ProximityState.CLEAR


def test_vectorised_states() -> None:
    deltas = np.array([[0.0, 0.0, 0.0], [1.25, 0.0, 0.0], [3.0, 0.0, 0.0]])
    assert proximity_states(deltas, HALF, HALF, TAU).tolist() == [2, 1, 0]


def test_extract_events() -> None:
    times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    states = [0, 1, 1, 2, 1, 0, 1]
    events = extract_events(times, states, ("drone_b", "drone_a"))
    assert events == [
        Event(("drone_a", "drone_b"), 0.5, 2.0, COLLISION),
        Event(("drone_a", "drone_b"), 3.0, 3.0, INTERFERENCE),
    ]


def test_extract_events_when_always_clear() -> None:
    assert extract_events([0.0, 1.0], [0, 0], ("a", "b")) == []
    assert extract_events([], [], ("a", "b")) == []


@pytest.mark.parametrize(
    ("times", "states", "message"),
    [
        ([0.0, 0.0], [0, 1], "strictly increasing"),
        ([0.0, 1.0], [0, 3], "unknown codes"),
        ([0.0, 1.0, 2.0], [0, 1], "same length"),
    ],
)
def test_extract_events_rejects_bad_input(times, states, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        extract_events(times, states, ("a", "b"))


def test_event_validation() -> None:
    with pytest.raises(ValueError, match="kind"):
        Event(("a", "b"), 0.0, 1.0, "near_miss")
    with pytest.raises(ValueError, match="before it starts"):
        Event(("a", "b"), 2.0, 1.0, COLLISION)
    with pytest.raises(ValueError, match="two different drones"):
        extract_events([0.0], [1], ("a", "a"))


@pytest.mark.parametrize(
    ("offset_m", "expected"),
    [
        ((0.0, 0.0, 0.3), ProximityState.INTERFERENCE),  # Rizvi et al. 2025, Fig. 8a
        ((0.3, 0.3, 0.3), ProximityState.INTERFERENCE),  # Fig. 8b, with a 30 cm offset
        ((0.0, 0.0, 0.5), ProximityState.INTERFERENCE),  # Section I scenario
        ((0.0, 0.0, 0.02), ProximityState.COLLISION),
        ((0.0, 0.0, 0.8), ProximityState.CLEAR),
    ],
)
def test_protocol_thresholds_cover_the_published_examples(offset_m, expected) -> None:
    span, height = 0.092, 0.029  # Crazyflie 2.1, Table II of the paper
    half = half_extents(span, height)
    tau = interference_thresholds(span, span, load_protocol().proximity.tau_over_span)
    assert proximity_state(offset_m, half, half, tau) == expected
