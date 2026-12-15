import numpy as np
import pytest

from wingman.protocol import load_protocol
from wingman.proximity import (
    COLLISION,
    NEAR_MISS,
    Event,
    ProximityState,
    extract_events,
    half_extents,
    proximity_state,
    proximity_states,
)

# A food-delivery drone, with sizes that are exact in binary floating point.
HALF = half_extents(1.25, 0.25)  # (0.625, 0.625, 0.125)
HORIZONTAL, VERTICAL = 15.0, 4.5


def state(dx: float, dy: float, dz: float) -> ProximityState:
    return proximity_state([dx, dy, dz], HALF, HALF, HORIZONTAL, VERTICAL)


def test_touching_boxes_collide() -> None:
    assert state(1.25, 0.0, 0.0) == ProximityState.COLLISION
    assert state(1.25, 1.25, 0.25) == ProximityState.COLLISION


def test_overlapping_boxes_collide() -> None:
    assert state(0.1, -0.2, 0.05) == ProximityState.COLLISION


def test_one_axis_apart_is_a_near_miss_not_a_collision() -> None:
    assert state(0.0, 0.0, 0.5) == ProximityState.NEAR_MISS
    assert state(1.5, 0.0, 0.0) == ProximityState.NEAR_MISS


def test_near_miss_needs_both_separations_to_be_lost() -> None:
    assert state(14.0, 0.0, 4.0) == ProximityState.NEAR_MISS
    assert state(14.0, 0.0, 5.0) == ProximityState.CLEAR  # enough height
    assert state(16.0, 0.0, 0.0) == ProximityState.CLEAR  # enough horizontal distance


def test_separation_equal_to_the_limit_is_clear() -> None:
    assert state(15.0, 0.0, 0.0) == ProximityState.CLEAR
    assert state(0.0, 0.0, -4.5) == ProximityState.CLEAR


def test_horizontal_distance_is_round_not_square() -> None:
    assert state(9.0, 12.0, 0.0) == ProximityState.CLEAR  # 15 m away
    assert state(9.0, 11.0, 0.0) == ProximityState.NEAR_MISS


def test_vectorised_states() -> None:
    deltas = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [30.0, 0.0, 0.0]])
    assert proximity_states(deltas, HALF, HALF, HORIZONTAL, VERTICAL).tolist() == [2, 1, 0]


def test_limits_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        proximity_state([0.0, 0.0, 0.0], HALF, HALF, 0.0, VERTICAL)


def test_protocol_limits_are_50_ft_and_15_ft() -> None:
    p = load_protocol().proximity
    assert p.near_miss_horizontal_m == pytest.approx(50 * 0.3048)
    assert p.near_miss_vertical_m == pytest.approx(15 * 0.3048)


def test_extract_events() -> None:
    times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    states = [0, 1, 1, 2, 1, 0, 1]
    events = extract_events(times, states, ("drone_b", "drone_a"))
    assert events == [
        Event(("drone_a", "drone_b"), 0.5, 2.0, COLLISION),
        Event(("drone_a", "drone_b"), 3.0, 3.0, NEAR_MISS),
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
        Event(("a", "b"), 0.0, 1.0, "bump")
    with pytest.raises(ValueError, match="before it starts"):
        Event(("a", "b"), 2.0, 1.0, COLLISION)
    with pytest.raises(ValueError, match="two different drones"):
        extract_events([0.0], [1], ("a", "a"))
