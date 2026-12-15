"""Near misses and collisions between two drones (GUIDE.md, section 5.4).

Both are judged from ``delta``, the difference between the two body centres in the world
frame W (z up), in metres.

- Collision: the two airframes, taken as axis-aligned boxes, touch or overlap.
- Near miss: not a collision, and the horizontal distance and the vertical distance are
  both below their limits. The limits are the smallest "sNMAC" of Weinert et al., "A
  Quantitatively Derived NMAC Analog for Smaller Unmanned Aircraft Systems Based on
  Unmitigated Collision Risk", 2020 (doi:10.20944/preprints202011.0503.v1).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray

NEAR_MISS = "near_miss"
COLLISION = "collision"


class ProximityState(IntEnum):
    CLEAR = 0
    NEAR_MISS = 1
    COLLISION = 2


def half_extents(span_m: float, height_m: float) -> NDArray[np.float64]:
    if span_m <= 0 or height_m <= 0:
        raise ValueError("span and height must be positive")
    return np.array([span_m / 2.0, span_m / 2.0, height_m / 2.0])


def proximity_states(
    delta: ArrayLike,
    half_a: ArrayLike,
    half_b: ArrayLike,
    horizontal_m: float,
    vertical_m: float,
) -> NDArray[np.int_]:
    """State codes (...) as :class:`ProximityState` values, for centre differences (..., 3)."""
    if horizontal_m <= 0 or vertical_m <= 0:
        raise ValueError("near-miss limits must be positive")
    d = np.asarray(delta, dtype=float)
    reach = np.asarray(half_a, dtype=float) + np.asarray(half_b, dtype=float)
    collision = np.all(np.abs(d) <= reach, axis=-1)
    near = (np.hypot(d[..., 0], d[..., 1]) < horizontal_m) & (np.abs(d[..., 2]) < vertical_m)
    states = np.full(collision.shape, int(ProximityState.CLEAR))
    states[near] = int(ProximityState.NEAR_MISS)
    states[collision] = int(ProximityState.COLLISION)
    return states


def proximity_state(
    delta: ArrayLike,
    half_a: ArrayLike,
    half_b: ArrayLike,
    horizontal_m: float,
    vertical_m: float,
) -> ProximityState:
    delta = np.asarray(delta, dtype=float)
    if delta.shape != (3,):
        raise ValueError("expected a single 3D centre difference")
    return ProximityState(int(proximity_states(delta, half_a, half_b, horizontal_m, vertical_m)))


def normalize_pair(a: str, b: str) -> tuple[str, str]:
    if a == b:
        raise ValueError("a pair needs two different drones")
    return (a, b) if a < b else (b, a)


@dataclass(frozen=True)
class Event:
    """A maximal stretch of time during which one pair is in a near miss or collision."""

    pair: tuple[str, str]
    start_s: float
    end_s: float
    kind: str

    def __post_init__(self) -> None:
        if self.kind not in (NEAR_MISS, COLLISION):
            raise ValueError(f"unknown event kind {self.kind!r}")
        if self.end_s < self.start_s:
            raise ValueError("event ends before it starts")


def extract_events(times_s: ArrayLike, states: ArrayLike, pair: tuple[str, str]) -> list[Event]:
    """Group consecutive non-clear steps of one pair into events.

    An event runs from the time of its first non-clear step to the time of its last one.
    It is a collision event if any of its steps is a collision.
    """
    times = np.asarray(times_s, dtype=float)
    codes = np.asarray(states, dtype=int)
    if times.ndim != 1 or times.shape != codes.shape:
        raise ValueError("times and states must be 1D arrays of the same length")
    if np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing")
    valid = {int(s) for s in ProximityState}
    if not set(np.unique(codes).tolist()) <= valid:
        raise ValueError("states contain unknown codes")

    pair = normalize_pair(*pair)
    events: list[Event] = []
    active = codes != int(ProximityState.CLEAR)
    i, n = 0, len(codes)
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and active[j + 1]:
            j += 1
        has_collision = bool(np.any(codes[i : j + 1] == int(ProximityState.COLLISION)))
        kind = COLLISION if has_collision else NEAR_MISS
        events.append(Event(pair, float(times[i]), float(times[j]), kind))
        i = j + 1
    return events
