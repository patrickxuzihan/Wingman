"""Proximity interference and collision between two drones (GUIDE.md, section 5.4).

Each drone is an axis-aligned box in the world frame W with half-extents
(a_xy, a_xy, a_z), where a_xy = D / 2 for an airframe of span D. Along each axis i the
gap between two boxes is g_i = max(0, |delta_i| - (a_i^A + a_i^B)), where delta is the
difference between the two body centres.

- Collision: all three gaps are 0 (the boxes touch or overlap).
- Interference: not a collision, and g_i < tau_i on every axis.

When the two airframes differ, the thresholds use the larger span:
tau_i = k_i * max(D_A, D_B).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray

INTERFERENCE = "interference"
COLLISION = "collision"


class ProximityState(IntEnum):
    CLEAR = 0
    INTERFERENCE = 1
    COLLISION = 2


def half_extents(span_m: float, height_m: float) -> NDArray[np.float64]:
    if span_m <= 0 or height_m <= 0:
        raise ValueError("span and height must be positive")
    return np.array([span_m / 2.0, span_m / 2.0, height_m / 2.0])


def interference_thresholds(
    span_a_m: float, span_b_m: float, tau_over_span: Sequence[float]
) -> NDArray[np.float64]:
    if span_a_m <= 0 or span_b_m <= 0:
        raise ValueError("spans must be positive")
    tau = np.asarray(tau_over_span, dtype=float)
    if tau.shape != (3,) or np.any(tau <= 0):
        raise ValueError("tau_over_span must hold three positive numbers")
    return tau * max(span_a_m, span_b_m)


def axis_gaps(delta: ArrayLike, half_a: ArrayLike, half_b: ArrayLike) -> NDArray[np.float64]:
    """Per-axis gaps (..., 3) between two boxes whose centres differ by ``delta``."""
    delta = np.asarray(delta, dtype=float)
    reach = np.asarray(half_a, dtype=float) + np.asarray(half_b, dtype=float)
    return np.maximum(0.0, np.abs(delta) - reach)


def proximity_states(
    delta: ArrayLike, half_a: ArrayLike, half_b: ArrayLike, tau: ArrayLike
) -> NDArray[np.int_]:
    """State codes (...) as :class:`ProximityState` values, for centre differences (..., 3)."""
    gaps = axis_gaps(delta, half_a, half_b)
    tau = np.asarray(tau, dtype=float)
    collision = np.all(gaps == 0.0, axis=-1)
    interference = ~collision & np.all(gaps < tau, axis=-1)
    states = np.full(collision.shape, int(ProximityState.CLEAR))
    states[interference] = int(ProximityState.INTERFERENCE)
    states[collision] = int(ProximityState.COLLISION)
    return states


def proximity_state(
    delta: ArrayLike, half_a: ArrayLike, half_b: ArrayLike, tau: ArrayLike
) -> ProximityState:
    delta = np.asarray(delta, dtype=float)
    if delta.shape != (3,):
        raise ValueError("expected a single 3D centre difference")
    return ProximityState(int(proximity_states(delta, half_a, half_b, tau)))


def normalize_pair(a: str, b: str) -> tuple[str, str]:
    if a == b:
        raise ValueError("a pair needs two different drones")
    return (a, b) if a < b else (b, a)


@dataclass(frozen=True)
class Event:
    """A maximal stretch of time during which one pair is in interference or collision."""

    pair: tuple[str, str]
    start_s: float
    end_s: float
    kind: str

    def __post_init__(self) -> None:
        if self.kind not in (INTERFERENCE, COLLISION):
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
        kind = COLLISION if has_collision else INTERFERENCE
        events.append(Event(pair, float(times[i]), float(times[j]), kind))
        i = j + 1
    return events
