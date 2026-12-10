"""Load and validate the unified evaluation protocol (``configs/protocol.yaml``).

The file is parsed strictly: missing or unknown keys are errors, so a typo can't
silently fall back to a default. The digest is a SHA-256 of the parsed values in
canonical JSON form, so comments, key order and line endings don't change it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import yaml

from wingman.labels import ConfigurationThresholds

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL_PATH = REPO_ROOT / "configs" / "protocol.yaml"


@dataclass(frozen=True)
class ProximityParams:
    tau_over_span: tuple[float, float, float]
    sim_dt_s: float


@dataclass(frozen=True)
class MatchingParams:
    q1_center_px: float
    q2_iou: float
    q2_tiny_size_px: float
    q2_tiny_center_px: float
    q2_placeholder_sides_px: tuple[float, ...]
    q2_placeholder_center_px: tuple[float, ...]
    detfly_ap_iou: float
    event_tolerance_s: float


@dataclass(frozen=True)
class BinEdges:
    q1_distance_m: tuple[float, ...]
    q2_size_px: tuple[float, ...]
    q2_distance_m: tuple[float, ...]


@dataclass(frozen=True)
class LatencyParams:
    warmup_runs: int
    timed_runs: int
    intra_op_threads: int
    inter_op_threads: int
    batch_size: int


@dataclass(frozen=True)
class Protocol:
    version: str
    configuration: ConfigurationThresholds
    proximity: ProximityParams
    matching: MatchingParams
    bins: BinEdges
    q1_size_wh: tuple[int, int]
    latency: LatencyParams
    digest: str


def protocol_digest(raw: Mapping[str, Any]) -> str:
    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_protocol(path: Path | None = None) -> Protocol:
    path = DEFAULT_PROTOCOL_PATH if path is None else Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return parse_protocol(raw)


def parse_protocol(raw: Any) -> Protocol:
    root = _section(
        raw,
        "protocol",
        ["version", "configuration", "proximity", "matching", "bins", "input", "latency"],
    )
    version = root["version"]
    if not isinstance(version, str) or not version.startswith("v"):
        raise ValueError("version must be a string such as 'v0'")

    cfg = _section(
        root["configuration"],
        "configuration",
        ["theta_v_deg", "theta_s_deg", "phi_0_deg", "r_cfg_m"],
    )
    configuration = ConfigurationThresholds(**{k: _number(cfg, k) for k in cfg})

    prox = _section(root["proximity"], "proximity", ["tau_over_span", "sim_dt_s"])
    tau = _numbers(prox, "tau_over_span", length=3)
    if any(t <= 0 for t in tau):
        raise ValueError("proximity.tau_over_span must be positive")
    proximity = ProximityParams(
        tau_over_span=(tau[0], tau[1], tau[2]),
        sim_dt_s=_number(prox, "sim_dt_s", positive=True),
    )

    match = _section(
        root["matching"],
        "matching",
        [
            "q1_center_px",
            "q2_iou",
            "q2_tiny_size_px",
            "q2_tiny_center_px",
            "q2_placeholder_sides_px",
            "q2_placeholder_center_px",
            "detfly_ap_iou",
            "event_tolerance_s",
        ],
    )
    sides = _numbers(match, "q2_placeholder_sides_px")
    limits = _numbers(match, "q2_placeholder_center_px", length=len(sides))
    if any(v <= 0 for v in sides + limits):
        raise ValueError("placeholder sides and centre limits must be positive")
    matching = MatchingParams(
        q1_center_px=_number(match, "q1_center_px", positive=True),
        q2_iou=_fraction(match, "q2_iou"),
        q2_tiny_size_px=_number(match, "q2_tiny_size_px", positive=True),
        q2_tiny_center_px=_number(match, "q2_tiny_center_px", positive=True),
        q2_placeholder_sides_px=tuple(sides),
        q2_placeholder_center_px=tuple(limits),
        detfly_ap_iou=_fraction(match, "detfly_ap_iou"),
        event_tolerance_s=_number(match, "event_tolerance_s", non_negative=True),
    )

    bins_raw = _section(root["bins"], "bins", ["q1_distance_m", "q2_size_px", "q2_distance_m"])
    bins = BinEdges(**{k: _edges(bins_raw, k) for k in bins_raw})

    inp = _section(root["input"], "input", ["q1_size_wh"])
    size = _numbers(inp, "q1_size_wh", length=2)
    if any(s <= 0 or s != int(s) for s in size):
        raise ValueError("input.q1_size_wh must be two positive integers")

    lat = _section(
        root["latency"],
        "latency",
        ["warmup_runs", "timed_runs", "intra_op_threads", "inter_op_threads", "batch_size"],
    )
    latency = LatencyParams(**{k: _positive_int(lat, k) for k in lat})

    return Protocol(
        version=version,
        configuration=configuration,
        proximity=proximity,
        matching=matching,
        bins=bins,
        q1_size_wh=(int(size[0]), int(size[1])),
        latency=latency,
        digest=protocol_digest(raw),
    )


def _section(value: Any, name: str, keys: Sequence[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    missing = sorted(set(keys) - set(value))
    unknown = sorted(set(value) - set(keys))
    if missing or unknown:
        raise ValueError(f"{name}: missing keys {missing}, unknown keys {unknown}")
    return value


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _number(
    section: Mapping[str, Any], key: str, *, positive: bool = False, non_negative: bool = False
) -> float:
    value = section[key]
    if not _is_number(value):
        raise ValueError(f"{key} must be a number")
    if positive and value <= 0:
        raise ValueError(f"{key} must be positive")
    if non_negative and value < 0:
        raise ValueError(f"{key} must not be negative")
    return float(value)


def _fraction(section: Mapping[str, Any], key: str) -> float:
    value = _number(section, key)
    if not 0.0 < value <= 1.0:
        raise ValueError(f"{key} must be in (0, 1]")
    return value


def _positive_int(section: Mapping[str, Any], key: str) -> int:
    value = section[key]
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _numbers(section: Mapping[str, Any], key: str, *, length: int | None = None) -> list[float]:
    values = section[key]
    if not isinstance(values, list) or not all(_is_number(v) for v in values):
        raise ValueError(f"{key} must be a list of numbers")
    if length is not None and len(values) != length:
        raise ValueError(f"{key} must have {length} entries")
    return [float(v) for v in values]


def _edges(section: Mapping[str, Any], key: str) -> tuple[float, ...]:
    edges = _numbers(section, key)
    if len(edges) < 2 or edges[0] < 0 or any(b <= a for a, b in pairwise(edges)):
        raise ValueError(f"bins.{key} must be at least two strictly increasing values >= 0")
    return tuple(edges)
