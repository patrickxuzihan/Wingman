import re

import pytest
import yaml

from wingman.protocol import DEFAULT_PROTOCOL_PATH, load_protocol, parse_protocol


def _raw() -> dict:
    return yaml.safe_load(DEFAULT_PROTOCOL_PATH.read_text(encoding="utf-8"))


def test_default_protocol_loads() -> None:
    protocol = load_protocol()
    assert protocol.version.startswith("v")
    assert protocol.configuration.theta_s_deg < protocol.configuration.theta_v_deg
    assert protocol.q1_size_wh == (320, 320)
    assert protocol.proximity.near_miss_vertical_m < protocol.proximity.near_miss_horizontal_m
    assert len(protocol.digest) == 64


def test_digest_ignores_comments_key_order_and_line_endings(tmp_path) -> None:
    reordered = dict(reversed(list(_raw().items())))
    text = "# only a comment changed\n" + yaml.safe_dump(reordered, sort_keys=False)
    path = tmp_path / "protocol.yaml"
    path.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    assert load_protocol(path).digest == load_protocol().digest


def test_digest_changes_when_a_value_changes() -> None:
    raw = _raw()
    raw["configuration"]["theta_v_deg"] += 1.0
    assert parse_protocol(raw).digest != load_protocol().digest


def _set(section: str, key: str, value):
    def mutate(raw: dict) -> None:
        raw[section][key] = value

    return mutate


def _delete(section: str, key: str):
    def mutate(raw: dict) -> None:
        del raw[section][key]

    return mutate


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (_delete("matching", "q2_iou"), "missing keys ['q2_iou']"),
        (_set("bins", "extra_edges", [0.0, 1.0]), "unknown keys ['extra_edges']"),
        (_set("configuration", "theta_s_deg", 70.0), "theta_s_deg < theta_v_deg"),
        (_set("configuration", "phi_0_deg", 45.0), "phi_0_deg < 45"),
        (_set("configuration", "r_cfg_m", 0.0), "r_cfg_m must be positive"),
        (_set("bins", "q1_distance_m", [0.0, 1.0, 1.0]), "strictly increasing"),
        (_set("matching", "q2_iou", 1.5), "must be in (0, 1]"),
        (_set("matching", "q1_center_px", "16"), "must be a number"),
        (_set("latency", "timed_runs", True), "positive integer"),
        (_set("proximity", "near_miss_horizontal_m", 0.0), "must be positive"),
        (_set("proximity", "near_miss_vertical_m", "4.5"), "must be a number"),
        (_set("input", "q1_size_wh", [320.5, 320]), "two positive integers"),
        (_set("matching", "q2_placeholder_center_px", [4.0]), "must have 2 entries"),
        (_set("matching", "q2_placeholder_sides_px", [6.0, -16.0]), "must be positive"),
    ],
)
def test_invalid_protocols_are_rejected(mutate, message: str) -> None:
    raw = _raw()
    mutate(raw)
    with pytest.raises(ValueError, match=re.escape(message)):
        parse_protocol(raw)


def test_version_must_be_a_string() -> None:
    raw = _raw()
    raw["version"] = 1
    with pytest.raises(ValueError, match="version"):
        parse_protocol(raw)


# Digest of every frozen protocol version. A value change without a version bump fails
# here; after a bump, add the new version and keep the old ones.
FROZEN_DIGESTS = {
    "v1": "d12902e5d00db95f8ab568b3bbd016d096084658ba664c3ebf3e563613e89815",
    "v2": "bd5aabebbf431360a7e0d63509addcc1ed902b1edfd3c44a58b3940c4dd29fe5",
}


def test_frozen_protocol_has_not_changed() -> None:
    protocol = load_protocol()
    assert protocol.version in FROZEN_DIGESTS
    assert protocol.digest == FROZEN_DIGESTS[protocol.version]
