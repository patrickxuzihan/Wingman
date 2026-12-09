import numpy as np
import pytest

from wingman.annotations import FrameAnnotation
from wingman.geometry import FORWARD_MOUNT, UP_MOUNT, PinholeCamera, level_to_camera
from wingman.labels import ABOVE, configuration_label
from wingman.metrics import DetectionMatchRule, evaluate_detection, evaluate_relative_position
from wingman.protocol import load_protocol
from wingman.synth import (
    RenderStyle,
    make_frames,
    render_frame,
    sample_visible_positions,
)

CAMERA = PinholeCamera.from_hfov(320, 320, 90.0)
PROTOCOL = load_protocol()
FLAT = RenderStyle(gradient=0.0, noise_std=0.0)


def test_labels_match_the_analytic_projection() -> None:
    positions = np.array([[1.0, 0.2, -0.1], [0.6, -0.1, 0.05]])
    image, frame = render_frame(CAMERA, positions, seed=1)
    assert image.shape == (320, 320)
    assert image.dtype == np.uint8
    assert len(frame.drones) == 2
    for drone, (x, y, z) in zip(frame.drones, positions, strict=True):
        # Forward camera, level observer: camera frame = (-y, -z, x).
        u = CAMERA.fx * -y / x + CAMERA.cx
        v = CAMERA.fy * -z / x + CAMERA.cy
        assert drone.center_uv == pytest.approx((u, v), abs=1e-9)
        assert drone.p_camera == pytest.approx((-y, -z, x), abs=1e-12)
        assert drone.p_level == pytest.approx((x, y, z), abs=1e-12)


@pytest.mark.parametrize(
    ("position", "angle_deg"),
    [
        ((1.0, 0.0, 0.0), 45.0),
        ((0.8, 0.31, -0.17), 45.0),
        ((0.5, -0.13, 0.22), 20.0),
        ((1.7, 0.4, 0.2), 0.0),
    ],
)
def test_rendered_centroid_matches_the_projected_centre(position, angle_deg: float) -> None:
    image, frame = render_frame(
        CAMERA, [position], style=FLAT, in_plane_angle_deg=angle_deg, seed=0
    )
    darkness = FLAT.background_level - image.astype(float)
    ys, xs = np.mgrid[0 : image.shape[0], 0 : image.shape[1]]
    centroid = (np.sum(xs * darkness) / darkness.sum(), np.sum(ys * darkness) / darkness.sum())
    error = np.hypot(*(np.asarray(centroid) - np.asarray(frame.drones[0].center_uv)))
    assert error < 0.1  # GUIDE requires < 0.5 px; observed values are ~0.01-0.05 px


def test_bounding_box_contains_the_drawn_drone() -> None:
    image, frame = render_frame(CAMERA, [(0.8, 0.1, 0.05)], style=FLAT, seed=0)
    x0, y0, x1, y1 = frame.drones[0].bbox_xyxy
    ys, xs = np.nonzero(image < FLAT.background_level)
    assert xs.min() >= np.floor(x0) and xs.max() <= np.ceil(x1)
    assert ys.min() >= np.floor(y0) and ys.max() <= np.ceil(y1)


def test_size_shrinks_with_depth() -> None:
    _, frame = render_frame(CAMERA, [(1.0, 0.0, 0.0), (2.0, 0.5, 0.0)], seed=0)
    near, far = frame.drones
    assert near.size_px / far.size_px == pytest.approx(2.0)


def test_hidden_neighbours_are_not_labelled() -> None:
    behind, outside = (-1.0, 0.0, 0.0), (1.0, 5.0, 0.0)
    _, frame = render_frame(CAMERA, [behind, outside, (1.0, 0.0, 0.0)], seed=0)
    assert [d.p_level for d in frame.drones] == [(1.0, 0.0, 0.0)]


def test_upward_camera_sees_a_neighbour_overhead() -> None:
    overhead = (0.05, 0.0, 0.5)
    _, forward = render_frame(CAMERA, [overhead], mount=FORWARD_MOUNT, seed=0)
    _, upward = render_frame(CAMERA, [overhead], mount=UP_MOUNT, seed=0)
    assert forward.drones == ()
    assert len(upward.drones) == 1
    assert configuration_label(upward.drones[0].p_level, PROTOCOL.configuration) == ABOVE
    expected = CAMERA.project(level_to_camera(overhead, UP_MOUNT))
    assert upward.drones[0].center_uv == pytest.approx(tuple(expected))


def test_rendering_is_deterministic() -> None:
    a, _ = render_frame(CAMERA, [(1.0, 0.1, 0.0)], seed=3)
    b, _ = render_frame(CAMERA, [(1.0, 0.1, 0.0)], seed=3)
    c, _ = render_frame(CAMERA, [(1.0, 0.1, 0.0)], seed=4)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert [f for _, f in make_frames(5, 3, CAMERA)] == [f for _, f in make_frames(5, 3, CAMERA)]


def test_sampled_positions_project_inside_the_margin() -> None:
    rng = np.random.default_rng(0)
    positions = sample_visible_positions(rng, CAMERA, 200, (0.3, 2.0), margin_px=16.0)
    uv = CAMERA.project(level_to_camera(positions, FORWARD_MOUNT))
    assert uv.min() >= 16.0 - 1e-9
    assert uv.max() <= CAMERA.width - 1 - 16.0 + 1e-9


def _as_predictions(frames: list[FrameAnnotation]) -> list[FrameAnnotation]:
    from dataclasses import replace

    return [replace(f, drones=tuple(replace(d, score=1.0) for d in f.drones)) for f in frames]


def test_ideal_detector_on_synthetic_frames_has_zero_error() -> None:
    gt = [frame for _, frame in make_frames(seed=7, n_frames=30, camera=CAMERA)]
    assert sum(len(f.drones) for f in gt) >= 30

    q1 = evaluate_relative_position(gt, gt, PROTOCOL)
    assert q1["detection"]["precision"] == 1.0
    assert q1["detection"]["recall"] == 1.0
    for summary in q1["errors"].values():
        assert summary["mean"] == 0.0
        assert summary["p90"] == 0.0
    assert q1["configuration"]["count"] > 0
    assert q1["configuration"]["accuracy"] == 1.0

    q2 = evaluate_detection(
        gt,
        _as_predictions(gt),
        DetectionMatchRule.from_protocol(PROTOCOL),
        PROTOCOL.bins.q2_size_px,
        PROTOCOL.bins.q2_distance_m,
        score_threshold=0.5,
    )
    assert q2["average_precision"] == pytest.approx(1.0)
    assert q2["operating_point"]["recall"] == 1.0
    assert q2["range_error_m"]["mean"] == 0.0
