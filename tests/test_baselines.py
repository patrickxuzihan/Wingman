import numpy as np
import pytest

from q1_fixtures import flight_labels
from wingman.annotations import FrameAnnotation
from wingman.baselines import (
    YOLO_RADIUS_M,
    locanet_detections,
    locanet_input,
    non_max_suppression,
    sphere_distance,
    yolo_boxes,
    yolo_detections,
    yolo_input,
)
from wingman.datasets.imrclab import labelled_frames
from wingman.opencv_camera import project_opencv
from wingman.q1 import prediction_frame

ANCHORS = np.array([[[1, 1], [2, 2], [4, 4]], [[3, 3], [5, 5], [9, 9]]], dtype=float)


def frames(n: int = 30):
    labels = flight_labels(n, seed=4, max_neighbours=1)
    found, _ = labelled_frames(labels, sequence_id="a/01", image_root="r")
    return [f for f in found if f.annotation.drones]


def logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def empty_maps() -> list[np.ndarray]:
    return [np.full((18, n, n), -20.0) for n in (20, 10)]


def put_box(maps, scale: int, anchor: int, row: int, col: int, values) -> None:
    maps[scale][6 * anchor : 6 * (anchor + 1), row, col] = values


def test_inputs_follow_the_training_of_each_method() -> None:
    images = np.array([[[0, 128], [255, 64]]], dtype=np.uint8)
    yolo, loca = yolo_input(images), locanet_input(images)
    assert yolo.shape == (1, 3, 2, 2)
    assert loca.shape == (1, 1, 2, 2)
    np.testing.assert_allclose(yolo[0, 2], images[0] / 255, atol=1e-6)
    np.testing.assert_allclose(loca[0, 0], [[-1, 0], [0.9921875, -0.5]])


def test_yolo_box_computed_by_hand() -> None:
    maps = empty_maps()
    # All offsets at sigmoid 0.5: the centre lies half a cell in, the size equals the anchor.
    put_box(maps, 0, 1, 3, 5, [0, 0, 0, 0, logit(0.9), logit(0.8)])
    boxes, scores = yolo_boxes(maps, ANCHORS)
    best = int(np.argmax(scores))
    assert scores[best] == pytest.approx(0.72)
    np.testing.assert_allclose(boxes[best], [88 - 16, 56 - 16, 88 + 16, 56 + 16])


def test_yolo_box_size_scales_with_the_square() -> None:
    maps = empty_maps()
    put_box(maps, 1, 0, 0, 0, [0, 0, logit(0.75), logit(0.25), 20, 20])
    boxes, scores = yolo_boxes(maps, ANCHORS)
    x0, y0, x1, y1 = boxes[int(np.argmax(scores))]
    assert x1 - x0 == pytest.approx(1.5**2 * 3 * 32)
    assert y1 - y0 == pytest.approx(0.5**2 * 3 * 32)


def test_suppression_keeps_the_strongest_of_overlapping_boxes() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]], dtype=float)
    assert non_max_suppression(boxes, np.array([0.5, 0.9, 0.7]), 0.45) == [1, 2]
    assert non_max_suppression(boxes[:0], np.zeros(0), 0.45) == []


def test_sphere_distance_is_exact_for_a_sphere() -> None:
    """The box sides are drawn where the viewing rays touch the sphere."""
    frame = frames()[0]
    for distance in (0.3, 0.8, 1.4):
        half_angle = np.arcsin(YOLO_RADIUS_M / distance)
        edges = [[np.sin(s * half_angle), 0.0, np.cos(half_angle)] for s in (-1, 1)]
        (u0, v0), (u1, v1) = project_opencv(edges, frame.camera_matrix, frame.dist_coeffs)
        assert v0 == pytest.approx(v1, abs=0.1)
        box = [u0, v0 - 5, u1, v1 + 5]
        assert sphere_distance(box, frame) == pytest.approx(distance, rel=1e-3)


def test_yolo_finds_the_labelled_position() -> None:
    """A box as wide as the sphere, at the labelled centre, gives the labelled position."""
    frame = frames()[0]
    (drone,) = frame.annotation.drones
    u, v = drone.center_uv
    focal = frame.camera_matrix[0, 0]
    distance = float(np.linalg.norm(drone.p_camera))
    width = 2 * YOLO_RADIUS_M * focal / distance
    maps = empty_maps()
    col, row = int(u // 16), int(v // 16)
    offset = [logit((x / 16 - c + 0.5) / 2) for x, c in ((u, col), (v, row))]
    size = logit(np.sqrt(width / 32) / 2)  # anchor 1 is 2 cells of 16 px wide
    put_box(maps, 0, 1, row, col, [*offset, size, size, 20, 20])
    (found,) = yolo_detections(maps, ANCHORS, frame, min_score=0.5)
    assert found.center_uv == pytest.approx((u, v), abs=1e-6)
    assert found.distance_m == pytest.approx(distance, rel=0.1)


def test_locanet_position_is_right_up_to_the_cell_size() -> None:
    for frame in frames():
        (drone,) = frame.annotation.drones
        raw = np.full((2, 40, 40), -20.0)
        u, v = drone.center_uv
        row, col = int((round(v) - 1) // 8), int((round(u) - 1) // 8)
        raw[:, row, col] = np.log(drone.p_camera[2]), 5.0
        raw[1, (row + 3) % 40, col] = 4.0  # weaker and close by: the same drone
        found = locanet_detections(raw, frame, min_score=0.5)
        assert np.abs(np.subtract(found[0].center_uv, (u, v))).max() <= 4.1
        if abs((row + 3) % 40 - row) < 5:
            assert len(found) == 1
        predicted: FrameAnnotation = prediction_frame(frame, found[:1])
        error = np.linalg.norm(np.subtract(predicted.drones[0].p_camera, drone.p_camera))
        assert error < 0.06 * np.linalg.norm(drone.p_camera)


def test_nothing_above_the_threshold_gives_no_detection() -> None:
    frame = frames()[0]
    assert yolo_detections(empty_maps(), ANCHORS, frame, 0.05) == []
    assert locanet_detections(np.full((2, 40, 40), -20.0), frame, 0.05) == []
