import math

import numpy as np
import pytest

from wingman.annotations import DroneAnnotation, FrameAnnotation
from wingman.labels import ABOVE, AHEAD, ALL_LABELS, CONFIG_CLASSES, FAR, SIDE
from wingman.metrics import (
    DetectionMatchRule,
    accuracy,
    average_precision,
    best_f1_threshold,
    bin_index,
    bin_labels,
    binned_rates,
    confusion_matrix,
    detection_match_matrices,
    evaluate_detection,
    evaluate_events,
    evaluate_relative_position,
    greedy_match_by_score,
    iou_matrix,
    macro_f1,
    relative_position_errors,
    summarize,
)
from wingman.protocol import load_protocol
from wingman.proximity import COLLISION, INTERFERENCE, Event

PROTOCOL = load_protocol()


def drone(u, v, p=None, size=10.0, score=None, range_m=None) -> DroneAnnotation:
    half = size / 2
    return DroneAnnotation(
        center_uv=(u, v),
        bbox_xyxy=(u - half, v - half, u + half, v + half),
        p_level=p,
        range_m=range_m,
        score=score,
    )


def frame(frame_id: str, *drones: DroneAnnotation) -> FrameAnnotation:
    return FrameAnnotation(frame_id, "seq", 320, 320, drones)


# --- summaries and bins -----------------------------------------------------


def test_summarize() -> None:
    s = summarize([1.0, 2.0, 3.0, 4.0])
    assert s == {"count": 4, "mean": 2.5, "median": 2.5, "p90": pytest.approx(3.7)}
    assert summarize([]) == {"count": 0, "mean": None, "median": None, "p90": None}


def test_bins_are_half_open_with_an_open_last_bin() -> None:
    edges = [0.0, 0.5, 1.0, 2.0]
    idx = bin_index([0.0, 0.49, 0.5, 1.0, 1.99, 2.0, 50.0], edges)
    assert idx.tolist() == [0, 0, 1, 2, 2, 3, 3]
    assert bin_labels(edges) == ["[0, 0.5)", "[0.5, 1)", "[1, 2)", "[2, inf)"]
    with pytest.raises(ValueError, match="below the first bin edge"):
        bin_index([-0.1], edges)


def test_binned_rates() -> None:
    rates = binned_rates([True, False, True, True], [1.0, 3.0, 3.5, 10.0], [0.0, 2.0, 5.0])
    assert [r["count"] for r in rates] == [1, 2, 1]
    assert [r["rate"] for r in rates] == [1.0, 0.5, 1.0]
    assert binned_rates([], [], [0.0, 1.0])[0] == {"bin": "[0, 1)", "count": 0, "rate": None}


# --- Q1 ---------------------------------------------------------------------


def test_relative_position_errors_hand_computed() -> None:
    errors = relative_position_errors([[1.1, 0, 0], [0, 0, 2]], [[1, 0, 0], [0, 2, 0]])
    np.testing.assert_allclose(errors["distance_m"], [0.1, 0.0], atol=1e-12)
    np.testing.assert_allclose(errors["relative_distance"], [0.1, 0.0], atol=1e-12)
    np.testing.assert_allclose(errors["bearing_deg"], [0.0, 90.0], atol=1e-12)
    np.testing.assert_allclose(errors["position_m"], [0.1, 2 * math.sqrt(2)], atol=1e-12)


def test_ground_truth_as_prediction_gives_zero_error() -> None:
    gt = [
        frame("a", drone(100, 100, (0.6, 0.1, 0.0)), drone(200, 50, (0.4, -0.2, 0.5))),
        frame("b", drone(160, 160, (1.5, 0.0, 0.1))),
        frame("c"),
    ]
    result = evaluate_relative_position(gt, gt, PROTOCOL)
    assert result["detection"]["precision"] == 1.0
    assert result["detection"]["recall"] == 1.0
    for summary in result["errors"].values():
        assert summary["count"] == 3
        assert summary["mean"] == 0.0
        assert summary["p90"] == 0.0
    assert result["configuration"]["accuracy"] == 1.0
    assert result["configuration"]["macro_f1"] == 1.0
    assert result["protocol_digest"] == PROTOCOL.digest


def test_q1_known_offset() -> None:
    gt = [frame("a", drone(100, 100, (0.5, 0.0, 0.0)))]
    pred = [frame("a", drone(103, 104, (0.6, 0.0, 0.0)))]
    result = evaluate_relative_position(gt, pred, PROTOCOL)
    assert result["errors"]["distance_m"]["mean"] == pytest.approx(0.1)
    assert result["errors"]["relative_distance"]["mean"] == pytest.approx(0.2)
    assert result["errors"]["bearing_deg"]["mean"] == pytest.approx(0.0)
    by_distance = result["errors_by_distance"]["position_m"]
    assert [b["count"] for b in by_distance] == [0, 1, 0, 0]  # GT distance 0.5 -> [0.5, 1)


def test_q1_counts_misses_and_false_positives() -> None:
    radius = PROTOCOL.matching.q1_center_px
    gt = [frame("a", drone(100, 100, (0.5, 0, 0)), drone(200, 200, (0.7, 0, 0)))]
    pred = [frame("a", drone(100 + radius, 100, (0.5, 0, 0)), drone(250, 200, (0.7, 0, 0)))]
    det = evaluate_relative_position(gt, pred, PROTOCOL)["detection"]
    assert (det["true_positives"], det["false_positives"], det["false_negatives"]) == (1, 1, 1)
    assert det["precision"] == 0.5


def test_q1_rejects_predictions_for_unknown_frames() -> None:
    with pytest.raises(ValueError, match="unknown frames"):
        evaluate_relative_position([frame("a")], [frame("b")], PROTOCOL)


def test_configuration_metrics_hand_computed() -> None:
    gt = [AHEAD, AHEAD, SIDE, ABOVE]
    pred = [AHEAD, SIDE, SIDE, FAR]
    assert accuracy(gt, pred) == 0.5
    # F1: ahead 2/3, side 2/3, above 0 -> mean 4/9 (classes without support are skipped)
    assert macro_f1(gt, pred, CONFIG_CLASSES) == pytest.approx(4 / 9)
    cm = confusion_matrix(gt, pred, ALL_LABELS)
    assert cm[ALL_LABELS.index(AHEAD), ALL_LABELS.index(SIDE)] == 1
    assert cm[ALL_LABELS.index(ABOVE), ALL_LABELS.index(FAR)] == 1
    assert cm.sum() == 4
    with pytest.raises(ValueError, match="not in classes"):
        confusion_matrix(["upside_down"], [AHEAD], ALL_LABELS)


# --- Q2 ---------------------------------------------------------------------


def test_iou_matrix() -> None:
    iou = iou_matrix([[0, 0, 2, 2]], [[1, 1, 3, 3], [0, 0, 2, 2], [5, 5, 6, 6]])
    np.testing.assert_allclose(iou, [[1 / 7, 1.0, 0.0]])


def test_tiny_targets_match_on_centre_distance() -> None:
    rule = DetectionMatchRule(iou=0.2, tiny_size_px=8.0, tiny_center_px=4.0)
    gt = [[98.0, 98.0, 102.0, 102.0]]  # 4 px box: tiny
    near = [[101.0, 98.0, 105.0, 102.0]]  # centre 3 px away, IoU 1/7
    far = [[103.0, 98.0, 107.0, 102.0]]  # centre 5 px away
    assert detection_match_matrices(near, gt, rule)[0].tolist() == [[True]]
    assert detection_match_matrices(far, gt, rule)[0].tolist() == [[False]]
    plain = DetectionMatchRule(iou=0.2)
    assert detection_match_matrices(near, gt, plain)[0].tolist() == [[False]]


def test_greedy_matching_gives_the_target_to_the_higher_score() -> None:
    rule = DetectionMatchRule(iou=0.5)
    gt = [[0, 0, 10, 10]]
    preds = [[0, 0, 10, 10], [1, 0, 11, 10]]
    assert greedy_match_by_score(preds, [0.4, 0.9], gt, rule).tolist() == [False, True]


def test_average_precision_hand_computed() -> None:
    # precision 1, 1/2, 2/3 at recall 1/3, 1/3, 2/3 -> AP = 1/3 * 1 + 1/3 * 2/3 = 5/9
    assert average_precision([0.9, 0.8, 0.7], [True, False, True], 3) == pytest.approx(5 / 9)
    assert average_precision([0.9, 0.8], [True, True], 2) == pytest.approx(1.0)
    assert average_precision([], [], 2) == 0.0
    assert average_precision([0.5], [False], 0) is None


def test_best_f1_threshold() -> None:
    assert best_f1_threshold([0.9, 0.8, 0.7, 0.6], [True, True, False, False], 2) == 0.8
    # Equal scores can only be cut together: 0.5 keeps both of them.
    assert best_f1_threshold([0.9, 0.5, 0.5], [True, True, False], 2) == 0.5
    assert best_f1_threshold([], [], 2) is None


def _q2_eval(gt, pred, threshold=0.5):
    return evaluate_detection(
        gt,
        pred,
        DetectionMatchRule.from_protocol(PROTOCOL),
        PROTOCOL.bins.q2_size_px,
        PROTOCOL.bins.q2_distance_m,
        threshold,
    )


def test_ground_truth_as_detections_gives_perfect_scores() -> None:
    gt = [
        frame(
            "a", drone(100, 100, size=4.0, range_m=650.0), drone(200, 200, size=40.0, range_m=90.0)
        ),
        frame("b", drone(50, 60, size=12.0, range_m=250.0)),
    ]
    pred = [
        FrameAnnotation(
            f.frame_id,
            f.sequence_id,
            f.width,
            f.height,
            tuple(
                drone(*d.center_uv, size=d.size_px, score=1.0, range_m=d.range_m) for d in f.drones
            ),
        )
        for f in gt
    ]
    result = _q2_eval(gt, pred)
    assert result["average_precision"] == pytest.approx(1.0)
    assert result["operating_point"]["recall"] == 1.0
    assert result["operating_point"]["precision"] == 1.0
    assert result["operating_point"]["false_positives_per_frame"] == 0.0
    assert result["range_error_m"]["mean"] == 0.0
    assert [b["rate"] for b in result["recall_by_size"] if b["count"]] == [1.0, 1.0, 1.0]


def test_recall_by_size_and_distance() -> None:
    gt = [
        frame(
            "a", drone(100, 100, size=4.0, range_m=650.0), drone(200, 200, size=40.0, range_m=90.0)
        )
    ]
    pred = [
        frame(
            "a",
            drone(200, 200, size=40.0, score=0.9, range_m=99.0),
            drone(10, 10, size=10.0, score=0.8),
        )
    ]
    result = _q2_eval(gt, pred)
    by_size = {b["bin"]: b for b in result["recall_by_size"]}
    assert by_size["[0, 8)"]["rate"] == 0.0
    assert by_size["[32, 64)"]["rate"] == 1.0
    by_distance = {b["bin"]: b for b in result["recall_by_distance"]}
    assert by_distance["[0, 100)"]["rate"] == 1.0
    assert by_distance["[400, 700)"]["rate"] == 0.0
    assert result["operating_point"]["false_positives"] == 1
    assert result["range_error_m"]["mean"] == pytest.approx(9.0)
    assert result["relative_range_error"]["mean"] == pytest.approx(0.1)


def test_score_threshold_drops_low_confidence_detections() -> None:
    gt = [frame("a", drone(100, 100, size=20.0))]
    pred = [frame("a", drone(100, 100, size=20.0, score=0.3))]
    assert _q2_eval(gt, pred, threshold=0.5)["operating_point"]["recall"] == 0.0
    assert _q2_eval(gt, pred, threshold=0.3)["operating_point"]["recall"] == 1.0


# --- Q3 ---------------------------------------------------------------------


def test_event_matching() -> None:
    tol = PROTOCOL.matching.event_tolerance_s
    gt = [
        Event(("a", "b"), 0.0, 2.0, INTERFERENCE),
        Event(("a", "c"), 5.0, 6.0, COLLISION),
    ]
    pred = [
        Event(("a", "b"), 2.0 + tol, 4.0, INTERFERENCE),  # gap equal to the tolerance: match
        Event(("a", "c"), 6.0 + tol + 0.5, 9.0, COLLISION),  # too late
        Event(("b", "c"), 0.0, 1.0, INTERFERENCE),  # wrong pair
    ]
    result = evaluate_events(gt, pred, tol)
    assert result["recall"] == 0.5
    assert result["precision"] == pytest.approx(1 / 3)
    assert result["recall_by_kind"] == {INTERFERENCE: 1.0, COLLISION: 0.0}
    assert result["precision_by_kind"] == {INTERFERENCE: 0.5, COLLISION: 0.0}


def test_identical_events_match_perfectly() -> None:
    events = [Event(("a", "b"), 0.0, 1.0, COLLISION), Event(("a", "b"), 3.0, 4.0, INTERFERENCE)]
    result = evaluate_events(events, events, 0.0)
    assert result["recall"] == 1.0
    assert result["precision"] == 1.0
    assert evaluate_events([], [], 1.0)["recall"] is None


def test_placeholder_boxes_match_on_centre_distance() -> None:
    rule = DetectionMatchRule.from_protocol(PROTOCOL)
    assert rule.placeholder_index(16.0, 16.0) == 1
    assert rule.placeholder_index(16.0, 15.0) is None
    gt = [[92.0, 92.0, 108.0, 108.0]]  # 16x16 placeholder centred at (100, 100)
    near = [[102.0, 97.0, 108.0, 103.0]]  # 6x6 box, centre 5 px away, IoU 36/256
    far = [[106.0, 97.0, 112.0, 103.0]]  # centre 9 px away
    assert detection_match_matrices(near, gt, rule)[0].tolist() == [[True]]
    assert detection_match_matrices(far, gt, rule)[0].tolist() == [[False]]
    assert detection_match_matrices(near, gt, DetectionMatchRule(iou=0.2))[0].tolist() == [[False]]


def test_recall_reports_placeholders_apart_from_real_boxes() -> None:
    gt = [frame("a", drone(100, 100, size=6.0, range_m=1500.0), drone(200, 200, size=40.0))]
    pred = [frame("a", drone(102, 101, size=6.0, score=0.9))]
    result = _q2_eval(gt, pred)
    assert sum(b["count"] for b in result["recall_by_size"]) == 1  # the 40 px box only
    assert result["recall_placeholder_boxes"]["6"] == {"count": 1, "rate": 1.0}
    assert result["recall_placeholder_boxes"]["16"] == {"count": 0, "rate": None}
    assert result["operating_point"]["recall"] == 0.5
