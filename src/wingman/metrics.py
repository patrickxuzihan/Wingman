"""Metrics and matching rules of the evaluation protocol (GUIDE.md, section 5.7).

Every ``evaluate_*`` function returns a JSON-ready dict. Undefined values (an empty bin,
a rate with a zero denominator) are ``None`` rather than NaN.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from wingman.annotations import DroneAnnotation, FrameAnnotation
from wingman.assignment import match_with_gate
from wingman.geometry import angle_between_deg
from wingman.labels import ALL_LABELS, CONFIG_CLASSES, FAR, configuration_label
from wingman.protocol import Protocol
from wingman.proximity import COLLISION, INTERFERENCE, Event

FloatArray = NDArray[np.float64]

# ---------------------------------------------------------------------------
# Summaries and bins
# ---------------------------------------------------------------------------


def safe_ratio(numerator: float, denominator: float) -> float | None:
    return None if denominator == 0 else float(numerator) / float(denominator)


def summarize(values: ArrayLike) -> dict[str, Any]:
    """Count, mean, median and 90th percentile (linear interpolation)."""
    v = np.asarray(values, dtype=float).ravel()
    if v.size == 0:
        return {"count": 0, "mean": None, "median": None, "p90": None}
    if not np.all(np.isfinite(v)):
        raise ValueError("values must be finite")
    return {
        "count": int(v.size),
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "p90": float(np.percentile(v, 90)),
    }


def bin_index(values: ArrayLike, edges: Sequence[float]) -> NDArray[np.int_]:
    """Bin of each value. Bins are [e_k, e_k+1); the last bin [e_last, inf) is open."""
    v = np.asarray(values, dtype=float)
    e = np.asarray(edges, dtype=float)
    if np.any(v < e[0]):
        raise ValueError("value below the first bin edge")
    return np.searchsorted(e, v, side="right") - 1


def bin_labels(edges: Sequence[float]) -> list[str]:
    labels = [f"[{a:g}, {b:g})" for a, b in zip(edges[:-1], edges[1:], strict=True)]
    return [*labels, f"[{edges[-1]:g}, inf)"]


def binned_summaries(
    values: ArrayLike, keys: ArrayLike, edges: Sequence[float]
) -> list[dict[str, Any]]:
    """:func:`summarize` of ``values`` grouped by the bin of ``keys``."""
    v = np.asarray(values, dtype=float)
    idx = bin_index(keys, edges)
    return [{"bin": label, **summarize(v[idx == k])} for k, label in enumerate(bin_labels(edges))]


def binned_rates(flags: ArrayLike, keys: ArrayLike, edges: Sequence[float]) -> list[dict[str, Any]]:
    """Fraction of true ``flags`` in each bin of ``keys``."""
    f = np.asarray(flags, dtype=bool)
    idx = bin_index(keys, edges)
    out = []
    for k, label in enumerate(bin_labels(edges)):
        in_bin = f[idx == k]
        out.append(
            {"bin": label, "count": int(in_bin.size), "rate": safe_ratio(in_bin.sum(), in_bin.size)}
        )
    return out


# ---------------------------------------------------------------------------
# Q1: relative localization
# ---------------------------------------------------------------------------


def pairwise_distances(a: ArrayLike, b: ArrayLike) -> FloatArray:
    a = np.asarray(a, dtype=float).reshape(-1, 2)
    b = np.asarray(b, dtype=float).reshape(-1, 2)
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)


def match_centers(
    pred_uv: ArrayLike, gt_uv: ArrayLike, max_dist_px: float
) -> list[tuple[int, int]]:
    """(prediction, ground truth) index pairs, matched on image-centre distance."""
    d = pairwise_distances(pred_uv, gt_uv)
    return match_with_gate(d, d <= max_dist_px)


def relative_position_errors(p_hat: ArrayLike, p: ArrayLike) -> dict[str, FloatArray]:
    """Per-neighbour errors for matched predictions ``p_hat`` and ground truth ``p``."""
    p_hat = np.asarray(p_hat, dtype=float).reshape(-1, 3)
    p = np.asarray(p, dtype=float).reshape(-1, 3)
    if p_hat.shape != p.shape:
        raise ValueError("p_hat and p must have the same shape")
    if p.shape[0] == 0:
        empty = np.zeros(0)
        return {
            "distance_m": empty,
            "relative_distance": empty,
            "bearing_deg": empty,
            "position_m": empty,
        }
    r = np.linalg.norm(p, axis=-1)
    r_hat = np.linalg.norm(p_hat, axis=-1)
    distance = np.abs(r_hat - r)
    return {
        "distance_m": distance,
        "relative_distance": distance / r,
        "bearing_deg": angle_between_deg(p_hat, p),
        "position_m": np.linalg.norm(p_hat - p, axis=-1),
    }


def confusion_matrix(
    gt: Sequence[str], pred: Sequence[str], classes: Sequence[str]
) -> NDArray[np.int_]:
    """Rows are ground-truth classes, columns are predicted classes."""
    if len(gt) != len(pred):
        raise ValueError("gt and pred must have the same length")
    index = {c: i for i, c in enumerate(classes)}
    unknown = (set(gt) | set(pred)) - set(index)
    if unknown:
        raise ValueError(f"labels not in classes: {sorted(unknown)}")
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for g, p in zip(gt, pred, strict=True):
        cm[index[g], index[p]] += 1
    return cm


def accuracy(gt: Sequence[str], pred: Sequence[str]) -> float | None:
    if len(gt) != len(pred):
        raise ValueError("gt and pred must have the same length")
    return safe_ratio(sum(g == p for g, p in zip(gt, pred, strict=True)), len(gt))


def macro_f1(gt: Sequence[str], pred: Sequence[str], classes: Sequence[str]) -> float | None:
    """Mean F1 over the classes that occur in the ground truth."""
    if len(gt) != len(pred):
        raise ValueError("gt and pred must have the same length")
    g = np.asarray(gt, dtype=object)
    p = np.asarray(pred, dtype=object)
    scores = []
    for c in classes:
        support = int(np.sum(g == c))
        if support == 0:
            continue
        tp = int(np.sum((g == c) & (p == c)))
        fp = int(np.sum((p == c) & (g != c)))
        fn = support - tp
        scores.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores)) if scores else None


def _index_predictions(
    gt_frames: Sequence[FrameAnnotation], pred_frames: Sequence[FrameAnnotation]
) -> dict[str, FrameAnnotation]:
    gt_ids = [f.frame_id for f in gt_frames]
    if len(set(gt_ids)) != len(gt_ids):
        raise ValueError("duplicate frame_id in ground truth")
    by_id: dict[str, FrameAnnotation] = {}
    for f in pred_frames:
        if f.frame_id in by_id:
            raise ValueError(f"duplicate frame_id {f.frame_id!r} in predictions")
        by_id[f.frame_id] = f
    unknown = set(by_id) - set(gt_ids)
    if unknown:
        raise ValueError(f"predictions for unknown frames: {sorted(unknown)[:5]}")
    return by_id


def _drones(frame: FrameAnnotation | None) -> tuple[DroneAnnotation, ...]:
    return () if frame is None else frame.drones


def evaluate_relative_position(
    gt_frames: Sequence[FrameAnnotation],
    pred_frames: Sequence[FrameAnnotation],
    protocol: Protocol,
) -> dict[str, Any]:
    """Q1 metrics: detection, position errors (overall and by distance), configuration."""
    preds = _index_predictions(gt_frames, pred_frames)
    tp = fp = fn = 0
    p_hat_list: list[tuple[float, float, float]] = []
    p_list: list[tuple[float, float, float]] = []
    for gt in gt_frames:
        pred_drones = _drones(preds.get(gt.frame_id))
        pairs = match_centers(
            [d.center_uv for d in pred_drones],
            [d.center_uv for d in gt.drones],
            protocol.matching.q1_center_px,
        )
        tp += len(pairs)
        fp += len(pred_drones) - len(pairs)
        fn += len(gt.drones) - len(pairs)
        for i_pred, j_gt in pairs:
            p_true = gt.drones[j_gt].p_level
            p_pred = pred_drones[i_pred].p_level
            if p_true is None or p_pred is None:
                raise ValueError(f"frame {gt.frame_id!r}: Q1 needs p_level on both sides")
            p_hat_list.append(p_pred)
            p_list.append(p_true)

    p_hat = np.asarray(p_hat_list, dtype=float).reshape(-1, 3)
    p = np.asarray(p_list, dtype=float).reshape(-1, 3)
    errors = relative_position_errors(p_hat, p)
    distances = np.linalg.norm(p, axis=-1)
    edges = protocol.bins.q1_distance_m

    thresholds = protocol.configuration
    gt_labels = [configuration_label(x, thresholds) for x in p]
    pred_labels = [configuration_label(x, thresholds) for x in p_hat]
    keep = [g != FAR for g in gt_labels]
    gt_cfg = [g for g, k in zip(gt_labels, keep, strict=True) if k]
    pred_cfg = [q for q, k in zip(pred_labels, keep, strict=True) if k]

    return {
        "protocol_version": protocol.version,
        "protocol_digest": protocol.digest,
        "detection": {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": safe_ratio(tp, tp + fp),
            "recall": safe_ratio(tp, tp + fn),
        },
        "errors": {name: summarize(values) for name, values in errors.items()},
        "errors_by_distance": {
            name: binned_summaries(values, distances, edges) for name, values in errors.items()
        },
        "configuration": {
            "count": len(gt_cfg),
            "accuracy": accuracy(gt_cfg, pred_cfg),
            "macro_f1": macro_f1(gt_cfg, pred_cfg, CONFIG_CLASSES),
            "classes": list(ALL_LABELS),
            "confusion_matrix": confusion_matrix(gt_cfg, pred_cfg, ALL_LABELS).tolist(),
        },
    }


# ---------------------------------------------------------------------------
# Q2: detection and ranging
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DetectionMatchRule:
    """How a predicted box may match a ground-truth box.

    - Placeholder boxes (square, with a side in ``placeholder_sides``) match on centre
      distance <= the corresponding ``placeholder_center_px``.
    - Other ground-truth boxes smaller than ``tiny_size_px`` match on centre distance
      <= ``tiny_center_px``.
    - Everything else needs IoU >= ``iou``.

    With the defaults there are no placeholders and no tiny rule (plain IoU matching).
    """

    iou: float
    tiny_size_px: float = 0.0
    tiny_center_px: float = 0.0
    placeholder_sides: tuple[float, ...] = ()
    placeholder_center_px: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if len(self.placeholder_sides) != len(self.placeholder_center_px):
            raise ValueError("one centre limit per placeholder side is required")

    @classmethod
    def from_protocol(cls, protocol: Protocol) -> DetectionMatchRule:
        m = protocol.matching
        return cls(
            m.q2_iou,
            m.q2_tiny_size_px,
            m.q2_tiny_center_px,
            m.q2_placeholder_sides_px,
            m.q2_placeholder_center_px,
        )

    def placeholder_index(self, width: float, height: float) -> int | None:
        """Which placeholder size a box is, or None for a real box."""
        for i, side in enumerate(self.placeholder_sides):
            if abs(width - side) < 1e-6 and abs(height - side) < 1e-6:
                return i
        return None


def _boxes(values: ArrayLike) -> FloatArray:
    return np.asarray(values, dtype=float).reshape(-1, 4)


def iou_matrix(boxes_a: ArrayLike, boxes_b: ArrayLike) -> FloatArray:
    a, b = _boxes(boxes_a), _boxes(boxes_b)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0.0, None) * np.clip(y1 - y0, 0.0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def _box_centers(boxes: FloatArray) -> FloatArray:
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=-1)


def detection_match_matrices(
    pred_boxes: ArrayLike, gt_boxes: ArrayLike, rule: DetectionMatchRule
) -> tuple[NDArray[np.bool_], FloatArray]:
    """Feasibility and cost (lower is better) for every (prediction, ground truth) pair."""
    pred, gt = _boxes(pred_boxes), _boxes(gt_boxes)
    iou = iou_matrix(pred, gt)
    dist = pairwise_distances(_box_centers(pred), _box_centers(gt))
    widths, heights = gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1]
    gt_size = np.sqrt(widths * heights)
    # Centre-distance limit per ground-truth box; 0 means "match on IoU".
    limit = np.zeros(len(gt))
    for j, (w, h) in enumerate(zip(widths, heights, strict=True)):
        k = rule.placeholder_index(w, h)
        if k is not None:
            limit[j] = rule.placeholder_center_px[k]
        elif gt_size[j] < rule.tiny_size_px:
            limit[j] = rule.tiny_center_px
    by_centre = (limit > 0)[None, :]
    feasible = np.where(by_centre, dist <= limit[None, :], iou >= rule.iou)
    with np.errstate(divide="ignore", invalid="ignore"):
        centre_cost = np.where(limit[None, :] > 0, dist / limit[None, :], dist)
    cost = np.where(by_centre, centre_cost, 1.0 - iou)
    return feasible, cost


def match_detections(
    pred_boxes: ArrayLike, gt_boxes: ArrayLike, rule: DetectionMatchRule
) -> list[tuple[int, int]]:
    """One-to-one (prediction, ground truth) matches for one frame."""
    feasible, cost = detection_match_matrices(pred_boxes, gt_boxes, rule)
    return match_with_gate(cost, feasible)


def greedy_match_by_score(
    pred_boxes: ArrayLike, scores: ArrayLike, gt_boxes: ArrayLike, rule: DetectionMatchRule
) -> NDArray[np.bool_]:
    """True-positive flag per prediction, matching in order of decreasing score (as
    used for AP): each prediction takes the cheapest still-unmatched feasible target."""
    s = np.asarray(scores, dtype=float).ravel()
    feasible, cost = detection_match_matrices(pred_boxes, gt_boxes, rule)
    if feasible.shape[0] != s.size:
        raise ValueError("one score per predicted box is required")
    taken = np.zeros(feasible.shape[1], dtype=bool)
    is_tp = np.zeros(s.size, dtype=bool)
    for i in np.argsort(-s, kind="stable"):
        candidates = feasible[i] & ~taken
        if candidates.any():
            j = int(np.argmin(np.where(candidates, cost[i], np.inf)))
            taken[j] = True
            is_tp[i] = True
    return is_tp


def precision_recall_curve(
    scores: ArrayLike, is_tp: ArrayLike, n_gt: int
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Precision and recall after each detection, in order of decreasing score."""
    s = np.asarray(scores, dtype=float).ravel()
    tp = np.asarray(is_tp, dtype=bool).ravel()
    if s.shape != tp.shape:
        raise ValueError("scores and is_tp must have the same length")
    if n_gt <= 0:
        raise ValueError("n_gt must be positive")
    order = np.argsort(-s, kind="stable")
    cum_tp = np.cumsum(tp[order])
    cum_fp = np.cumsum(~tp[order])
    precision = cum_tp / (cum_tp + cum_fp)
    recall = cum_tp / n_gt
    return precision, recall, s[order]


def average_precision(scores: ArrayLike, is_tp: ArrayLike, n_gt: int) -> float | None:
    """All-point interpolated AP (area under the precision envelope)."""
    if n_gt == 0:
        return None
    if np.asarray(scores).size == 0:
        return 0.0
    precision, recall, _ = precision_recall_curve(scores, is_tp, n_gt)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    steps = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[steps + 1] - mrec[steps]) * mpre[steps + 1]))


def best_f1_threshold(scores: ArrayLike, is_tp: ArrayLike, n_gt: int) -> float | None:
    """Score threshold (keep detections with score >= threshold) that maximises F1.

    Ties go to the higher threshold. Use it on the validation set only.
    """
    s = np.asarray(scores, dtype=float).ravel()
    if n_gt == 0 or s.size == 0:
        return None
    precision, recall, sorted_scores = precision_recall_curve(s, is_tp, n_gt)
    # Only the last detection of a run of equal scores is a valid cut.
    ends = np.flatnonzero(np.append(sorted_scores[1:] != sorted_scores[:-1], True))
    p, r = precision[ends], recall[ends]
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    return float(sorted_scores[ends[int(np.argmax(f1))]])


def evaluate_detection(
    gt_frames: Sequence[FrameAnnotation],
    pred_frames: Sequence[FrameAnnotation],
    rule: DetectionMatchRule,
    size_edges: Sequence[float],
    distance_edges: Sequence[float],
    score_threshold: float,
) -> dict[str, Any]:
    """Q2 metrics: AP, the operating point, recall by size and distance, range error.

    Recall by size uses real boxes only; placeholder boxes get their own recall.
    """
    preds = _index_predictions(gt_frames, pred_frames)
    all_scores: list[float] = []
    all_tp: list[bool] = []
    tp = fp = 0
    gt_sizes: list[float] = []
    gt_hit: list[bool] = []
    placeholder_hits: dict[str, list[bool]] = {f"{s:g}": [] for s in rule.placeholder_sides}
    n_gt = 0
    dist_keys: list[float] = []
    dist_hit: list[bool] = []
    range_true: list[float] = []
    range_pred: list[float] = []

    for gt in gt_frames:
        pred_drones = _drones(preds.get(gt.frame_id))
        if any(d.score is None for d in pred_drones):
            raise ValueError(f"frame {gt.frame_id!r}: every prediction needs a score")
        scores = [float(d.score) for d in pred_drones]  # type: ignore[arg-type]
        gt_boxes = [d.bbox_xyxy for d in gt.drones]
        all_scores.extend(scores)
        all_tp.extend(
            greedy_match_by_score([d.bbox_xyxy for d in pred_drones], scores, gt_boxes, rule)
        )

        kept = [d for d in pred_drones if d.score is not None and d.score >= score_threshold]
        pairs = match_detections([d.bbox_xyxy for d in kept], gt_boxes, rule)
        tp += len(pairs)
        fp += len(kept) - len(pairs)
        hit = np.zeros(len(gt.drones), dtype=bool)
        for i_pred, j_gt in pairs:
            hit[j_gt] = True
            r_true = gt.drones[j_gt].distance_m
            r_pred = kept[i_pred].distance_m
            if r_true is not None and r_pred is not None:
                range_true.append(r_true)
                range_pred.append(r_pred)
        for j, d in enumerate(gt.drones):
            n_gt += 1
            x0, y0, x1, y1 = d.bbox_xyxy
            k = rule.placeholder_index(x1 - x0, y1 - y0)
            if k is None:
                gt_sizes.append(d.size_px)
                gt_hit.append(bool(hit[j]))
            else:
                placeholder_hits[f"{rule.placeholder_sides[k]:g}"].append(bool(hit[j]))
            if d.distance_m is not None:
                dist_keys.append(d.distance_m)
                dist_hit.append(bool(hit[j]))

    r_true = np.asarray(range_true, dtype=float)
    abs_err = np.abs(np.asarray(range_pred, dtype=float) - r_true)
    rel_err = abs_err / r_true if r_true.size else abs_err
    return {
        "n_frames": len(gt_frames),
        "n_targets": n_gt,
        "average_precision": average_precision(all_scores, all_tp, n_gt),
        "operating_point": {
            "score_threshold": float(score_threshold),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": n_gt - tp,
            "precision": safe_ratio(tp, tp + fp),
            "recall": safe_ratio(tp, n_gt),
            "false_positives_per_frame": safe_ratio(fp, len(gt_frames)),
        },
        "recall_by_size": binned_rates(gt_hit, gt_sizes, size_edges),
        "recall_placeholder_boxes": {
            side: {"count": len(h), "rate": safe_ratio(sum(h), len(h))}
            for side, h in placeholder_hits.items()
        },
        "recall_by_distance": binned_rates(dist_hit, dist_keys, distance_edges),
        "range_error_m": summarize(abs_err),
        "relative_range_error": summarize(rel_err),
        "range_error_by_distance": {
            "abs_m": binned_summaries(abs_err, r_true, distance_edges),
            "relative": binned_summaries(rel_err, r_true, distance_edges),
        },
    }


# ---------------------------------------------------------------------------
# Q3: simulation events
# ---------------------------------------------------------------------------


def event_match_flags(
    gt_events: Sequence[Event], pred_events: Sequence[Event], tolerance_s: float
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Match events one-to-one: same pair and time intervals that overlap within
    ``tolerance_s``. Returns matched flags for ground-truth and predicted events."""
    n, m = len(gt_events), len(pred_events)
    feasible = np.zeros((n, m), dtype=bool)
    cost = np.zeros((n, m))
    for i, g in enumerate(gt_events):
        for j, p in enumerate(pred_events):
            overlap = g.start_s <= p.end_s + tolerance_s and p.start_s <= g.end_s + tolerance_s
            feasible[i, j] = g.pair == p.pair and overlap
            cost[i, j] = abs((g.start_s + g.end_s) / 2 - (p.start_s + p.end_s) / 2)
    gt_matched = np.zeros(n, dtype=bool)
    pred_matched = np.zeros(m, dtype=bool)
    for i, j in match_with_gate(cost, feasible):
        gt_matched[i] = True
        pred_matched[j] = True
    return gt_matched, pred_matched


def evaluate_events(
    gt_events: Sequence[Event], pred_events: Sequence[Event], tolerance_s: float
) -> dict[str, Any]:
    gt_matched, pred_matched = event_match_flags(gt_events, pred_events, tolerance_s)
    gt_kinds = np.asarray([e.kind for e in gt_events], dtype=object)
    pred_kinds = np.asarray([e.kind for e in pred_events], dtype=object)
    return {
        "n_gt": len(gt_events),
        "n_pred": len(pred_events),
        "n_matched": int(gt_matched.sum()),
        "recall": safe_ratio(gt_matched.sum(), len(gt_events)),
        "precision": safe_ratio(pred_matched.sum(), len(pred_events)),
        "recall_by_kind": {
            k: safe_ratio(gt_matched[gt_kinds == k].sum(), int(np.sum(gt_kinds == k)))
            for k in (INTERFERENCE, COLLISION)
        },
        "precision_by_kind": {
            k: safe_ratio(pred_matched[pred_kinds == k].sum(), int(np.sum(pred_kinds == k)))
            for k in (INTERFERENCE, COLLISION)
        },
    }
