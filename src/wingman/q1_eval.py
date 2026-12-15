"""Run a Q1 model over packed splits and score it with the shared protocol. No torch here.

A model is any function from gray images (N, H, W) to outputs (N, 4, h, w) whose confidence
is already in [0, 1]; scripts pass an ONNX Runtime model, tests pass a stand-in.
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from wingman.annotations import FrameAnnotation
from wingman.inference import make_session, sigmoid
from wingman.metrics import best_f1_threshold, evaluate_relative_position, pairwise_distances
from wingman.pack import PackedSplit
from wingman.protocol import LatencyParams, Protocol
from wingman.q1 import Detection, decode, prediction_frame, prepare_input

Model = Callable[[NDArray[np.uint8]], NDArray[np.floating]]

# Detections below this are never considered, whatever threshold validation picks.
MIN_SCORE = 0.05


class OnnxQ1Model:
    """A Q1 model in ONNX format. The exported graph has a fixed batch size of one."""

    def __init__(self, path: Path, latency: LatencyParams) -> None:
        self._session = make_session(path, latency)
        self._input = self._session.get_inputs()[0].name

    def __call__(self, images: NDArray[np.uint8]) -> NDArray[np.floating]:
        outputs = []
        for x in prepare_input(images):
            confidence, regression = self._session.run(
                ["confidence", "regression"], {self._input: x[None]}
            )
            outputs.append(np.concatenate([sigmoid(confidence), regression], axis=1))
        return np.concatenate(outputs)


def detect(model: Model, pack: PackedSplit, batch: int = 16) -> list[list[Detection]]:
    """Detections of every frame, in pack order."""
    found: list[list[Detection]] = []
    for start in range(0, len(pack), batch):
        outputs = model(np.asarray(pack.images[start : start + batch]))
        found += [decode(o, MIN_SCORE) for o in outputs]
    return found


def true_positive_flags(
    detections: Sequence[Detection], frame: FrameAnnotation, max_dist_px: float
) -> NDArray[np.bool_]:
    """Match in order of decreasing score, each detection to the nearest free drone."""
    flags = np.zeros(len(detections), dtype=bool)
    if not detections or not frame.drones:
        return flags
    distance = pairwise_distances(
        [d.center_uv for d in detections], [d.center_uv for d in frame.drones]
    )
    for i in np.argsort([-d.score for d in detections], kind="stable"):
        j = int(np.argmin(distance[i]))
        if distance[i, j] <= max_dist_px:
            flags[i] = True
            distance[:, j] = np.inf
    return flags


def choose_threshold(
    pack: PackedSplit, detections: Sequence[Sequence[Detection]], protocol: Protocol
) -> float:
    """Confidence threshold with the best F1. Call it on the validation split only.

    A model without a single detection gets ``MIN_SCORE``: its results then show a recall of
    zero instead of stopping the evaluation of the other models.
    """
    if "test" in pack.name:
        raise ValueError("the threshold must not be chosen on a test split")
    scores: list[float] = []
    flags: list[bool] = []
    n_drones = 0
    for i, found in enumerate(detections):
        frame = pack.frame(i).annotation
        n_drones += len(frame.drones)
        scores += [d.score for d in found]
        flags += true_positive_flags(found, frame, protocol.matching.q1_center_px).tolist()
    threshold = best_f1_threshold(scores, flags, n_drones)
    return MIN_SCORE if threshold is None else threshold


def evaluate_split(
    pack: PackedSplit,
    detections: Sequence[Sequence[Detection]],
    threshold: float,
    protocol: Protocol,
) -> dict[str, Any]:
    """Protocol metrics over the whole split and for each flight."""
    truth, predictions = [], []
    for i, found in enumerate(detections):
        frame = pack.frame(i)
        truth.append(frame.annotation)
        predictions.append(prediction_frame(frame, [d for d in found if d.score >= threshold]))
    by_sequence: dict[str, list[int]] = {}
    for i, frame in enumerate(truth):
        by_sequence.setdefault(frame.sequence_id, []).append(i)
    return {
        "frames": len(truth),
        "overall": evaluate_relative_position(truth, predictions, protocol),
        "per_sequence": {
            sequence: evaluate_relative_position(
                [truth[i] for i in rows], [predictions[i] for i in rows], protocol
            )
            for sequence, rows in sorted(by_sequence.items())
        },
    }


def write_predictions(
    path: Path, pack: PackedSplit, detections: Sequence[Sequence[Detection]]
) -> None:
    """Every detection as one CSV row, so metrics can be recomputed without the images."""
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["frame_id", "u_px", "v_px", "distance_m", "score"])
        for i, found in enumerate(detections):
            frame_id = pack.frame(i).annotation.frame_id
            for d in found:
                u, v = d.center_uv
                writer.writerow(
                    [frame_id, f"{u:.2f}", f"{v:.2f}", f"{d.distance_m:.4f}", f"{d.score:.4f}"]
                )
