"""Turn the raw outputs of the two published IMRCLab baselines into Q1 detections.

The baselines come from the paper of the dataset (arXiv 2303.03898). Both methods are
re-implemented here from the paper and the published network layouts:

- YOLO predicts a box. The neighbour is treated as a sphere of known radius r, so its
  distance is r / sin(alpha / 2), with alpha the angle between the box's left and right edge.
- LocaNet predicts, for each 8x8 pixel cell, a confidence and the log depth along the
  optical axis. The position comes from the centre of the cell.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from wingman.datasets.imrclab import LabelledFrame
from wingman.inference import sigmoid
from wingman.opencv_camera import unproject_opencv
from wingman.q1 import STRIDE, Detection

FloatArray = NDArray[np.float64]

YOLO_RADIUS_M = 0.0467  # half the diagonal of a Crazyflie, from the authors' code
YOLO_STRIDES = (16, 32)
YOLO_NMS_IOU = 0.45
YOLO_VALUES = 6  # x, y, w, h, objectness, one class
LOCANET_MIN_CELLS = 5.0  # weaker detections within this many cells are dropped
MAX_DETECTIONS = 20  # per image; the dataset never shows more than four neighbours


def yolo_input(images: NDArray[np.uint8]) -> NDArray[np.float32]:
    """(N, 3, H, W) in [0, 1]: the gray image in all three channels."""
    return np.repeat(images[:, None].astype(np.float32) / 255.0, 3, axis=1)


def locanet_input(images: NDArray[np.uint8]) -> NDArray[np.float32]:
    """(N, 1, H, W) in [-1, 1)."""
    return images[:, None].astype(np.float32) / 128.0 - 1.0


def yolo_boxes(outputs: Sequence[ArrayLike], anchors: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Boxes (n, 4) as x0, y0, x1, y1 and their scores, from the raw maps of one image.

    ``outputs`` holds one (3 * 6, h, w) map per stride, ``anchors`` the (2, 3, 2) anchor
    sizes in units of the stride, as stored in the checkpoint.
    """
    boxes, scores = [], []
    for raw, stride, sizes in zip(
        outputs, YOLO_STRIDES, np.asarray(anchors, dtype=float), strict=True
    ):
        raw = np.asarray(raw, dtype=float)
        h, w = raw.shape[1:]
        y = sigmoid(raw.reshape(len(sizes), YOLO_VALUES, h, w))
        rows, cols = np.mgrid[0:h, 0:w]
        cx = (2 * y[:, 0] - 0.5 + cols) * stride
        cy = (2 * y[:, 1] - 0.5 + rows) * stride
        bw = (2 * y[:, 2]) ** 2 * sizes[:, 0, None, None] * stride
        bh = (2 * y[:, 3]) ** 2 * sizes[:, 1, None, None] * stride
        corners = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=-1)
        boxes.append(corners.reshape(-1, 4))
        scores.append((y[:, 4] * y[:, 5]).ravel())
    return np.concatenate(boxes), np.concatenate(scores)


def non_max_suppression(boxes: FloatArray, scores: FloatArray, max_iou: float) -> list[int]:
    """Indices of the kept boxes, strongest first."""
    area = np.prod(np.clip(boxes[:, 2:] - boxes[:, :2], 0, None), axis=1)
    order = np.argsort(-scores, kind="stable")
    kept = []
    while order.size:
        best, rest = order[0], order[1:]
        kept.append(int(best))
        low = np.maximum(boxes[best, :2], boxes[rest, :2])
        high = np.minimum(boxes[best, 2:], boxes[rest, 2:])
        overlap = np.prod(np.clip(high - low, 0, None), axis=1)
        union = area[best] + area[rest] - overlap
        order = rest[overlap <= max_iou * union]
    return kept


def sphere_distance(box: ArrayLike, frame: LabelledFrame, radius_m: float = YOLO_RADIUS_M) -> float:
    """Distance to a sphere whose left and right edges touch the sides of the box."""
    x0, y0, x1, y1 = np.asarray(box, dtype=float)
    middle = (y0 + y1) / 2
    left, right = unproject_opencv(
        [[x0, middle], [x1, middle]], frame.camera_matrix, frame.dist_coeffs
    )
    # |left - right| = 2 sin(alpha / 2) for unit vectors.
    return float(2 * radius_m / max(np.linalg.norm(left - right), 1e-6))


def yolo_detections(
    outputs: Sequence[ArrayLike], anchors: ArrayLike, frame: LabelledFrame, min_score: float
) -> list[Detection]:
    boxes, scores = yolo_boxes(outputs, anchors)
    strong = scores >= min_score
    boxes, scores = boxes[strong], scores[strong]
    return [
        Detection(
            center_uv=(
                float((boxes[i, 0] + boxes[i, 2]) / 2),
                float((boxes[i, 1] + boxes[i, 3]) / 2),
            ),
            distance_m=sphere_distance(boxes[i], frame),
            score=float(scores[i]),
        )
        for i in non_max_suppression(boxes, scores, YOLO_NMS_IOU)[:MAX_DETECTIONS]
    ]


def locanet_detections(
    output: ArrayLike, frame: LabelledFrame, min_score: float
) -> list[Detection]:
    """Detections from one (2, h, w) output: log depth and confidence logit per cell."""
    raw = np.asarray(output, dtype=float)
    depth, score = np.exp(raw[0]), sigmoid(raw[1])
    rows, cols = np.nonzero(score >= min_score)
    order = np.argsort(-score[rows, cols], kind="stable")
    kept: list[tuple[int, int]] = []
    for r, c in zip(rows[order], cols[order], strict=True):
        if all(np.hypot(r - a, c - b) >= LOCANET_MIN_CELLS for a, b in kept):
            kept.append((int(r), int(c)))
    detections = []
    for r, c in kept[:MAX_DETECTIONS]:
        # Training labels put pixels 8k+1 to 8k+8 into cell k, so its centre is 8k + 4.5.
        uv = ((c + 0.5) * STRIDE + 0.5, (r + 0.5) * STRIDE + 0.5)
        ray = unproject_opencv([uv], frame.camera_matrix, frame.dist_coeffs)[0]
        detections.append(Detection(uv, float(depth[r, c] / ray[2]), float(score[r, c])))
    return detections
