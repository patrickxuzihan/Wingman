"""Airborne Object Tracking (AOT), Amazon Prime Air, AWS Open Data (Q2a).

Public S3 bucket, anonymous access. Each top-level folder of the training bucket holds
``ImageSets/`` (ground truth as ``groundtruth.json`` and ``groundtruth.csv``) and
``Images/<flight id>/<timestamp><flight id>.png`` (2448x2048, 8-bit grayscale).

The published docs disagree on the box order ("[top, left, width, height]" in one
place, "x, y = top-left" in another), so the probe tests both orders on real frames.
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from wingman.probe import bin_counts, numeric_summary, top_counts

BUCKET = "airborne-obj-detection-challenge-training"
GROUNDTRUTH_CSV = "ImageSets/groundtruth.csv"
RANGE_COLUMN = "range_distance_m"

# Column names that may hold a box, in the order (first, second, width, height) where
# "first, second" are the documented top-left coordinates in an unknown order.
_LTRB = ("gt_left", "gt_top", "gt_right", "gt_bottom")
_XYWH = (("x", "y", "w", "h"), ("bb_x", "bb_y", "bb_w", "bb_h"), ("left", "top", "width", "height"))
_LIST_COLUMNS = ("bb", "bbox")


def complete_lines(text: str) -> str:
    """Drop a trailing partial line (the text is a byte-range prefix of a file)."""
    if not text or text.endswith("\n"):
        return text
    cut = text.rfind("\n")
    return text[: cut + 1] if cut >= 0 else ""


def _float(value: Any) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def box_from_row(row: dict[str, Any]) -> tuple[float, float, float, float] | None:
    """(first, second, width, height) from whichever box columns the CSV has."""
    if all(c in row for c in _LTRB):
        left, top, right, bottom = (_float(row[c]) for c in _LTRB)
        if None in (left, top, right, bottom):
            return None
        return left, top, right - left, bottom - top  # type: ignore[operator]
    for cols in _XYWH:
        if all(c in row for c in cols):
            values = [_float(row[c]) for c in cols]
            return None if None in values else tuple(values)  # type: ignore[return-value]
    for col in _LIST_COLUMNS:
        if col in row and row[col]:
            try:
                values = json.loads(str(row[col]))
            except json.JSONDecodeError:
                return None
            if isinstance(values, list) and len(values) == 4:
                floats = [_float(v) for v in values]
                return None if None in floats else tuple(floats)  # type: ignore[return-value]
    return None


def read_rows(text: str) -> tuple[list[str], list[dict[str, Any]]]:
    reader = csv.DictReader(io.StringIO(complete_lines(text)))
    rows = list(reader)
    return list(reader.fieldnames or []), rows


def analyze_groundtruth_csv(
    text: str, *, distance_edges: Sequence[float], size_edges: Sequence[float]
) -> dict[str, Any]:
    """Columns, numeric summaries, range and box-size distributions of a CSV sample."""
    columns, rows = read_rows(text)
    numeric = {}
    for col in columns[:40]:
        values = [_float(r.get(col)) for r in rows]
        present = [v for v in values if v is not None]
        if present and len(present) >= 0.5 * sum(r.get(col) not in (None, "") for r in rows):
            numeric[col] = numeric_summary(present)
    ranges = [v for v in (_float(r.get(RANGE_COLUMN)) for r in rows) if v is not None]
    boxes = [b for b in (box_from_row(r) for r in rows) if b is not None]
    sizes = [math.sqrt(w * h) for _, _, w, h in boxes if w > 0 and h > 0]
    flights = Counter(r.get("flight_id") for r in rows if r.get("flight_id"))
    return {
        "columns": columns,
        "n_rows": len(rows),
        "example_rows": rows[:3],
        "numeric_columns": numeric,
        "rows_with_range": len(ranges),
        "range_m": numeric_summary(ranges),
        "range_bins_q2": bin_counts(ranges, distance_edges),
        "rows_with_box": len(boxes),
        "box_size_px": numeric_summary(sizes),
        "box_size_bins_q2": bin_counts(sizes, size_edges),
        "n_flights_in_sample": len(flights),
        "rows_per_flight": numeric_summary(list(flights.values())),
        "object_ids": top_counts((r.get("id") for r in rows if r.get("id")), n=15),
    }


def rows_for_image_check(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Up to ``limit`` labelled rows from the first flight that has boxes, spread out."""
    usable = [
        r for r in rows if r.get("flight_id") and r.get("img_name") and box_from_row(r) is not None
    ]
    if not usable:
        return []
    flight = usable[0]["flight_id"]
    same = [r for r in usable if r["flight_id"] == flight]
    step = max(1, len(same) // limit)
    return same[::step][:limit]


def box_contrast(
    image: NDArray[Any], x: float, y: float, w: float, h: float, ring: int = 3
) -> float | None:
    """|mean inside the box - mean of a ring around it|; None if the box leaves the image."""
    img = np.asarray(image, dtype=float)
    x0, y0 = int(round(x)), int(round(y))
    x1, y1 = int(round(x + w)), int(round(y + h))
    if x1 <= x0 or y1 <= y0:
        return None
    ox0, oy0, ox1, oy1 = x0 - ring, y0 - ring, x1 + ring, y1 + ring
    if ox0 < 0 or oy0 < 0 or ox1 > img.shape[1] or oy1 > img.shape[0]:
        return None
    outer = img[oy0:oy1, ox0:ox1]
    inner = img[y0:y1, x0:x1]
    ring_sum = outer.sum() - inner.sum()
    ring_n = outer.size - inner.size
    return float(abs(inner.mean() - ring_sum / ring_n))


def compare_box_orders(image: NDArray[Any], box: tuple[float, float, float, float]) -> dict:
    """Contrast when the first two numbers are read as (x, y) versus (y, x)."""
    first, second, w, h = box
    return {
        "as_x_y": box_contrast(image, first, second, w, h),
        "as_y_x": box_contrast(image, second, first, w, h),
    }
