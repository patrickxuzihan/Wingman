"""NPS-Drones and FL-Drones annotations from github.com/mwaseema/Drone-Detection (Q2c).

One text file per video. Each line: ``frame, n_boxes, x1, y1, x2, y2[, x1, y1, x2, y2 ...]``
with frame numbers starting at 0. Coordinates may be negative (boxes past the edge).
The repository holds annotations only; the videos come from elsewhere.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from wingman.probe import bin_counts, numeric_summary

REPO_URL = "https://github.com/mwaseema/Drone-Detection.git"

# NPS-Drones: released with Li et al., IROS 2016; the Purdue page now redirects here.
NPS_PAGE = "https://charlesbouman.org/UAV_Dataset/"
NPS_VIDEOS_ZIP = "https://www.datadepot.rcac.purdue.edu/bouman/data/uav/Videos.zip"
NPS_ANNOTATIONS_ZIPS = {
    "v1": "https://charlesbouman.org/UAV_Dataset/Video_Annotation-v1.zip",
    "v2": "https://charlesbouman.org/UAV_Dataset/Video_Annotation-v2.zip",
}
NPS_LICENSE = "https://charlesbouman.org/UAV_Dataset/pubs/LICENSE.txt"

# FL-Drones: Rozantsev et al., CVPR 2015. The project page gives no download link.
FL_PAGE = "https://www.epfl.ch/labs/cvlab/research/uav/research-unmanned-detection"
ANNOTATION_DIRS = {
    "nps": "annotations/NPS-Drones-Dataset",
    "fl": "annotations/FL-Drones-Dataset",
}

Box = tuple[float, float, float, float]


def parse_annotation(text: str) -> tuple[list[tuple[int, list[Box]]], int]:
    """Frames with their boxes, and the number of malformed lines."""
    frames: list[tuple[int, list[Box]]] = []
    bad = 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        try:
            frame, n = int(parts[0]), int(parts[1])
            coords = [float(p) for p in parts[2:]]
        except (ValueError, IndexError):
            bad += 1
            continue
        if n < 0 or len(coords) != 4 * n:
            bad += 1
            continue
        boxes = [tuple(coords[4 * i : 4 * i + 4]) for i in range(n)]
        frames.append((frame, boxes))  # type: ignore[arg-type]
    return frames, bad


def analyze_annotations(files: Mapping[str, str], *, size_edges: Sequence[float]) -> dict[str, Any]:
    """Summary over the annotation files of one dataset."""
    per_file = {}
    sizes: list[float] = []
    boxes_per_frame: Counter[int] = Counter()
    negative = 0
    bad_lines = 0
    for name, text in sorted(files.items()):
        frames, bad = parse_annotation(text)
        bad_lines += bad
        indices = [f for f, _ in frames]
        for _, boxes in frames:
            boxes_per_frame[len(boxes)] += 1
            for x1, y1, x2, y2 in boxes:
                if min(x1, y1, x2, y2) < 0:
                    negative += 1
                if x2 > x1 and y2 > y1:
                    sizes.append(math.sqrt((x2 - x1) * (y2 - y1)))
        per_file[name] = {
            "annotated_frames": len(frames),
            "first_frame": min(indices) if indices else None,
            "last_frame": max(indices) if indices else None,
            "boxes": sum(len(b) for _, b in frames),
        }
    return {
        "n_files": len(files),
        "annotated_frames": sum(f["annotated_frames"] for f in per_file.values()),
        "boxes": sum(f["boxes"] for f in per_file.values()),
        "boxes_per_frame": {str(k): v for k, v in sorted(boxes_per_frame.items())},
        "boxes_with_negative_coordinates": negative,
        "malformed_lines": bad_lines,
        "box_size_px": numeric_summary(sizes),
        "box_size_bins_q2": bin_counts(sizes, size_edges),
        "per_file": per_file,
    }
