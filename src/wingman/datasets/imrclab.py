"""IMRCLab dataset-cv-rel-pos (Q1).

Label format, as written by the authors' ``raw2sync_dataset.py`` (not yet checked on
the real files; the phase 0b probe does that):

``dataset_all.yaml``::

    calibration: {<robot>: {camera_matrix, dist_coeff, rvec, tvec, ...}}
    images:
      "<number of visible neighbours>/<image name>":
        calibration: <robot>
        pose: [x, y, z, 4 quaternion components]   # observer, world frame
        t: <timestamp>
        neighbors: [{name, pos_world}, ...]
        visible_neighbors:
          - {name, pix: [u, v], corners, pos: [x, y, z], pos_world, bb: [xmin, ymin, xmax, ymax]}

``pos`` is the neighbour's position in the camera frame. The adapter keeps it as
``p_camera``; converting to the level frame O needs the camera extrinsics and the
quaternion convention, which are confirmed on real data first.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np

from wingman.annotations import DroneAnnotation, FrameAnnotation
from wingman.probe import bin_counts, numeric_summary, project_opencv, top_counts

SHARE_HOST = "tubcloud.tu-berlin.de"
SHARE_TOKEN = "Sa5rN5JK7poGawr"
SHARE_URL = f"https://{SHARE_HOST}/s/{SHARE_TOKEN}"
LABEL_FILE_NAME = "dataset_all.yaml"
IMAGE_SIZE_WH = (320, 320)


def _vector(value: Any, n: int) -> np.ndarray | None:
    try:
        arr = np.asarray(value, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    return arr if arr.size == n and np.all(np.isfinite(arr)) else None


def _images(data: Any) -> Mapping[str, Any] | None:
    if isinstance(data, Mapping) and isinstance(data.get("images"), Mapping):
        return data["images"]
    return None


def iter_visible_neighbours(data: Any) -> Iterator[tuple[str, Mapping, Mapping]]:
    images = _images(data) or {}
    for key, entry in images.items():
        if not isinstance(entry, Mapping):
            continue
        for neighbour in entry.get("visible_neighbors") or []:
            if isinstance(neighbour, Mapping):
                yield str(key), entry, neighbour


def analyze_labels(
    data: Any,
    *,
    distance_edges: Sequence[float],
    size_edges: Sequence[float],
    width: int = IMAGE_SIZE_WH[0],
    height: int = IMAGE_SIZE_WH[1],
) -> dict[str, Any]:
    """Counts, distance and size distributions, and a projection consistency check."""
    images = _images(data)
    if images is None:
        keys = list(data)[:20] if isinstance(data, Mapping) else []
        return {"error": "no 'images' mapping in the label file", "top_level_keys": keys}
    calibration = data.get("calibration") if isinstance(data.get("calibration"), Mapping) else {}

    folders = Counter(k.split("/")[0] if "/" in k else "(none)" for k in map(str, images))
    per_image = Counter()
    robots = Counter()
    times = []
    quat_norms, quat_abs = [], []
    for entry in images.values():
        if not isinstance(entry, Mapping):
            continue
        per_image[len(entry.get("visible_neighbors") or [])] += 1
        robots[str(entry.get("calibration"))] += 1
        if isinstance(entry.get("t"), int | float):
            times.append(float(entry["t"]))
        pose = _vector(entry.get("pose"), 7)
        if pose is not None:
            quat_norms.append(float(np.linalg.norm(pose[3:])))
            quat_abs.append(np.abs(pose[3:]))

    positions, sizes, bad = [], [], Counter()
    by_robot: dict[str, tuple[list, list]] = {}
    for _, entry, neighbour in iter_visible_neighbours(data):
        pos = _vector(neighbour.get("pos"), 3)
        pix = _vector(neighbour.get("pix"), 2)
        box = _vector(neighbour.get("bb"), 4)
        if pos is None:
            bad["pos"] += 1
            continue
        positions.append(pos)
        if box is not None and box[2] > box[0] and box[3] > box[1]:
            sizes.append(float(np.sqrt((box[2] - box[0]) * (box[3] - box[1]))))
        else:
            bad["bb"] += 1
        on_border = pix is not None and (
            pix[0] <= 0 or pix[1] <= 0 or pix[0] >= width or pix[1] >= height
        )
        if pix is None:
            bad["pix"] += 1
        elif pos[2] > 0 and not on_border:
            robot = str(entry.get("calibration"))
            by_robot.setdefault(robot, ([], []))
            by_robot[robot][0].append(pos)
            by_robot[robot][1].append(pix)

    p = np.asarray(positions, dtype=float).reshape(-1, 3)
    distances = np.linalg.norm(p, axis=1)
    residual, residual_no_dist, missing_calibration = [], [], Counter()
    for robot, (pos_list, pix_list) in by_robot.items():
        calib = calibration.get(robot) if isinstance(calibration, Mapping) else None
        k = _vector(calib.get("camera_matrix"), 9) if isinstance(calib, Mapping) else None
        if k is None:
            missing_calibration[robot] += len(pos_list)
            continue
        dist = calib.get("dist_coeff")
        dist_vec = None
        if dist is not None:
            flat = np.asarray(dist, dtype=float).ravel()
            dist_vec = flat if flat.size in (4, 5, 8) else None
        pts, pix = np.asarray(pos_list), np.asarray(pix_list)
        residual += np.linalg.norm(project_opencv(pts, k, dist_vec) - pix, axis=1).tolist()
        residual_no_dist += np.linalg.norm(project_opencv(pts, k) - pix, axis=1).tolist()

    return {
        "n_images": len(images),
        "images_by_folder": dict(sorted(folders.items())),
        "visible_neighbours_per_image": {str(k): v for k, v in sorted(per_image.items())},
        "images_by_robot": top_counts(robots.elements(), n=20),
        "n_visible_neighbours": len(positions),
        "invalid_fields": dict(bad),
        "distance_m": numeric_summary(distances),
        "distance_bins_q1": bin_counts(distances, distance_edges),
        "pos_components": {
            axis: numeric_summary(p[:, i]) for i, axis in enumerate(("x", "y", "z"))
        },
        "bbox_size_px": numeric_summary(sizes),
        "bbox_size_bins_q2": bin_counts(sizes, size_edges),
        "pix_vs_projection_px": {
            "with_distortion": numeric_summary(residual),
            "without_distortion": numeric_summary(residual_no_dist),
            "neighbours_without_calibration": dict(missing_calibration),
        },
        "pose_quaternion": {
            "norm": numeric_summary(quat_norms),
            "mean_abs_by_component": (
                np.mean(quat_abs, axis=0).round(4).tolist() if quat_abs else None
            ),
        },
        "t": numeric_summary(times),
        "calibration": {
            str(robot): {
                key: (val if not isinstance(val, Mapping | list) or len(val) <= 12 else "...")
                for key, val in (calib.items() if isinstance(calib, Mapping) else [])
            }
            for robot, calib in list(calibration.items())[:10]
        },
    }


def to_frame_annotations(
    data: Any, *, width: int = IMAGE_SIZE_WH[0], height: int = IMAGE_SIZE_WH[1]
) -> tuple[list[FrameAnnotation], dict[str, int]]:
    """Frames with camera-frame positions. Returns the frames and skipped-neighbour counts."""
    frames: list[FrameAnnotation] = []
    skipped: Counter[str] = Counter()
    for key, entry in (_images(data) or {}).items():
        if not isinstance(entry, Mapping):
            skipped["entry"] += 1
            continue
        drones = []
        for neighbour in entry.get("visible_neighbors") or []:
            pos = _vector(neighbour.get("pos"), 3) if isinstance(neighbour, Mapping) else None
            pix = _vector(neighbour.get("pix"), 2) if isinstance(neighbour, Mapping) else None
            box = _vector(neighbour.get("bb"), 4) if isinstance(neighbour, Mapping) else None
            if pos is None or pix is None or box is None:
                skipped["missing_field"] += 1
                continue
            if box[2] <= box[0] or box[3] <= box[1]:
                skipped["empty_box"] += 1
                continue
            drones.append(
                DroneAnnotation(
                    center_uv=(pix[0], pix[1]),
                    bbox_xyxy=(box[0], box[1], box[2], box[3]),
                    p_camera=(pos[0], pos[1], pos[2]),
                )
            )
        frames.append(
            FrameAnnotation(
                frame_id=str(key),
                sequence_id=str(entry.get("calibration", "unknown")),
                width=width,
                height=height,
                drones=tuple(drones),
            )
        )
    return frames, dict(skipped)
