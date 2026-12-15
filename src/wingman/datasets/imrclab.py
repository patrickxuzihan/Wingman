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

Checked on real files by the phase 0b probe (results/20261209_imrc_probe): ``pos`` is
the neighbour's position in the OpenCV camera frame, in metres, and ``pix`` is its
projection with the OpenCV five-coefficient distortion model. Per-flight label files
are ``dataset_all.yaml``; the synthetic sets use ``dataset.yaml``.

The share holds four zip archives: ``physical_all.zip`` (real flights),
``blender_train50k.zip`` and ``blender_test500.zip`` (synthetic) and ``models.zip``
(the authors' trained baselines).

Ground-truth positions in the level frame O come from world positions:
``p_O = Rz(yaw)^T (pos_world_neighbour - pos_observer)``, with the observer's yaw taken
from its pose quaternion. :func:`frame_hypotheses` checks which quaternion order and
extrinsics convention reproduce ``pos`` before that is relied on.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from wingman.annotations import DroneAnnotation, FrameAnnotation
from wingman.opencv_camera import project_opencv
from wingman.probe import bin_counts, numeric_summary, top_counts

SHARE_HOST = "tubcloud.tu-berlin.de"
SHARE_TOKEN = "Sa5rN5JK7poGawr"
SHARE_URL = f"https://{SHARE_HOST}/s/{SHARE_TOKEN}"
LABEL_FILE_NAME = "dataset_all.yaml"
IMAGE_SIZE_WH = (320, 320)


SYNTHETIC_LABEL_FILE_NAME = "dataset.yaml"
EXCLUSION_FILE_NAME = "filter.yaml"


def choose_label_files(yaml_paths: Sequence[str]) -> list[str]:
    """Label files to analyse without double counting: every per-flight
    ``Synchronized-Dataset/dataset_all.yaml`` and every synthetic ``dataset.yaml``.
    Group-level merges such as ``downwash_all.yaml`` repeat the same frames and are skipped.
    """
    chosen = []
    for path in yaml_paths:
        parts = path.split("/")
        per_flight = (
            parts[-1] == LABEL_FILE_NAME
            and len(parts) >= 2
            and parts[-2] == ("Synchronized-Dataset")
        )
        if per_flight or parts[-1] == SYNTHETIC_LABEL_FILE_NAME:
            chosen.append(path)
    return sorted(chosen)


def flight_id(label_path: str) -> str:
    """``physical_all/downwash/16/Synchronized-Dataset/dataset_all.yaml`` -> ``downwash/16``."""
    parts = label_path.split("/")
    if "Synchronized-Dataset" in parts:
        i = parts.index("Synchronized-Dataset")
        return "/".join(parts[max(1, i - 2) : i])
    return "/".join(parts[:-1])


def flight_label_files(yaml_paths: Sequence[str]) -> dict[str, str]:
    """Flight (or synthetic set) -> its full label file.

    Most flights use ``dataset_all.yaml``. Downwash flights 12-23 use ``downwash<NN>.yaml``
    instead, so any other label file next to the images is accepted when it is the only one.
    """
    by_flight: dict[str, list[str]] = {}
    for path in yaml_paths:
        parts = path.split("/")
        in_flight = len(parts) >= 2 and parts[-2] == "Synchronized-Dataset"
        if (in_flight and parts[-1] != EXCLUSION_FILE_NAME) or parts[
            -1
        ] == SYNTHETIC_LABEL_FILE_NAME:
            by_flight.setdefault(flight_id(path), []).append(path)
    chosen = {}
    for flight, paths in sorted(by_flight.items()):
        standard = [p for p in paths if p.endswith("/" + LABEL_FILE_NAME)]
        candidates = standard or paths
        if len(candidates) != 1:
            raise ValueError(f"{flight}: expected one label file, found {sorted(paths)}")
        chosen[flight] = candidates[0]
    return chosen


def exclusion_file(label_path: str) -> str:
    """Where the authors list the outlier images of a flight; some flights have no list."""
    return label_path.rsplit("/", 1)[0] + "/" + EXCLUSION_FILE_NAME


def excluded_images(data: Any) -> set[str]:
    """Image keys in a flight's ``filter.yaml``, which lists the images to leave out.

    The group-level ``*_filter.yaml`` and ``teleop1000.yaml`` are something else: random
    subsets balanced by the number of visible neighbours. They are not used here.
    """
    if not isinstance(data, Mapping) or not isinstance(data.get("exclude"), list):
        raise ValueError("expected an 'exclude' list")
    return {str(name) for name in data["exclude"]}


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
    key_dirs = Counter(k.rsplit("/", 1)[0] if "/" in k else "(none)" for k in map(str, images))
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
        "image_key_dirs": top_counts(key_dirs.elements(), n=60),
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


# ---------------------------------------------------------------------------
# Frames: quaternion order, extrinsics, level frame
# ---------------------------------------------------------------------------

QUATERNION_ORDERS = ("wxyz", "xyzw")


def rodrigues(rvec: Any) -> np.ndarray:
    """Rotation matrix of a rotation vector (axis * angle in radians), as cv2.Rodrigues."""
    r = np.asarray(rvec, dtype=float).ravel()
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        return np.eye(3)
    k = r / theta
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(theta) * kx + (1.0 - np.cos(theta)) * kx @ kx


def quaternion_to_matrix(q: Any, order: str = "wxyz") -> np.ndarray:
    """Rotation matrices (N, 3, 3) of quaternions (N, 4) given in ``order``."""
    if order not in QUATERNION_ORDERS:
        raise ValueError(f"order must be one of {QUATERNION_ORDERS}")
    q = np.asarray(q, dtype=float).reshape(-1, 4)
    if order == "xyzw":
        q = q[:, [3, 0, 1, 2]]
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=1,
    )


def euler_zyx_deg(rotations: Any) -> dict[str, np.ndarray]:
    """Roll, pitch, yaw (degrees) of R_WB = Rz(yaw) Ry(pitch) Rx(roll)."""
    r = np.asarray(rotations, dtype=float).reshape(-1, 3, 3)
    return {
        "roll": np.degrees(np.arctan2(r[:, 2, 1], r[:, 2, 2])),
        "pitch": np.degrees(np.arcsin(np.clip(-r[:, 2, 0], -1.0, 1.0))),
        "yaw": np.degrees(np.arctan2(r[:, 1, 0], r[:, 0, 0])),
    }


def level_positions(
    neighbour_world: Any, observer_world: Any, quaternions: Any, order: str
) -> np.ndarray:
    """Neighbour positions in the observer's level frame O, from world positions."""
    d = np.asarray(neighbour_world, dtype=float).reshape(-1, 3) - np.asarray(
        observer_world, dtype=float
    ).reshape(-1, 3)
    yaw = np.radians(euler_zyx_deg(quaternion_to_matrix(quaternions, order))["yaw"])
    c, s = np.cos(yaw), np.sin(yaw)
    # Rz(yaw)^T @ d
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], axis=-1)


# Confirmed on every real and synthetic label file (results/20261209_imrc_labels): the
# pose quaternion is (w, x, y, z), and rvec (radians) / tvec map body coordinates into
# the camera frame: p_c = R(rvec) @ p_b + tvec. Residuals were zero.
CONVENTION = "wxyz/rad/body_to_camera"


def camera_to_level(
    p_camera: Any, rvec: Any, tvec: Any, quaternion: Any, order: str = "wxyz"
) -> np.ndarray:
    """Camera-frame positions (N, 3) seen by one observer -> its level frame O.

    Uses the observer's camera extrinsics and pose quaternion; this is how a model's
    camera-frame predictions are compared with level-frame ground truth.
    """
    p_c = np.asarray(p_camera, dtype=float).reshape(-1, 3)
    p_b = (p_c - np.asarray(tvec, dtype=float)) @ rodrigues(rvec)  # R^T (p_c - t)
    r_wb = quaternion_to_matrix(quaternion, order)[0]
    yaw = np.radians(euler_zyx_deg(r_wb[None])["yaw"][0])
    c, s = np.cos(yaw), np.sin(yaw)
    r_ow = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])  # Rz(yaw)^T
    return p_b @ (r_ow @ r_wb).T


def _pose_samples(data: Any) -> dict[str, dict[str, np.ndarray]]:
    """Per robot: camera-frame pos, neighbour and observer world positions, quaternions."""
    images = _images(data) or {}
    out: dict[str, dict[str, list]] = {}
    for entry in images.values():
        if not isinstance(entry, Mapping):
            continue
        pose = _vector(entry.get("pose"), 7)
        if pose is None or np.linalg.norm(pose[3:]) < 0.5:
            continue
        robot = str(entry.get("calibration"))
        for neighbour in entry.get("visible_neighbors") or []:
            if not isinstance(neighbour, Mapping):
                continue
            pos = _vector(neighbour.get("pos"), 3)
            world = _vector(neighbour.get("pos_world"), 3)
            if pos is None or world is None:
                continue
            slot = out.setdefault(robot, {"pos": [], "world": [], "observer": [], "quat": []})
            slot["pos"].append(pos)
            slot["world"].append(world)
            slot["observer"].append(pose[:3])
            slot["quat"].append(pose[3:])
    return {r: {k: np.asarray(v, dtype=float) for k, v in d.items()} for r, d in out.items()}


def frame_hypotheses(data: Any) -> dict[str, Any]:
    """Which conventions turn world positions back into the labelled camera-frame ``pos``.

    Tries both quaternion orders, ``rvec`` in radians or degrees, and ``rvec``/``tvec`` as
    the body-to-camera or the camera-to-body transform. Reports the residual |p_c - pos|
    in metres for each, and the best one.
    """
    calibration = data.get("calibration") if isinstance(data, Mapping) else None
    calibration = calibration if isinstance(calibration, Mapping) else {}
    residuals: dict[str, list[float]] = {}
    skipped: Counter[str] = Counter()
    attitude: dict[str, dict[str, list[float]]] = {}
    for robot, sample in _pose_samples(data).items():
        calib = calibration.get(robot)
        rvec = _vector(calib.get("rvec"), 3) if isinstance(calib, Mapping) else None
        tvec = _vector(calib.get("tvec"), 3) if isinstance(calib, Mapping) else None
        if rvec is None or tvec is None:
            skipped[robot] += len(sample["pos"])
            continue
        d = sample["world"] - sample["observer"]
        for order in QUATERNION_ORDERS:
            r_wb = quaternion_to_matrix(sample["quat"], order)
            p_b = np.einsum("nji,nj->ni", r_wb, d)  # R_WB^T d
            angles = euler_zyx_deg(r_wb)
            slot = attitude.setdefault(order, {"roll": [], "pitch": []})
            slot["roll"] += angles["roll"].tolist()
            slot["pitch"] += angles["pitch"].tolist()
            for unit, scale in (("rad", 1.0), ("deg", np.pi / 180.0)):
                rot = rodrigues(rvec * scale)
                candidates = {
                    "body_to_camera": p_b @ rot.T + tvec,
                    "camera_to_body": (p_b - tvec) @ rot,
                }
                for direction, p_c in candidates.items():
                    key = f"{order}/{unit}/{direction}"
                    error = np.linalg.norm(p_c - sample["pos"], axis=1)
                    residuals.setdefault(key, []).extend(error.tolist())
    summaries = {k: numeric_summary(v) for k, v in residuals.items()}
    best = min(summaries, key=lambda k: summaries[k].get("median", np.inf), default=None)
    best_order = best.split("/")[0] if best else None
    return {
        "residual_m": summaries,
        "best": best,
        "observer_attitude_deg": {
            k: numeric_summary(v) for k, v in attitude.get(best_order, {}).items()
        },
        "robots_without_extrinsics": dict(skipped),
    }


def to_frame_annotations(
    data: Any,
    *,
    quaternion_order: str | None = None,
    width: int = IMAGE_SIZE_WH[0],
    height: int = IMAGE_SIZE_WH[1],
) -> tuple[list[FrameAnnotation], dict[str, int]]:
    """Frames with camera-frame positions, and level-frame positions when
    ``quaternion_order`` is given. Returns the frames and skipped-neighbour counts."""
    frames: list[FrameAnnotation] = []
    skipped: Counter[str] = Counter()
    for key, entry in (_images(data) or {}).items():
        if not isinstance(entry, Mapping):
            skipped["entry"] += 1
            continue
        pose = _vector(entry.get("pose"), 7)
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
            p_level = None
            if quaternion_order is not None:
                world = _vector(neighbour.get("pos_world"), 3)
                if pose is None or world is None or np.linalg.norm(pose[3:]) < 0.5:
                    skipped["no_level_position"] += 1
                else:
                    p_o = level_positions(world, pose[:3], pose[3:], quaternion_order)[0]
                    p_level = (p_o[0], p_o[1], p_o[2])
            drones.append(
                DroneAnnotation(
                    center_uv=(pix[0], pix[1]),
                    bbox_xyxy=(box[0], box[1], box[2], box[3]),
                    p_camera=(pos[0], pos[1], pos[2]),
                    p_level=p_level,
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


# ---------------------------------------------------------------------------
# Labelled frames for training and evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class LabelledFrame:
    """One image with its annotation and everything needed to interpret predictions."""

    annotation: FrameAnnotation
    image_path: str
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    quaternion: np.ndarray  # observer attitude, (w, x, y, z)


def labelled_frames(
    data: Any,
    *,
    sequence_id: str,
    image_root: str,
    exclude: Collection[str] = (),
) -> tuple[list[LabelledFrame], dict[str, int]]:
    """Usable frames of one label file, and how many were dropped for which reason.

    ``exclude`` holds image keys the authors marked as outliers. Frames without a
    calibration or pose are dropped, and so are frames where a neighbour lost its label,
    because an unlabelled drone in the picture would count as a false detection.
    """
    images = {k: e for k, e in (_images(data) or {}).items() if isinstance(e, Mapping)}
    calibration = data.get("calibration") if isinstance(data, Mapping) else None
    calibration = calibration if isinstance(calibration, Mapping) else {}
    annotations, _ = to_frame_annotations({**data, "images": images}, quaternion_order="wxyz")
    frames: list[LabelledFrame] = []
    dropped: Counter[str] = Counter()
    for (key, entry), annotation in zip(images.items(), annotations, strict=True):
        if key in exclude:
            dropped["excluded_by_authors"] += 1
            continue
        calib = calibration.get(entry.get("calibration"))
        calib = calib if isinstance(calib, Mapping) else {}
        k = _vector(calib.get("camera_matrix"), 9)
        dist = _vector(calib.get("dist_coeff"), 5)
        rvec, tvec = _vector(calib.get("rvec"), 3), _vector(calib.get("tvec"), 3)
        pose = _vector(entry.get("pose"), 7)
        if any(v is None for v in (k, dist, rvec, tvec)):
            dropped["no_calibration"] += 1
            continue
        if pose is None or np.linalg.norm(pose[3:]) < 0.5:
            dropped["no_pose"] += 1
            continue
        if len(annotation.drones) != len(entry.get("visible_neighbors") or []) or any(
            d.p_level is None for d in annotation.drones
        ):
            dropped["incomplete_neighbour"] += 1
            continue
        frames.append(
            LabelledFrame(
                annotation=replace(
                    annotation, frame_id=f"{sequence_id}/{key}", sequence_id=sequence_id
                ),
                image_path=f"{image_root}/{key}",
                camera_matrix=k.reshape(3, 3),
                dist_coeffs=dist,
                rvec=rvec,
                tvec=tvec,
                quaternion=pose[3:],
            )
        )
    return frames, dict(dropped)
