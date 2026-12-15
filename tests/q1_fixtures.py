"""Synthetic stand-ins for IMRCLab flights, shared by the Q1 tests."""

import numpy as np

from wingman.datasets.imrclab import labelled_frames, rodrigues
from wingman.geometry import body_to_world_rotation
from wingman.opencv_camera import project_opencv
from wingman.pack import PackedSplit, write_pack

K = [[176.0, 0.0, 158.0], [0.0, 176.3, 161.0], [0.0, 0.0, 1.0]]
DIST = [-0.081, 0.0, -0.001, -0.0017, 0.0]
RVEC = [1.2, -1.25, 1.1]
TVEC = [0.0, 0.0, -0.025]


def quaternion_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


def flight_labels(n: int, seed: int, robot: str = "cf1", max_neighbours: int = 2) -> dict:
    """Labels of one flight in the dataset's own format, exact by construction."""
    rng = np.random.default_rng(seed)
    r_cb = rodrigues(RVEC)
    images = {}
    for i in range(n):
        roll, pitch, yaw = rng.normal(0, 0.05), rng.normal(0, 0.05), rng.uniform(-np.pi, np.pi)
        observer = rng.uniform(-1, 1, 3) + [0, 0, 1]
        r_wb = body_to_world_rotation(roll, pitch, yaw)
        neighbours = []
        for _ in range(i % (max_neighbours + 1)):
            p_b = np.array([rng.uniform(0.4, 1.2), rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)])
            pos = r_cb @ p_b + TVEC
            u, v = project_opencv([pos], K, DIST)[0]
            half = 0.5 * K[0][0] * 0.1 / np.linalg.norm(pos)
            neighbours.append(
                {
                    "name": "cf9",
                    "pix": [float(u), float(v)],
                    "pos": pos.tolist(),
                    "pos_world": (observer + r_wb @ p_b).tolist(),
                    "bb": [float(x) for x in (u - half, v - half, u + half, v + half)],
                }
            )
        images[f"{len(neighbours)}/{robot}_{i:05d}.jpg"] = {
            "calibration": robot,
            "pose": [*observer.tolist(), *quaternion_wxyz(roll, pitch, yaw).tolist()],
            "t": 1.0 + 0.17 * i + 100.0 * seed,
            "visible_neighbors": neighbours,
        }
    calibration = {robot: {"camera_matrix": K, "dist_coeff": DIST, "rvec": RVEC, "tvec": TVEC}}
    return {"calibration": calibration, "images": images}


def draw(frame) -> np.ndarray:
    """A dark image with a bright square where each neighbour is."""
    image = np.full((320, 320), 40, np.uint8)
    for d in frame.annotation.drones:
        x0, y0, x1, y1 = (int(np.clip(round(x), 0, 320)) for x in d.bbox_xyxy)
        image[y0:y1, x0:x1] = 220
    return image


def make_pack(directory, name: str, flights: dict[str, int], frames: int = 9) -> PackedSplit:
    """A packed split with the given flights (name -> seed)."""
    labelled = []
    for flight, seed in flights.items():
        labels = flight_labels(frames, seed)
        labelled += labelled_frames(labels, sequence_id=flight, image_root=flight)[0]
    write_pack(directory, name, labelled, draw)
    return PackedSplit(directory, name)
