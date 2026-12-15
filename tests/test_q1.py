import dataclasses

import numpy as np
import pytest

from q1_fixtures import DIST, TVEC, K, flight_labels
from wingman import q1
from wingman.annotations import DroneAnnotation, FrameAnnotation
from wingman.datasets.imrclab import (
    excluded_images,
    flight_label_files,
    labelled_frames,
)
from wingman.metrics import evaluate_relative_position
from wingman.opencv_camera import project_opencv, unproject_opencv
from wingman.pack import PackedSplit, is_complete, write_pack
from wingman.protocol import load_protocol
from wingman.splits import load_splits, parse_splits


def frames(n=12, seed=0, **kwargs):
    return labelled_frames(flight_labels(n, seed), sequence_id="a/01", image_root="root", **kwargs)


def perfect_output(targets: q1.Targets) -> np.ndarray:
    return np.concatenate([targets.confidence[None], targets.regression])


# --- camera ------------------------------------------------------------------


def test_unprojection_inverts_the_lens_model() -> None:
    rng = np.random.default_rng(0)
    z = rng.uniform(0.3, 2.0, 200)
    points = np.stack([z * rng.uniform(-0.9, 0.9, 200), z * rng.uniform(-0.9, 0.9, 200), z], -1)
    rays = unproject_opencv(project_opencv(points, K, DIST), K, DIST)
    expected = points / np.linalg.norm(points, axis=1, keepdims=True)
    np.testing.assert_allclose(rays, expected, atol=1e-9)


# --- splits ------------------------------------------------------------------


def test_imrc_splits_share_no_flight() -> None:
    splits = load_splits("imrc")  # raises if any flight is listed twice
    assert {"train", "val", "test", "test_downwash", "synthetic_train"} <= set(splits)
    real = [s for name in ("train", "val", "test", "test_downwash") for s in splits[name]]
    assert len(real) == len(set(real)) == 74
    assert all(s.startswith("downwash/") for s in splits["test_downwash"] + splits["unused"])


def test_a_flight_in_two_splits_is_rejected() -> None:
    with pytest.raises(ValueError, match="both 'train' and 'test'"):
        parse_splits({"splits": {"train": ["a/1", "a/2"], "test": ["a/2"]}})


# --- labels ------------------------------------------------------------------


def test_images_excluded_by_the_authors_are_left_out() -> None:
    labels = flight_labels(6, 0)
    keys = list(labels["images"])
    exclude = excluded_images({"exclude": [keys[1], "0/already_removed.jpg"]})
    found, dropped = labelled_frames(labels, sequence_id="a/01", image_root="r", exclude=exclude)
    assert [f.image_path for f in found] == [f"r/{k}" for k in keys if k != keys[1]]
    assert dropped == {"excluded_by_authors": 1}
    assert {f.annotation.sequence_id for f in found} == {"a/01"}


def test_a_label_file_is_not_an_exclusion_list() -> None:
    with pytest.raises(ValueError, match="exclude"):
        excluded_images(flight_labels(2, 0))


def test_every_flight_gets_its_own_label_file() -> None:
    root = "physical_all/downwash"
    paths = [
        f"{root}/downwash_all.yaml",
        f"{root}/11/Synchronized-Dataset/dataset_all.yaml",
        f"{root}/11/Synchronized-Dataset/filter.yaml",
        f"{root}/12/Synchronized-Dataset/downwash12.yaml",
        f"{root}/12/Synchronized-Dataset/filter.yaml",
        "physical_all/teleop/teleop1000.yaml",
        "blender_test500/dataset.yaml",
    ]
    assert flight_label_files(paths) == {
        "blender_test500": "blender_test500/dataset.yaml",
        "downwash/11": f"{root}/11/Synchronized-Dataset/dataset_all.yaml",
        "downwash/12": f"{root}/12/Synchronized-Dataset/downwash12.yaml",
    }


def test_a_frame_with_an_unlabelled_drone_is_dropped() -> None:
    labels = flight_labels(3, 0)
    entry = next(e for e in labels["images"].values() if len(e["visible_neighbors"]) == 2)
    entry["visible_neighbors"][0]["pos"] = None
    found, dropped = labelled_frames(labels, sequence_id="a/01", image_root="r")
    assert dropped == {"incomplete_neighbour": 1}
    assert len(found) == 2


# --- targets and predictions ---------------------------------------------------


def test_perfect_output_decodes_to_zero_error() -> None:
    """Encode, decode, lift to 3D, rotate to the level frame, evaluate: nothing may be lost."""
    truth, _ = frames(n=30, seed=1)
    targets = [q1.encode(f.annotation) for f in truth]
    assert sum(t.dropped for t in targets) == 0
    predictions = [
        q1.prediction_frame(f, q1.decode(perfect_output(t), threshold=0.99))
        for f, t in zip(truth, targets, strict=True)
    ]
    result = evaluate_relative_position([f.annotation for f in truth], predictions, load_protocol())
    assert result["detection"]["precision"] == 1.0
    assert result["detection"]["recall"] == 1.0
    assert result["errors"]["position_m"]["count"] == 30
    assert result["errors"]["position_m"]["mean"] < 1e-6
    assert result["configuration"]["accuracy"] == 1.0


def _drone(u: float, v: float, distance: float) -> DroneAnnotation:
    return DroneAnnotation((u, v), (u - 9, v - 9, u + 9, v + 9), p_camera=(0.0, 0.0, distance))


def test_the_nearer_drone_keeps_a_shared_cell() -> None:
    frame = FrameAnnotation("f", "s", 320, 320, (_drone(81, 81, 1.0), _drone(82, 83, 0.5)))
    targets = q1.encode(frame)
    assert targets.dropped == 1
    (found,) = q1.decode(perfect_output(targets), threshold=0.99)
    assert found.distance_m == pytest.approx(0.5)
    assert found.center_uv == pytest.approx((82, 83), abs=1e-4)


def test_centres_on_the_image_border_stay_in_the_grid() -> None:
    frame = FrameAnnotation("f", "s", 320, 320, (_drone(320.0, 0.0, 1.0),))
    (found,) = q1.decode(perfect_output(q1.encode(frame)), threshold=0.99)
    assert found.center_uv == pytest.approx((320.0, 0.0), abs=1e-4)


def test_decode_keeps_local_maxima_above_the_threshold() -> None:
    out = np.zeros((q1.CHANNELS, 40, 40))
    out[q1.CONFIDENCE, 10, 10], out[q1.CONFIDENCE, 10, 11] = 0.9, 0.8  # same blob
    out[q1.CONFIDENCE, 30, 5], out[q1.CONFIDENCE, 20, 20] = 0.6, 0.2
    assert [d.score for d in q1.decode(out, threshold=0.5)] == [0.9, 0.6]
    assert len(q1.decode(out, threshold=0.5, max_detections=1)) == 1
    assert q1.decode(np.zeros((q1.CHANNELS, 40, 40)), threshold=0.5) == []


# --- packs ---------------------------------------------------------------------


def test_pack_round_trip(tmp_path) -> None:
    truth, _ = frames(n=7, seed=2)
    images = {f.image_path: np.full((320, 320), i, np.uint8) for i, f in enumerate(truth)}
    write_pack(tmp_path, "val", truth, lambda f: images[f.image_path])
    assert is_complete(tmp_path, "val")
    pack = PackedSplit(tmp_path, "val")
    assert len(pack) == 7
    assert pack.sequences() == ["a/01"]
    for i, f in enumerate(truth):
        back = pack.frame(i)
        assert pack.images[i, 0, 0] == i
        assert dataclasses.asdict(back.annotation) == dataclasses.asdict(f.annotation)
        np.testing.assert_array_equal(back.quaternion, f.quaternion)
        np.testing.assert_array_equal(back.tvec, TVEC)


def test_an_interrupted_pack_is_not_complete(tmp_path) -> None:
    truth, _ = frames(n=3)

    def broken(frame):
        raise OSError("connection lost")

    with pytest.raises(OSError, match="connection lost"):
        write_pack(tmp_path, "val", truth, broken)
    assert not is_complete(tmp_path, "val")
