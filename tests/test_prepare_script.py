"""End-to-end run of scripts/prepare_imrc.py on small fake archives, without a network."""

import importlib.util
import io
import json
import zipfile

import numpy as np
import pytest
import yaml

from q1_fixtures import flight_labels
from wingman.pack import PackedSplit
from wingman.protocol import REPO_ROOT

PIL = pytest.importorskip("PIL.Image")

SPLITS = {
    "synthetic_train": ("blender_train50k",),
    "synthetic_test": ("blender_test500",),
    "train": ("random_flight/02", "teleop/11"),
    "val": ("random_flight/13",),
    "test": ("random_flight/10",),
    "test_downwash": ("downwash/12",),
    "unused": ("downwash/01",),
}


def _image(seed: int) -> bytes:
    gray = np.random.default_rng(seed).integers(0, 255, (320, 320), dtype=np.uint8)
    buffer = io.BytesIO()
    PIL.fromarray(np.stack([gray] * 3, axis=-1)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def script(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "prepare_imrc", REPO_ROOT / "scripts" / "prepare_imrc.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    archives = tmp_path / "archives"
    archives.mkdir()
    with zipfile.ZipFile(archives / "physical_all.zip", "w") as zf:
        for seed, flight in enumerate(
            [
                "random_flight/02",
                "random_flight/10",
                "random_flight/13",
                "teleop/11",
                "downwash/01",
                "downwash/12",
            ]
        ):
            labels = flight_labels(6, seed)
            group, number = flight.split("/")
            root = f"physical_all/{flight}/Synchronized-Dataset"
            name = "downwash12.yaml" if flight == "downwash/12" else "dataset_all.yaml"
            zf.writestr(f"{root}/{name}", yaml.dump(labels))
            for k in labels["images"]:
                zf.writestr(f"{root}/{k}", _image(seed))
            if flight != "random_flight/02":  # not every flight has a list
                listed = [list(labels["images"])[-1]]
                zf.writestr(f"{root}/filter.yaml", yaml.dump({"exclude": listed}))
        # Random subsets made by the authors: they must not limit or extend anything.
        zf.writestr("physical_all/teleop/teleop1000.yaml", yaml.dump(flight_labels(2, 90)))
        zf.writestr("physical_all/downwash/downwash_all.yaml", yaml.dump(flight_labels(2, 91)))
    for name in ("blender_train50k", "blender_test500"):
        labels = flight_labels(4, 50)
        with zipfile.ZipFile(archives / f"{name}.zip", "w") as zf:
            zf.writestr(f"{name}/dataset.yaml", yaml.dump(labels))
            for k in labels["images"]:
                zf.writestr(f"{name}/{k}", _image(1))
    (archives / "models.zip").write_bytes(b"weights")

    sizes = {p.name: p.stat().st_size for p in archives.iterdir()}
    monkeypatch.setattr(
        module.remote, "webdav_walk", lambda base, headers: {"files": list(sizes.items())}
    )

    def no_download(*args, **kwargs):
        raise AssertionError("the archives are already there")

    monkeypatch.setattr(module.remote, "download", no_download)
    monkeypatch.setattr(module, "load_splits", lambda name: SPLITS)
    module.test_args = [
        "--archive-dir", str(archives), "--pack-dir", str(tmp_path / "packs"),
        "--results-root", str(tmp_path / "results"), "--preview-dir", str(tmp_path / "previews"),
        "--run-id", "20270101_imrc_prepare",
    ]  # fmt: skip
    return module


def test_prepare_packs_every_split(script, tmp_path) -> None:
    assert script.main([*script.test_args, "--allow-non-colab"]) == 0
    summary = json.loads(
        (tmp_path / "results" / "20270101_imrc_prepare" / "summary.json").read_text()
    )
    splits = summary["splits"]
    assert {k: v["frames"] for k, v in splits.items()} == {
        "synthetic_train": 4, "synthetic_test": 4, "train": 11, "val": 5, "test": 5,
        "test_downwash": 5,
    }  # fmt: skip
    assert splits["val"]["dropped"] == {"image_missing": 0, "excluded_by_authors": 1}
    assert splits["train"]["exclusion_lists"] == {"flights_with_list": 1, "listed": 1, "known": 1}
    assert all(v["max_level_residual_m"] < 1e-9 for v in splits.values())
    train = PackedSplit(tmp_path / "packs", "train")
    assert train.sequences() == ["random_flight/02", "teleop/11"]
    assert train.images.std() > 1  # real pixels, not zeros
    assert len(list((tmp_path / "previews").glob("*.png"))) == 6

    # A second run in the same session finds the packs and does nothing.
    assert script.main([*script.test_args, "--allow-non-colab"]) == 0


def test_prepare_stops_when_the_exclusion_lists_do_not_match(script, monkeypatch) -> None:
    monkeypatch.setattr(script.imrclab, "excluded_images", lambda data: {"other/name.jpg"})
    with pytest.raises(RuntimeError, match="do not match"):
        script.main([*script.test_args, "--allow-non-colab"])


def test_prepare_stops_when_a_flight_has_no_usable_frame(script, monkeypatch) -> None:
    monkeypatch.setattr(script.imrclab, "labelled_frames", lambda *a, **k: ([], {"no_pose": 6}))
    with pytest.raises(RuntimeError, match="no usable frame"):
        script.main([*script.test_args, "--allow-non-colab"])


def test_prepare_stops_when_the_conventions_do_not_hold(script, monkeypatch) -> None:
    original = script.imrclab.camera_to_level
    monkeypatch.setattr(
        script.imrclab, "camera_to_level", lambda p, r, t, q: original(p, r, t, q[[1, 2, 3, 0]])
    )
    with pytest.raises(RuntimeError, match="conventions do not hold"):
        script.main([*script.test_args, "--allow-non-colab"])


def test_prepare_refuses_to_run_outside_colab(script, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(script, "on_colab", lambda: False)
    assert script.main(script.test_args) == 2
    assert not (tmp_path / "packs").exists()
