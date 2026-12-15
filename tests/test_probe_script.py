"""End-to-end run of scripts/probe_data.py with every network call replaced by fakes.

This catches wiring mistakes before the script meets the real endpoints on Colab.
"""

import importlib.util
import io
import json
import subprocess
import zipfile

import numpy as np
import pytest
import yaml

from wingman.protocol import REPO_ROOT
from wingman.remote import RangeReader

PIL = pytest.importorskip("PIL.Image")


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "probe_data", REPO_ROOT / "scripts" / "probe_data.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _png(width: int, height: int, box=None) -> bytes:
    image = np.full((height, width), 180, dtype=np.uint8)
    if box:
        x, y, w, h = box
        image[y : y + h, x : x + w] = 20
    buffer = io.BytesIO()
    PIL.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


IMRC_YAML = yaml.dump(
    {
        "calibration": {
            "cf1": {
                "camera_matrix": [[170, 0, 160], [0, 170, 160], [0, 0, 1]],
                "dist_coeff": [0, 0, 0, 0, 0],
            }
        },
        "images": {
            "1/a.jpg": {
                "calibration": "cf1",
                "pose": [np.float64(v) for v in (0, 0, 1, 0, 0, 0, 1)],
                "t": 1.0,
                "visible_neighbors": [
                    {
                        "pix": [177.0, 160.0],
                        "pos": [np.float64(0.1), 0.0, 1.0],
                        "bb": [170.0, 155.0, 184.0, 165.0],
                    }
                ],
            }
        },
    }
)


def _zip_bytes() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("Real/Synchronized-Dataset/dataset_all.yaml", IMRC_YAML)
        zf.writestr("Real/Synchronized-Dataset/1/a.jpg", _png(320, 320))
    return buffer.getvalue()


AOT_CSV = (
    "flight_id,frame,id,range_distance_m,gt_left,gt_top,gt_right,gt_bottom,img_name\n"
    "f1,0,Airplane1,650.0,100,40,110,46,a.png\n"
    "f1,1,Airplane1,90.0,120,60,130,66,b.png\n"
)


@pytest.fixture
def script(monkeypatch):
    module = _load_script()
    remote = module.remote
    zip_blob = _zip_bytes()

    def webdav_walk(base, headers, **kwargs):
        if "dav/files" not in base:
            raise OSError("old-style endpoint disabled")
        return {
            "files": [("Real.zip", len(zip_blob)), ("sample.png", 1000)],
            "dirs": [],
            "requests": 1,
            "complete": True,
        }

    def fetch_bytes(url, *, max_bytes, headers=None, **kwargs):
        if url.endswith("sample.png"):
            return _png(320, 320)
        if url.endswith(".png"):  # AOT frames
            return _png(300, 200, box=(100, 40, 10, 6))
        raise AssertionError(f"unexpected download {url}")

    def s3_list(bucket, prefix="", **kwargs):
        if prefix == "":
            return {"prefixes": ["part1/"], "objects": [], "truncated": False}
        if prefix.endswith("ImageSets/"):
            return {
                "prefixes": [],
                "objects": [(prefix + "groundtruth.csv", 123)],
                "truncated": False,
            }
        return {"prefixes": [prefix + "f1/"], "objects": [], "truncated": True}

    def fetch_json(url, **kwargs):
        if "search" in url:
            return {"results": [{"dataset_id": "dam-footprints"}]}
        if url.endswith("/exports"):
            return {"links": []}
        if "/exports/geojson" in url:
            return {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [144.9, -37.8]},
                        "properties": {"structure_extrusion": 10.0},
                    }
                ],
            }
        return {
            "dataset_id": "x",
            "metas": {"default": {"title": "T", "license": "CC BY"}},
            "fields": [{"name": "structure_extrusion", "type": "double"}],
        }

    def fake_run(command, **kwargs):
        if command[:2] == ["git", "clone"]:
            target = command[-1]
            for rel in ("annotations/NPS-Drones-Dataset", "annotations/FL-Drones-Dataset"):
                folder = __import__("pathlib").Path(target).joinpath(*rel.split("/"))
                folder.mkdir(parents=True)
                (folder / "Clip_001.txt").write_text("0,1,0,0,4,4\n", encoding="utf-8")
            return subprocess.CompletedProcess(command, 0, "", "")
        return subprocess.CompletedProcess(command, 0, "abc123\n", "")

    monkeypatch.setattr(remote, "webdav_walk", webdav_walk)
    monkeypatch.setattr(remote, "fetch_bytes", fetch_bytes)
    monkeypatch.setattr(remote, "fetch_json", fetch_json)
    monkeypatch.setattr(remote, "s3_list", s3_list)
    monkeypatch.setattr(remote, "fetch_prefix", lambda url, n, headers=None: AOT_CSV.encode())
    monkeypatch.setattr(remote, "url_info", lambda url, **kw: {"status": 200, "is_html": True})
    monkeypatch.setattr(
        remote,
        "http_range_reader",
        lambda url, headers=None, block_size=1 << 20: RangeReader(
            lambda s, e: zip_blob[s : e + 1], len(zip_blob), 4096
        ),
    )
    monkeypatch.setattr(module.subprocess, "run", fake_run)
    return module


@pytest.mark.parametrize("dataset", ["imrc", "aot", "detfly", "npsfl", "melbourne"])
def test_probe_runs_end_to_end(script, tmp_path, dataset: str) -> None:
    run_id = f"20270101_{dataset}_probe"
    code = script.main(
        [
            dataset,
            "--allow-non-colab",
            "--results-root",
            str(tmp_path / "results"),
            "--work-dir",
            str(tmp_path / "work"),
            "--run-id",
            run_id,
        ]
    )
    assert code == 0
    run_dir = tmp_path / "results" / run_id
    assert sorted(p.name for p in run_dir.iterdir()) == ["config.yaml", "meta.json", "summary.json"]
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    failed = {name: rec.get("error") for name, rec in summary["steps"].items() if not rec["ok"]}
    assert failed == {}

    steps = summary["steps"]
    if dataset == "imrc":
        assert steps["list_share"]["failed_endpoints"]  # fell back to the second endpoint
        source = "Real.zip!Real/Synchronized-Dataset/dataset_all.yaml"
        labels = steps["analyze_labels"][source]
        assert labels["adapter"] == {"frames": 1, "drones": 1, "skipped": {}}
        assert labels["analysis"]["pix_vs_projection_px"]["with_distortion"][
            "max"
        ] == pytest.approx(0.0)
        assert steps["archives"]["zips"]["Real.zip"]["images"][0]["size_wh"] == [320, 320]
    if dataset == "aot":
        assert steps["image_check"]["box_order_votes"]["as_x_y"] >= 1
    if dataset == "npsfl":
        assert steps["annotations_nps"]["boxes"] == 1


def test_probe_refuses_to_run_outside_colab(monkeypatch, tmp_path) -> None:
    module = _load_script()
    monkeypatch.setattr(module, "on_colab", lambda: False)
    assert module.main(["imrc", "--results-root", str(tmp_path)]) == 2
    assert not any(tmp_path.iterdir())


def test_on_colab_is_false_without_google_packages(monkeypatch) -> None:
    module = _load_script()
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    if importlib.util.find_spec("google") is None:
        assert module.on_colab() is False


# --- round 2 probes ----------------------------------------------------------


def _jpeg_rgb_gray() -> bytes:
    gray = np.full((320, 320), 120, dtype=np.uint8)
    buffer = io.BytesIO()
    PIL.fromarray(np.stack([gray] * 3, axis=-1)).save(buffer, format="JPEG")
    return buffer.getvalue()


def _zip_of(files: dict) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buffer.getvalue()


def _flight_yaml() -> str:
    """Observer level and facing +x (quaternion w, x, y, z = 1, 0, 0, 0), forward camera."""
    from wingman.datasets.imrclab import rodrigues

    rvec = (2 * np.pi / 3) * np.array([1.0, -1.0, 1.0]) / np.sqrt(3)
    tvec = np.array([0.0, 0.0, -0.025])
    r_cb = rodrigues(rvec)
    images = {}
    for i, offset in enumerate(([0.6, 0.0, 0.0], [0.3, 0.1, 0.5], [0.1, -0.5, 0.05])):
        observer = np.array([1.0, 2.0, 1.0])
        world = observer + offset
        pos = r_cb @ np.asarray(offset) + tvec
        images[f"1/cf1_{i:05d}.jpg"] = {
            "calibration": "cf1",
            "pose": [*observer.tolist(), 1.0, 0.0, 0.0, 0.0],
            "visible_neighbors": [
                {
                    "pix": [160.0, 160.0],
                    "pos": pos.tolist(),
                    "pos_world": world.tolist(),
                    "bb": [150.0, 150.0, 170.0, 170.0],
                }
            ],
        }
    calibration = {
        "cf1": {
            "camera_matrix": [[170, 0, 160], [0, 170, 160], [0, 0, 1]],
            "dist_coeff": [0, 0, 0, 0, 0],
            "rvec": rvec.tolist(),
            "tvec": tvec.tolist(),
        }
    }
    return yaml.dump({"calibration": calibration, "images": images})


@pytest.fixture
def round2(monkeypatch):
    module = _load_script()
    remote = module.remote
    flight = _flight_yaml()
    jpeg = _jpeg_rgb_gray()
    blobs = {
        "physical_all.zip": _zip_of(
            {
                "physical_all/downwash/16/Synchronized-Dataset/dataset_all.yaml": flight,
                "physical_all/downwash/downwash_all.yaml": flight,
                "physical_all/downwash/16/Synchronized-Dataset/1/cf1_00000.jpg": jpeg,
            }
        ),
        "blender_test500.zip": _zip_of(
            {"blender_test500/dataset.yaml": flight, "blender_test500/cf1_0.jpg": jpeg}
        ),
        "models.zip": _zip_of({"models/yolo/best.pt": b"weights", "models/yolo/val.jpg": jpeg}),
        "Videos.zip": _zip_of({"Videos/Clip_001.mov": b"video"}),
        "Video_Annotation-v1.zip": _zip_of({"v1/Clip_001_gt.txt": "0 1 2 3 4\n"}),
        "Video_Annotation-v2.zip": _zip_of({"v2/Clip_001_gt.txt": "0 1 2 3 4\n"}),
    }

    def range_reader(url, headers=None, block_size=1 << 20):
        blob = blobs[url.rsplit("/", 1)[-1]]
        return RangeReader(lambda s, e: blob[s : e + 1], len(blob), 4096)

    def s3_list(bucket, prefix="", **kwargs):
        if prefix == "":
            return {"prefixes": ["part1/"], "objects": [], "truncated": False}
        return {"prefixes": [], "objects": [(prefix + "groundtruth.csv", 123)], "truncated": False}

    def fetch_bytes(url, *, max_bytes, headers=None, **kwargs):
        if url.endswith("LICENSE.txt"):
            return b"BSD 3-Clause License"
        if "valid_encounters" in url:
            return AOT_CSV.encode()
        raise AssertionError(f"unexpected download {url}")

    monkeypatch.setattr(
        remote,
        "webdav_walk",
        lambda base, headers, **kw: {
            "files": [
                (name, len(blobs[name]))
                for name in ("physical_all.zip", "blender_test500.zip", "models.zip")
            ],
            "dirs": [],
            "requests": 1,
            "complete": True,
        },
    )
    monkeypatch.setattr(remote, "http_range_reader", range_reader)
    monkeypatch.setattr(remote, "s3_list", s3_list)
    monkeypatch.setattr(remote, "fetch_bytes", fetch_bytes)
    monkeypatch.setattr(remote, "fetch_prefix", lambda url, n, headers=None: AOT_CSV.encode())
    monkeypatch.setattr(remote, "url_info", lambda url, **kw: {"status": 200, "is_html": True})
    return module


@pytest.mark.parametrize("probe", ["imrc_labels", "aot_ranges", "nps_videos"])
def test_round2_probes_run_end_to_end(round2, tmp_path, probe: str) -> None:
    results = tmp_path / "results"
    assert (
        round2.main(
            [
                probe,
                "--allow-non-colab",
                "--results-root",
                str(results),
                "--work-dir",
                str(tmp_path / "work"),
            ]
        )
        == 0
    )
    (run_dir,) = results.iterdir()
    assert run_dir.name.endswith(f"_{probe}")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    steps = summary["steps"]
    assert {n: r.get("error") for n, r in steps.items() if not r["ok"]} == {}

    if probe == "imrc_labels":
        physical = steps["zip:physical_all.zip"]
        flight = physical["labels"][
            "physical_all/downwash/16/Synchronized-Dataset/dataset_all.yaml"
        ]
        assert flight["frames"]["best"] == "wxyz/rad/body_to_camera"
        assert flight["level_frame"]["configuration_counts"] == {
            "ahead": 1,
            "vertical_offset": 1,
            "side": 1,
        }
        assert "physical_all/downwash/downwash_all.yaml" not in physical["labels"]
        assert physical["channels"][0]["max_channel_diff"] <= 2
        assert steps["zip:models.zip"]["files"][0]["path"] == "models/yolo/best.pt"
        assert steps["aggregate_level_frame"]["physical"]["count"] == 3
        assert steps["aggregate_level_frame"]["synthetic"]["count"] == 3
    if probe == "aot_ranges":
        assert steps["part1/encounters"]["analysis"]["n_rows"] == 2
    if probe == "nps_videos":
        assert steps["nps_licence"]["text"] == "BSD 3-Clause License"
        assert steps["nps_videos_zip"]["inventory"]["n_files"] == 1


def test_default_run_ids() -> None:
    module = _load_script()
    day = __import__("datetime").date(2026, 12, 10)
    assert module.default_run_id("imrc", day) == "20261210_imrc_probe"
    assert module.default_run_id("imrc_labels", day) == "20261210_imrc_labels"
