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
