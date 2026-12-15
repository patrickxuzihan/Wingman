import numpy as np
import pytest
import yaml

from wingman.geometry import PinholeCamera
from wingman.opencv_camera import project_opencv
from wingman.probe import (
    bin_counts,
    describe_structure,
    inventory,
    load_yaml_lenient,
    numeric_summary,
    top_counts,
)


def test_describe_structure() -> None:
    data = {"images": {"1/a.png": {"pos": [1.0, 2.0, 3.0], "name": "cf1"}}, "n": 3, "flag": None}
    d = describe_structure(data)
    assert d["type"] == "dict"
    assert d["keys"]["n"] == {"type": "int", "example": 3}
    image = d["keys"]["images"]["keys"]["1/a.png"]
    assert image["keys"]["pos"] == {
        "type": "list",
        "length": 3,
        "item": {"type": "float", "example": 1.0},
    }
    assert describe_structure({"a": {"b": {"c": 1}}}, max_depth=1)["keys"]["a"]["keys"]["b"] == {
        "type": "dict",
        "truncated": True,
    }
    many = describe_structure({str(i): i for i in range(100)}, max_keys=5)
    assert many["n_keys"] == 100
    assert len(many["keys"]) == 5


def test_inventory() -> None:
    inv = inventory(
        [("real/a.png", 10), ("real/b.0001.png", 20), ("synthetic.zip", 1000), ("x/y.tar.gz", 5)]
    )
    assert inv["n_files"] == 4
    assert inv["total_bytes"] == 1035
    assert inv["by_extension"][".png"] == {"count": 2, "bytes": 30}
    assert inv["by_extension"][".tar.gz"] == {"count": 1, "bytes": 5}
    assert inv["by_top_level"]["(root)"] == {"count": 1, "bytes": 1000}
    assert inv["largest"][0] == {"path": "synthetic.zip", "bytes": 1000}


def test_numeric_summary_and_bins() -> None:
    s = numeric_summary([3.0, 1.0, 2.0, float("nan")])
    assert s["count"] == 3
    assert s["min"] == 1.0
    assert s["median"] == 2.0
    assert numeric_summary([]) == {"count": 0}
    counts = bin_counts([0.2, 0.7, 0.9, 5.0, -1.0], [0.0, 0.5, 1.0])
    assert [c["count"] for c in counts] == [1, 2, 1]
    assert top_counts(["a", "b", "a"]) == [{"value": "a", "count": 2}, {"value": "b", "count": 1}]


def test_lenient_yaml_reads_numpy_scalars_written_by_yaml_dump() -> None:
    original = {
        "pose": [np.float64(1.5), np.float32(-2.25), np.int64(7)],
        "pix": (np.float64(10.0), np.float64(20.5)),
        "plain": [1, "two"],
    }
    text = yaml.dump(original)
    assert "python/object/apply" in text  # what yaml.dump really writes for numpy values
    data, unsupported = load_yaml_lenient(text)
    assert data == {"pose": [1.5, -2.25, 7], "pix": [10.0, 20.5], "plain": [1, "two"]}
    assert unsupported == {}


def test_lenient_yaml_never_builds_arbitrary_objects() -> None:
    text = "x: !!python/object/apply:os.system ['echo hacked']\ny: !!python/name:os.system ''\n"
    data, unsupported = load_yaml_lenient(text)
    assert data["x"] == {"__unsupported_tag__": "python/object/apply:os.system"}
    assert data["y"] == {"__unsupported_tag__": "python/name:os.system"}
    assert sum(unsupported.values()) == 2


def test_project_opencv_without_distortion_matches_the_pinhole_camera() -> None:
    cam = PinholeCamera(320, 320, fx=180.0, fy=175.0, cx=160.5, cy=158.0)
    points = np.array([[0.1, -0.2, 1.0], [-0.3, 0.05, 2.5]])
    np.testing.assert_allclose(project_opencv(points, cam.matrix), cam.project(points))
    np.testing.assert_allclose(
        project_opencv(points, cam.matrix, [0, 0, 0, 0, 0]), cam.project(points)
    )


def test_project_opencv_with_distortion_hand_computed() -> None:
    k = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
    # x' = 0.2, y' = 0.1, r2 = 0.05; radial = 1 + 0.1 * 0.05 = 1.005
    # x'' = 0.2 * 1.005 + 2 * 0.01 * 0.2 * 0.1 + 0.02 * (0.05 + 2 * 0.04) = 0.204
    # y'' = 0.1 * 1.005 + 0.01 * (0.05 + 2 * 0.01) + 2 * 0.02 * 0.2 * 0.1 = 0.102
    uv = project_opencv([[0.4, 0.2, 2.0]], k, [0.1, 0.0, 0.01, 0.02])
    np.testing.assert_allclose(uv, [[50.0 + 20.4, 40.0 + 10.2]], atol=1e-9)
    with pytest.raises(ValueError, match="distortion"):
        project_opencv([[0, 0, 1]], k, [0.1, 0.2, 0.3])
