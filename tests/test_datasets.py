"""Dataset adapters and probes, tested on small synthetic stand-ins for each format."""

import numpy as np
import pytest
import yaml

from wingman.datasets import aot, detfly, dronedet, imrclab, melbourne
from wingman.geometry import body_to_world_rotation
from wingman.opencv_camera import project_opencv
from wingman.probe import load_yaml_lenient
from wingman.protocol import load_protocol

PROTOCOL = load_protocol()
K = [[170.0, 0.0, 160.0], [0.0, 170.0, 160.0], [0.0, 0.0, 1.0]]
DIST = [0.01, -0.002, 0.0005, 0.0003, 0.0]


# --- IMRCLab ----------------------------------------------------------------


def _imrc_neighbour(pos, name="cf2"):
    u, v = project_opencv([pos], K, DIST)[0]
    return {
        "name": name,
        "pix": [np.float64(u), np.float64(v)],
        "pos": [np.float64(c) for c in pos],
        "pos_world": [0.0, 0.0, 0.0],
        "bb": [u - 6.0, v - 5.0, u + 6.0, v + 5.0],
        "corners": [[0, 0]] * 8,
    }


def _imrc_data():
    return {
        "calibration": {
            "cf1": {
                "camera_matrix": K,
                "dist_coeff": DIST,
                "rvec": [0, 0, 0],
                "tvec": [0.0, 0.0, -0.025],
            }
        },
        "images": {
            "1/img_0001.jpg": {
                "calibration": "cf1",
                "pose": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                "t": 10.0,
                "neighbors": [],
                "visible_neighbors": [_imrc_neighbour([0.1, -0.05, 0.8])],
            },
            "2/img_0002.jpg": {
                "calibration": "cf1",
                "pose": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                "t": 10.1,
                "neighbors": [],
                "visible_neighbors": [
                    _imrc_neighbour([-0.2, 0.1, 1.5]),
                    _imrc_neighbour([0.0, 0.0, 0.4], name="cf3"),
                ],
            },
            "0/img_0003.jpg": {
                "calibration": "cf1",
                "pose": [0] * 7,
                "t": 10.2,
                "visible_neighbors": [],
            },
        },
    }


def test_imrclab_analysis_round_trips_through_yaml_dump() -> None:
    # The authors write the labels with yaml.dump, which tags numpy floats.
    data, unsupported = load_yaml_lenient(yaml.dump(_imrc_data()))
    assert unsupported == {}
    report = imrclab.analyze_labels(
        data, distance_edges=PROTOCOL.bins.q1_distance_m, size_edges=PROTOCOL.bins.q2_size_px
    )
    assert report["n_images"] == 3
    assert report["images_by_folder"] == {"0": 1, "1": 1, "2": 1}
    assert report["visible_neighbours_per_image"] == {"0": 1, "1": 1, "2": 1}
    assert report["n_visible_neighbours"] == 3
    # distances 0.808, 1.516 and 0.4 m -> bins [0, 0.5), [0.75, 1), [1, inf)
    assert [b["count"] for b in report["distance_bins_q1"]] == [1, 0, 1, 1]
    residual = report["pix_vs_projection_px"]
    assert residual["with_distortion"]["max"] == pytest.approx(0.0, abs=1e-9)
    assert residual["without_distortion"]["max"] > 0.0
    assert report["pose_quaternion"]["norm"]["min"] == 0.0  # the all-zero pose


def test_imrclab_adapter() -> None:
    frames, skipped = imrclab.to_frame_annotations(_imrc_data())
    assert [len(f.drones) for f in frames] == [1, 2, 0]
    assert frames[1].frame_id == "2/img_0002.jpg"
    assert frames[1].sequence_id == "cf1"
    assert frames[0].drones[0].p_camera == pytest.approx((0.1, -0.05, 0.8))
    assert frames[0].drones[0].p_level is None
    assert skipped == {}


def test_imrclab_analysis_of_unexpected_content() -> None:
    report = imrclab.analyze_labels({"something": 1}, distance_edges=[0, 1], size_edges=[0, 8])
    assert "error" in report


# --- AOT --------------------------------------------------------------------

AOT_CSV = (
    "flight_id,frame,id,range_distance_m,gt_left,gt_top,gt_right,gt_bottom,img_name\n"
    "f1,0,Airplane1,650.0,100,40,110,46,a.png\n"
    "f1,1,Airplane1,90.0,200,50,240,90,b.png\n"
    "f1,2,Bird1,,10,10,13,13,c.png\n"
    "f2,0,Helicopter1,250"  # truncated line from a byte-range read
)


def test_aot_csv_analysis_drops_the_partial_line() -> None:
    report = aot.analyze_groundtruth_csv(
        AOT_CSV, distance_edges=PROTOCOL.bins.q2_distance_m, size_edges=PROTOCOL.bins.q2_size_px
    )
    assert report["n_rows"] == 3
    assert report["rows_with_range"] == 2
    assert report["rows_with_box"] == 3
    ranges = {b["bin"]: b["count"] for b in report["range_bins_q2"]}
    assert ranges["[0, 100)"] == 1
    assert ranges["[400, 700)"] == 1
    sizes = {b["bin"]: b["count"] for b in report["box_size_bins_q2"]}
    assert sizes["[0, 8)"] == 2  # 3x3 and sqrt(10*6)
    assert sizes["[32, 64)"] == 1
    assert report["n_flights_in_sample"] == 1


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"gt_left": "1", "gt_top": "2", "gt_right": "5", "gt_bottom": "10"}, (1, 2, 4, 8)),
        ({"x": "1", "y": "2", "w": "3", "h": "4"}, (1, 2, 3, 4)),
        ({"bb": "[1355.2, 1133.4, 6.0, 6.0]"}, (1355.2, 1133.4, 6.0, 6.0)),
        ({"bb": ""}, None),
        ({"gt_left": "x", "gt_top": "2", "gt_right": "5", "gt_bottom": "10"}, None),
    ],
)
def test_aot_box_from_row(row, expected) -> None:
    box = aot.box_from_row(row)
    assert box == (pytest.approx(expected) if expected else None)


def test_aot_box_order_check_finds_the_object() -> None:
    image = np.full((200, 200), 200.0)
    image[30:36, 120:128] = 20.0  # object at x = 120, y = 30, w = 8, h = 6
    contrast = aot.compare_box_orders(image, (120.0, 30.0, 8.0, 6.0))
    assert contrast["as_x_y"] > 100
    assert contrast["as_y_x"] == pytest.approx(0.0)
    assert aot.box_contrast(image, 195, 10, 10, 10) is None  # leaves the image


def test_aot_rows_for_image_check() -> None:
    _, rows = aot.read_rows(AOT_CSV)
    chosen = aot.rows_for_image_check(rows, limit=2)
    assert [r["img_name"] for r in chosen] == ["a.png", "b.png"]


# --- NPS-Drones / FL-Drones -------------------------------------------------


def test_dronedet_parser() -> None:
    text = "56,1,1072,194,1082,204\n57,2,0,0,10,10,-4,5,6,15\n\nbad,line\n58,1,1,2,3\n"
    frames, bad = dronedet.parse_annotation(text)
    assert frames[0] == (56, [(1072.0, 194.0, 1082.0, 204.0)])
    assert len(frames[1][1]) == 2
    assert bad == 2


def test_dronedet_analysis() -> None:
    files = {
        "Clip_001.txt": "0,1,0,0,4,4\n1,1,-2,0,2,4\n",
        "Clip_002.txt": "5,2,0,0,40,40,1,1,2,2\n",
    }
    report = dronedet.analyze_annotations(files, size_edges=PROTOCOL.bins.q2_size_px)
    assert report["n_files"] == 2
    assert report["annotated_frames"] == 3
    assert report["boxes"] == 4
    assert report["boxes_per_frame"] == {"1": 2, "2": 1}
    assert report["boxes_with_negative_coordinates"] == 1
    assert report["per_file"]["Clip_002.txt"]["first_frame"] == 5


# --- Melbourne / Det-Fly ----------------------------------------------------


def test_melbourne_summaries_and_urls() -> None:
    meta = {
        "dataset_id": "2023-building-footprints",
        "metas": {
            "default": {"title": "2023 Building Footprints", "license": "CC BY", "records_count": 3}
        },
        "fields": [{"name": "structure_extrusion", "type": "double", "label": "Height"}],
    }
    summary = melbourne.summarize_dataset_meta(meta)
    assert summary["license"] == "CC BY"
    assert summary["fields"][0]["name"] == "structure_extrusion"

    square = [[[144.95, -37.81], [144.96, -37.81], [144.96, -37.80], [144.95, -37.81]]]
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": square},
                "properties": {"structure_extrusion": 12.5, "roof_type": "Flat"},
            },
            {
                "type": "Feature",
                "geometry": {"type": "MultiPolygon", "coordinates": [square]},
                "properties": {"structure_extrusion": 30.0, "roof_type": "Hip"},
            },
        ],
    }
    g = melbourne.summarize_geojson(geojson)
    assert g["n_features"] == 2
    assert g["geometry_types"] == {"Polygon": 1, "MultiPolygon": 1}
    assert g["numeric_properties"]["structure_extrusion"]["max"] == 30.0
    assert g["x_range"] == [144.95, 144.96]
    assert melbourne.export_url("x", "geojson", limit=5).endswith(
        "/datasets/x/exports/geojson?limit=5"
    )
    assert "select=dataset_id" in melbourne.search_url("building footprints")


def test_detfly_download_variant() -> None:
    sharepoint = detfly.LINKS["onedrive_images"]
    assert detfly.direct_download_variant(sharepoint).endswith("&download=1")
    assert detfly.direct_download_variant(detfly.LINKS["baidu_images"]) is None


# --- IMRCLab frames (round 2) ----------------------------------------------


def _quaternion_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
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


def test_rodrigues_and_quaternions() -> None:
    forward = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])  # body -> camera
    rvec = (2 * np.pi / 3) * np.array([1.0, -1.0, 1.0]) / np.sqrt(3)
    np.testing.assert_allclose(imrclab.rodrigues(rvec), forward, atol=1e-12)
    np.testing.assert_allclose(imrclab.rodrigues([0, 0, 0]), np.eye(3))

    roll, pitch, yaw = 0.1, -0.2, 2.5
    q = _quaternion_wxyz(roll, pitch, yaw)
    expected = body_to_world_rotation(roll, pitch, yaw)
    np.testing.assert_allclose(imrclab.quaternion_to_matrix(q, "wxyz")[0], expected, atol=1e-12)
    q_xyzw = np.roll(q, -1)
    np.testing.assert_allclose(
        imrclab.quaternion_to_matrix(q_xyzw, "xyzw")[0], expected, atol=1e-12
    )
    angles = imrclab.euler_zyx_deg(expected[None])
    assert angles["yaw"][0] == pytest.approx(np.degrees(yaw))
    assert angles["pitch"][0] == pytest.approx(np.degrees(pitch))
    with pytest.raises(ValueError, match="order"):
        imrclab.quaternion_to_matrix(q, "zyxw")


def _imrc_flight(n: int = 30, seed: int = 0) -> dict:
    """A flight labelled with quaternions in (w, x, y, z) order and rvec in radians,
    rvec/tvec being the body-to-camera transform."""
    rng = np.random.default_rng(seed)
    rvec, tvec = np.array([1.2, -1.25, 1.1]), np.array([0.0, 0.0, -0.025])
    r_cb = imrclab.rodrigues(rvec)
    images = {}
    for i in range(n):
        roll, pitch, yaw = rng.normal(0, 0.05), rng.normal(0, 0.05), rng.uniform(-np.pi, np.pi)
        observer = rng.uniform(-1, 1, 3) + [0, 0, 1]
        r_wb = body_to_world_rotation(roll, pitch, yaw)
        p_b = np.array([rng.uniform(0.4, 0.9), rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)])
        world = observer + r_wb @ p_b
        pos = r_cb @ p_b + tvec
        u, v = project_opencv([pos], K)[0]
        images[f"1/cf1_{i:05d}.jpg"] = {
            "calibration": "cf1",
            "pose": [*observer, *_quaternion_wxyz(roll, pitch, yaw)],
            "visible_neighbors": [
                {
                    "pix": [u, v],
                    "pos": pos.tolist(),
                    "pos_world": world.tolist(),
                    "bb": [u - 5, v - 5, u + 5, v + 5],
                }
            ],
        }
    calibration = {
        "cf1": {
            "camera_matrix": K,
            "dist_coeff": [0] * 5,
            "rvec": rvec.tolist(),
            "tvec": tvec.tolist(),
        }
    }
    return {"calibration": calibration, "images": images}


def test_frame_hypotheses_find_the_convention_used() -> None:
    report = imrclab.frame_hypotheses(_imrc_flight())
    assert report["best"] == "wxyz/rad/body_to_camera"
    assert report["residual_m"]["wxyz/rad/body_to_camera"]["max"] == pytest.approx(0.0, abs=1e-9)
    assert report["residual_m"]["xyzw/rad/body_to_camera"]["median"] > 0.05
    assert report["observer_attitude_deg"]["pitch"]["count"] == 30


def test_level_frame_positions_match_the_body_offsets() -> None:
    data = _imrc_flight(n=5, seed=1)
    frames, skipped = imrclab.to_frame_annotations(data, quaternion_order="wxyz")
    assert skipped == {}
    for frame in frames:
        drone = frame.drones[0]
        # With small roll and pitch, the level-frame position is close to the body offset,
        # and its distance equals the world-frame distance exactly.
        assert np.linalg.norm(drone.p_level) == pytest.approx(
            np.linalg.norm(
                np.subtract(
                    data["images"][frame.frame_id]["visible_neighbors"][0]["pos_world"],
                    data["images"][frame.frame_id]["pose"][:3],
                )
            )
        )
        assert drone.p_level[0] > 0.3  # ahead of the observer
    assert imrclab.to_frame_annotations(data)[0][0].drones[0].p_level is None


def test_choose_label_files_avoids_double_counting() -> None:
    paths = [
        "physical_all/downwash/16/Synchronized-Dataset/dataset_all.yaml",
        "physical_all/downwash/downwash_all.yaml",
        "physical_all/teleop/dataset_all.yaml",
        "physical_all/downwash/16/Raw-Dataset/cf8/calibration.yaml",
        "blender_train50k/dataset.yaml",
    ]
    assert imrclab.choose_label_files(paths) == [
        "blender_train50k/dataset.yaml",
        "physical_all/downwash/16/Synchronized-Dataset/dataset_all.yaml",
    ]
    assert imrclab.flight_id(paths[0]) == "downwash/16"
    assert imrclab.flight_id("blender_train50k/dataset.yaml") == "blender_train50k"


# --- AOT ranges (round 2) ---------------------------------------------------


def test_aot_placeholder_boxes_and_range_table() -> None:
    assert aot.is_placeholder_box(6.0, 6.0)
    assert aot.is_placeholder_box(16.0, 16.0)
    assert not aot.is_placeholder_box(6.0, 7.0)
    _, rows = aot.read_rows(AOT_CSV)
    table = {b["bin"]: b for b in aot.range_size_table(rows, PROTOCOL.bins.q2_distance_m)}
    assert table["[0, 100)"] == {
        "bin": "[0, 100)",
        "count": 1,
        "median_size_px": 40.0,
        "placeholder_share": 0.0,
    }
    assert table["[100, 200)"]["count"] == 0
    report = aot.analyze_groundtruth_csv(
        AOT_CSV, distance_edges=PROTOCOL.bins.q2_distance_m, size_edges=PROTOCOL.bins.q2_size_px
    )
    assert report["placeholder_boxes"] == 0
    assert sum(b["count"] for b in report["range_bins_fine"]) == 2


def test_camera_to_level_matches_the_world_based_ground_truth() -> None:
    data = _imrc_flight(n=12, seed=3)
    calib = data["calibration"]["cf1"]
    frames, _ = imrclab.to_frame_annotations(data, quaternion_order="wxyz")
    for frame in frames:
        entry = data["images"][frame.frame_id]
        drone = frame.drones[0]
        p_o = imrclab.camera_to_level(
            drone.p_camera, calib["rvec"], calib["tvec"], entry["pose"][3:]
        )
        np.testing.assert_allclose(p_o[0], drone.p_level, atol=1e-12)
    assert imrclab.CONVENTION == "wxyz/rad/body_to_camera"
