import numpy as np
import pytest

from wingman.geometry import (
    FORWARD_MOUNT,
    UP_MOUNT,
    CameraMount,
    PinholeCamera,
    angle_between_deg,
    body_to_world_rotation,
    camera_to_level,
    derived_angles,
    level_to_camera,
    level_to_world,
    world_to_level,
)


@pytest.mark.parametrize("mount", [FORWARD_MOUNT, UP_MOUNT])
def test_mounts_are_proper_rotations(mount: CameraMount) -> None:
    r = mount.rotation_bc
    np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(r), 1.0)


def test_reflection_is_not_a_valid_mount() -> None:
    with pytest.raises(ValueError, match="proper rotation"):
        CameraMount(np.diag([1.0, 1.0, -1.0]), np.zeros(3))


def test_forward_camera_axes() -> None:
    np.testing.assert_allclose(
        level_to_camera([2.0, 0.0, 0.0], FORWARD_MOUNT), [0, 0, 2], atol=1e-12
    )
    left = level_to_camera([2.0, 1.0, 0.0], FORWARD_MOUNT)
    above = level_to_camera([2.0, 0.0, 1.0], FORWARD_MOUNT)
    assert left[0] < 0  # left of the observer -> left half of the image
    assert above[1] < 0  # above the observer -> upper half of the image


def test_up_camera_axes() -> None:
    np.testing.assert_allclose(level_to_camera([0.0, 0.0, 3.0], UP_MOUNT), [0, 0, 3], atol=1e-12)
    assert level_to_camera([1.0, 0.0, 3.0], UP_MOUNT)[1] > 0  # ahead -> lower half
    assert level_to_camera([0.0, 1.0, 3.0], UP_MOUNT)[0] < 0  # left -> left half


def test_camera_level_round_trip_with_attitude_and_offset() -> None:
    rng = np.random.default_rng(0)
    mount = CameraMount(FORWARD_MOUNT.rotation_bc, np.array([0.05, -0.01, 0.02]))
    p_c = rng.normal(size=(20, 3))
    for roll, pitch in [(0.1, -0.2), (-0.3, 0.25), (0.0, 0.0)]:
        p_o = camera_to_level(p_c, mount, roll, pitch)
        np.testing.assert_allclose(level_to_camera(p_o, mount, roll, pitch), p_c, atol=1e-12)


def test_nose_down_observer_sees_level_neighbour_above_the_axis() -> None:
    pitch = np.radians(10.0)
    # Positive pitch tilts the nose down: body x in world is (cos, 0, -sin).
    np.testing.assert_allclose(
        body_to_world_rotation(0.0, pitch, 0.0) @ [1.0, 0.0, 0.0],
        [np.cos(pitch), 0.0, -np.sin(pitch)],
        atol=1e-12,
    )
    p_c = level_to_camera([2.0, 0.0, 0.0], FORWARD_MOUNT, pitch_rad=pitch)
    assert np.degrees(np.arctan2(-p_c[1], p_c[2])) == pytest.approx(10.0)


def test_world_level_rotation() -> None:
    north = level_to_world([1.0, 0.0, 0.0], np.pi / 2)
    np.testing.assert_allclose(north, [0.0, 1.0, 0.0], atol=1e-12)
    d = np.array([[0.3, -1.2, 0.5], [2.0, 0.1, -0.4]])
    np.testing.assert_allclose(world_to_level(level_to_world(d, 0.7), 0.7), d, atol=1e-12)


def test_projection_matches_pinhole_formula() -> None:
    cam = PinholeCamera(320, 240, fx=200.0, fy=210.0, cx=159.5, cy=119.5)
    p = np.array([0.3, -0.2, 1.5])
    uv = cam.project(p)
    assert uv[0] == pytest.approx(200.0 * 0.3 / 1.5 + 159.5)
    assert uv[1] == pytest.approx(210.0 * -0.2 / 1.5 + 119.5)
    np.testing.assert_allclose(cam.backproject(uv, 1.5), p, atol=1e-12)


def test_optical_axis_hits_the_image_centre() -> None:
    cam = PinholeCamera.from_hfov(320, 320, 90.0)
    np.testing.assert_allclose(cam.project([0.0, 0.0, 1.0]), [159.5, 159.5])


def test_half_fov_maps_to_the_outer_pixel_edge() -> None:
    cam = PinholeCamera.from_hfov(320, 240, 90.0)
    u, _ = cam.project([1.0, 0.0, 1.0])  # 45 degrees to the right
    assert u == pytest.approx(cam.width - 0.5)


def test_projection_rejects_points_behind_the_camera() -> None:
    cam = PinholeCamera.from_hfov(320, 320, 90.0)
    with pytest.raises(ValueError, match="behind the camera"):
        cam.project([0.0, 0.0, -1.0])


def test_contains() -> None:
    cam = PinholeCamera.from_hfov(320, 240, 90.0)
    inside = cam.contains(np.array([[0.0, 0.0], [319.0, 239.0], [319.1, 10.0], [-0.1, 10.0]]))
    assert inside.tolist() == [True, True, False, False]


def test_derived_angles() -> None:
    a = derived_angles([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [1, 1, np.sqrt(2)]])
    np.testing.assert_allclose(a.distance_m, [1, 1, 1, 1, 2])
    np.testing.assert_allclose(a.elevation_deg, [0, 0, 90, 0, 45])
    np.testing.assert_allclose(a.azimuth_deg, [0, 90, 0, 180, 45])


def test_angle_between() -> None:
    assert angle_between_deg([1, 0, 0], [0, 1, 0]) == pytest.approx(90.0)
    assert angle_between_deg([1, 2, 3], [2, 4, 6]) == pytest.approx(0.0, abs=1e-12)
    assert angle_between_deg([1, 0, 0], [-1, 0, 0]) == pytest.approx(180.0)
    with pytest.raises(ValueError, match="zero vector"):
        angle_between_deg([0, 0, 0], [1, 0, 0])
