"""Unit tests for camera ray-plane georeferencing and evaluation."""

from __future__ import annotations

import math

from resq.config import load_config
from resq.geo.eval_georef import run_georef_simulation
from resq.geo.georef import (
    CameraIntrinsics,
    compute_frame_footprint,
    enu_offset_to_pixel,
    pixel_to_enu_offset,
    pixel_to_latlon,
)
from resq.schemas import FramePose


def test_synthetic_roundtrip_nadir_and_oblique() -> None:
    intr = CameraIntrinsics(fx=920.0, fy=920.0, cx=640.0, cy=360.0)
    for yaw, pitch, roll in [(0.0, -90.0, 0.0), (47.0, -60.0, 3.0), (215.0, -55.0, -4.0)]:
        for u_in, v_in in [(640.0, 360.0), (300.0, 200.0), (950.0, 500.0)]:
            offset = pixel_to_enu_offset(u_in, v_in, intr, alt_agl_m=90.0, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)
            assert offset is not None
            uv_out = enu_offset_to_pixel(
                offset[0], offset[1], intr, alt_agl_m=90.0, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll
            )
            assert uv_out is not None
            assert abs(uv_out[0] - u_in) < 1e-6
            assert abs(uv_out[1] - v_in) < 1e-6


def test_nadir_gsd_and_yaw_rotation_sanity() -> None:
    intr = CameraIntrinsics(fx=1000.0, fy=1000.0, cx=500.0, cy=500.0)
    # At alt=100m nadir, 10 pixels right of principal point -> 1.0 m East when yaw=0
    off0 = pixel_to_enu_offset(510.0, 500.0, intr, alt_agl_m=100.0, yaw_deg=0.0, pitch_deg=-90.0, roll_deg=0.0)
    assert off0 is not None
    assert math.isclose(off0[0], 1.0, abs_tol=1e-6)
    assert math.isclose(off0[1], 0.0, abs_tol=1e-6)

    # At yaw=90 (camera top faces East), image top (v=490) -> 1.0 m East; image right (u=510) -> 1.0 m South
    off_top = pixel_to_enu_offset(500.0, 490.0, intr, alt_agl_m=100.0, yaw_deg=90.0, pitch_deg=-90.0, roll_deg=0.0)
    assert off_top is not None
    assert math.isclose(off_top[0], 1.0, abs_tol=1e-6)
    assert math.isclose(off_top[1], 0.0, abs_tol=1e-6)


def test_tilt_forward_sanity_and_unavailable_telemetry() -> None:
    intr = CameraIntrinsics(fx=1000.0, fy=1000.0, cx=500.0, cy=500.0)
    # Tilted 30 deg forward from nadir (pitch=-60) facing North (yaw=0): principal point hits North > 0
    off = pixel_to_enu_offset(500.0, 500.0, intr, alt_agl_m=100.0, yaw_deg=0.0, pitch_deg=-60.0, roll_deg=0.0)
    assert off is not None
    assert math.isclose(off[0], 0.0, abs_tol=1e-6)
    assert math.isclose(off[1], 100.0 * math.tan(math.radians(30.0)), abs_tol=1e-5)

    missing_pose = FramePose(frame_idx=0, timestamp_s=0.0, georef_status="unavailable")
    assert pixel_to_latlon(500.0, 500.0, missing_pose, intr) is None

    ok_pose = FramePose(
        frame_idx=0,
        timestamp_s=0.0,
        lat=26.15,
        lon=85.89,
        alt_agl_m=85.0,
        yaw_deg=35.0,
        pitch_deg=-65.0,
        roll_deg=0.0,
        georef_status="simulated_demo",
    )
    fp = compute_frame_footprint(ok_pose, intr, 1000, 1000)
    assert fp is not None and fp["type"] == "Polygon" and len(fp["coordinates"][0]) == 5


def test_georef_simulation_runs() -> None:
    cfg = load_config()
    metrics = run_georef_simulation(cfg)
    assert metrics.mode == "simulation"
    assert metrics.label == "simulation, not field validation"
    assert metrics.n_points > 100
    assert metrics.mean_error_m > 0.0
