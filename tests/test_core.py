"""Unit tests for One-Euro filter, calibration persistence, and grip/vision geometry."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from core.calibration import CalibrationConfig, CalibrationSession, load_config
from core.signal_filter import OneEuroFilter
from core.vision_tracker import DEFAULT_MODEL_PATH, VisionTracker
from ui.hud import TelemetryHUD


@dataclass
class _MockLandmark:
    x: float
    y: float
    z: float = 0.0


def _make_hand_landmarks(
    wrist_xy: tuple[float, float],
    palm_size: float = 0.10,
    tip_distance_factor: float = 1.30,
) -> list[_MockLandmark]:
    """Build 21 synthetic landmarks with controlled wrist, palm scale, and fingertip spread."""
    wx, wy = wrist_xy
    lms = [_MockLandmark(wx, wy) for _ in range(21)]
    # Middle MCP (9) directly above wrist at distance = palm_size
    lms[9] = _MockLandmark(wx, wy - palm_size)
    # Four fingertips (8, 12, 16, 20) placed radially at palm_size * tip_distance_factor
    tip_dist = palm_size * tip_distance_factor
    for idx, angle_deg in zip((8, 12, 16, 20), (-110.0, -95.0, -80.0, -65.0)):
        rad = math.radians(angle_deg)
        lms[idx] = _MockLandmark(wx + math.cos(rad) * tip_dist, wy + math.sin(rad) * tip_dist)
    return lms


def test_one_euro_filter_suppresses_jitter_and_tracks_turns() -> None:
    rng = np.random.default_rng(7)
    euro = OneEuroFilter(min_cutoff=1.0, beta=1.5, d_cutoff=1.0)

    idle_raw = rng.normal(0.0, 0.03, size=120)
    idle_filtered = [euro.filter(float(x), timestamp=i / 60.0) for i, x in enumerate(idle_raw)]
    assert np.std(idle_filtered[10:]) < np.std(idle_raw[10:]) * 0.55

    t_base = 120 / 60.0
    for step in range(1, 31):
        out = euro.filter(0.8, timestamp=t_base + step / 60.0)
    assert out > 0.72


def test_calibration_session_saves_median_neutral_angle(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = CalibrationConfig(max_steer_angle_deg=40.0, deadzone=0.05)
    session = CalibrationSession(config=cfg, duration_seconds=3.0, config_path=cfg_path)

    session.start(now=10.0)
    done, rem = session.update(4.0, now=11.0)
    assert done is False
    assert rem == pytest.approx(2.0)

    session.update(5.0, now=12.0)
    session.update(25.0, now=12.5)
    done, rem = session.update(6.0, now=13.1)
    assert done is True
    assert rem == 0.0

    loaded = load_config(cfg_path)
    assert loaded.neutral_angle_deg == pytest.approx(5.5)
    assert loaded.max_steer_angle_deg == pytest.approx(40.0)


def test_calibration_waits_for_two_hands_before_counting_down(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    session = CalibrationSession(duration_seconds=3.0, config_path=cfg_path)
    session.start(now=0.0)

    # No hands visible for 5 seconds -> countdown stays at 3.0s
    done, rem = session.update(None, now=5.0)
    assert done is False
    assert rem == pytest.approx(3.0)

    # Hands appear at t=5.0 -> completes at t=8.0
    done, rem = session.update(1.5, now=5.0)
    assert done is False
    assert rem == pytest.approx(3.0)

    done, rem = session.update(1.5, now=8.1)
    assert done is True
    assert load_config(cfg_path).neutral_angle_deg == pytest.approx(1.5)


def test_vision_wrist_angle_and_deadzone() -> None:
    angle = VisionTracker.compute_steering_angle_deg((0.2, 0.4), (0.8, 0.6))
    expected = math.degrees(math.atan2(0.2, 0.6))
    assert angle == pytest.approx(expected)

    assert (
        VisionTracker.normalize_steering(
            angle_deg=1.5, neutral_angle_deg=0.0, max_steer_angle_deg=45.0, deadzone=0.06
        )
        == 0.0
    )
    assert (
        VisionTracker.normalize_steering(
            angle_deg=50.0, neutral_angle_deg=0.0, max_steer_angle_deg=45.0, deadzone=0.06
        )
        == pytest.approx(1.0)
    )
    # Gamma > 1.0 softens small center turns while preserving full lock
    linear_small = VisionTracker.normalize_steering(
        angle_deg=20.0, neutral_angle_deg=0.0, max_steer_angle_deg=60.0, deadzone=0.10, gamma=1.0
    )
    curved_small = VisionTracker.normalize_steering(
        angle_deg=20.0, neutral_angle_deg=0.0, max_steer_angle_deg=60.0, deadzone=0.10, gamma=1.65
    )
    assert 0.0 < curved_small < linear_small


def test_scale_invariant_grip_ratio_and_pedals() -> None:
    # Closed fist (<= 0.85 * palm_scale) -> 0.0 regardless of palm size
    closed_near = [(lm.x, lm.y, lm.z) for lm in _make_hand_landmarks((0.3, 0.5), 0.16, 0.75)]
    closed_far = [(lm.x, lm.y, lm.z) for lm in _make_hand_landmarks((0.3, 0.5), 0.06, 0.75)]
    assert VisionTracker.compute_grip_ratio(closed_near) == pytest.approx(0.0)
    assert VisionTracker.compute_grip_ratio(closed_far) == pytest.approx(0.0)

    # Wide open hand (>= 1.75 * palm_scale) -> 1.0 regardless of palm size
    open_near = [(lm.x, lm.y, lm.z) for lm in _make_hand_landmarks((0.7, 0.5), 0.16, 1.85)]
    open_far = [(lm.x, lm.y, lm.z) for lm in _make_hand_landmarks((0.7, 0.5), 0.06, 1.85)]
    assert VisionTracker.compute_grip_ratio(open_near) == pytest.approx(1.0)
    assert VisionTracker.compute_grip_ratio(open_far) == pytest.approx(1.0)

    # Throttle / Coast / Brake proportional mapping
    assert VisionTracker.map_grip_to_pedals(0.15) == (1.0, 0.0, "GAS")
    thr, brk, state = VisionTracker.map_grip_to_pedals(0.275)
    assert thr == pytest.approx(0.5)
    assert brk == 0.0
    assert state == "GAS"

    assert VisionTracker.map_grip_to_pedals(0.45) == (0.0, 0.0, "COAST")

    thr, brk, state = VisionTracker.map_grip_to_pedals(0.60)
    assert thr == 0.0
    assert brk == pytest.approx(0.05 / 0.35)
    assert state == "BRAKE"

    assert VisionTracker.map_grip_to_pedals(0.95) == (0.0, 1.0, "BRAKE")


def test_steering_independent_of_finger_openness_and_failsafe_decay() -> None:
    mock_landmarker = MagicMock()
    tracker = VisionTracker(landmarker=mock_landmarker)
    cfg = CalibrationConfig()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    # Same tilted wrists, closed vs. open fingers -> steering stays identical
    left_closed = _make_hand_landmarks((0.25, 0.40), tip_distance_factor=0.95)  # grip ~0.11 -> GAS
    right_closed = _make_hand_landmarks((0.75, 0.70), tip_distance_factor=0.95)
    mock_landmarker.detect_for_video.return_value = MagicMock(
        hand_landmarks=[left_closed, right_closed]
    )
    res_closed = tracker.process_frame(frame, cfg, timestamp_ms=100)

    left_open = _make_hand_landmarks((0.25, 0.40), tip_distance_factor=1.70)  # grip ~0.94 -> BRAKE
    right_open = _make_hand_landmarks((0.75, 0.70), tip_distance_factor=1.70)
    mock_landmarker.detect_for_video.return_value = MagicMock(
        hand_landmarks=[left_open, right_open]
    )
    res_open = tracker.process_frame(frame, cfg, timestamp_ms=120)

    assert res_closed.raw_steering == pytest.approx(res_open.raw_steering)
    assert res_closed.raw_steering > 0.1
    assert res_closed.grip_state == "GAS"
    assert res_closed.raw_throttle == pytest.approx(1.0)
    assert res_open.grip_state == "BRAKE"
    assert res_open.raw_brake == pytest.approx(1.0)

    # Re-establish GAS + steer right, then drop hands
    mock_landmarker.detect_for_video.return_value = MagicMock(
        hand_landmarks=[left_closed, right_closed]
    )
    tracker.process_frame(frame, cfg, timestamp_ms=140)

    mock_landmarker.detect_for_video.return_value = MagicMock(hand_landmarks=[])
    for step in range(1, 11):
        res_grace = tracker.process_frame(frame, cfg, timestamp_ms=140 + step * 16)
        assert res_grace.failsafe_active is False
        assert res_grace.raw_throttle == pytest.approx(1.0)

    # Frames > 10 engage failsafe and smoothly decay steering & throttle to 0.0
    prev_steer = res_grace.raw_steering
    prev_thr = res_grace.raw_throttle
    for step in range(11, 45):
        res_fs = tracker.process_frame(frame, cfg, timestamp_ms=140 + step * 16)
        assert res_fs.failsafe_active is True
        assert res_fs.raw_steering <= prev_steer
        assert res_fs.raw_throttle <= prev_thr
        prev_steer = res_fs.raw_steering
        prev_thr = res_fs.raw_throttle

    assert res_fs.raw_steering == 0.0
    assert res_fs.raw_throttle == 0.0


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.exists(), reason="hand_landmarker.task not downloaded")
def test_vision_tracker_and_hud_render_synthetic_frame() -> None:
    tracker = VisionTracker(model_path=DEFAULT_MODEL_PATH)
    hud = TelemetryHUD()
    cfg = CalibrationConfig()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    try:
        res = tracker.process_frame(frame, cfg, timestamp_ms=100)
        assert res.hands_detected == 0
        assert res.raw_steering == 0.0
        rendered = hud.render(
            frame_bgr=frame,
            tracking=res,
            steering=0.25,
            throttle=0.6,
            brake=0.0,
            driver_name="LinuxDriver (vgamepad / uinput)",
            fps=60.0,
            latency_ms=4.2,
        )
        assert rendered.shape == frame.shape
    finally:
        tracker.close()
