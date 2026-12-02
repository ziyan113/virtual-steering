"""Computer-vision dual-hand tracking and steering/pedal geometry."""

from __future__ import annotations

import logging
import math
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from core.calibration import CalibrationConfig

logger = logging.getLogger(__name__)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path("models/hand_landmarker.task")

# Canonical MediaPipe 21-point hand landmark indices
WRIST_IDX = 0
MIDDLE_MCP_IDX = 9
FINGERTIP_INDICES = (8, 12, 16, 20)

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = tuple(
    (conn.start, conn.end) for conn in vision.HandLandmarksConnections.HAND_CONNECTIONS
)


@dataclass
class TrackedHand:
    """Extracted geometric features for a single detected hand."""

    side: str
    landmarks: list[tuple[float, float, float]]
    wrist: tuple[float, float]
    raw_grip_ratio: float
    grip_ratio: float


@dataclass
class HandTrackingResult:
    """Frame-level tracking output consumed by filters, HUD, and drivers."""

    hands_detected: int = 0
    left_hand: TrackedHand | None = None
    right_hand: TrackedHand | None = None
    raw_angle_deg: float | None = None
    raw_steering: float = 0.0
    avg_grip: float | None = None
    raw_throttle: float = 0.0
    raw_brake: float = 0.0
    grip_state: str = "COAST"
    failsafe_active: bool = False
    hand_landmarks: list[list[tuple[float, float, float]]] = field(default_factory=list)


def ensure_hand_landmarker_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Return path to ``hand_landmarker.task``, downloading it if absent."""
    target = Path(model_path)
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading MediaPipe HandLandmarker model to %s...", target)
    urllib.request.urlretrieve(MODEL_URL, target)
    return target


class VisionTracker:
    """Two-hand MediaPipe HandLandmarker processor for virtual wheel steering."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        min_detection_confidence: float = 0.55,
        min_presence_confidence: float = 0.55,
        min_tracking_confidence: float = 0.55,
        landmarker: Any | None = None,
    ) -> None:
        """Initialize MediaPipe HandLandmarker in ``VIDEO`` mode for 2 hands.

        Args:
            model_path: Path to ``hand_landmarker.task`` bundle.
            min_detection_confidence: Minimum detection confidence threshold.
            min_presence_confidence: Minimum presence confidence threshold.
            min_tracking_confidence: Minimum tracking confidence threshold.
            landmarker: Optional pre-built landmarker instance (for testing).
        """
        self._last_timestamp_ms = -1
        self._missing_hands_frames = 0
        self._last_raw_steering = 0.0
        self._last_raw_throttle = 0.0
        self._last_raw_brake = 0.0
        self._last_grip_state = "COAST"
        if landmarker is not None:
            self._landmarker = landmarker
            return

        resolved_model = ensure_hand_landmarker_model(model_path)
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(resolved_model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    @staticmethod
    def _dist2d(a: Sequence[float], b: Sequence[float]) -> float:
        return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))

    @classmethod
    def palm_scale(cls, landmarks: Sequence[Sequence[float]]) -> float:
        """Scale-invariant palm reference distance (wrist ``0`` to middle MCP ``9``)."""
        return max(1e-4, cls._dist2d(landmarks[WRIST_IDX], landmarks[MIDDLE_MCP_IDX]))

    @classmethod
    def compute_raw_grip_ratio(cls, landmarks: Sequence[Sequence[float]]) -> float:
        """Mean wrist-to-fingertip distance ``(8, 12, 16, 20)`` normalized by palm size."""
        scale = cls.palm_scale(landmarks)
        wrist = landmarks[WRIST_IDX]
        avg_tip_dist = sum(cls._dist2d(landmarks[i], wrist) for i in FINGERTIP_INDICES) / len(
            FINGERTIP_INDICES
        )
        return avg_tip_dist / scale

    @staticmethod
    def normalize_grip_ratio(
        raw_ratio: float,
        closed_ratio: float = 0.85,
        open_ratio: float = 1.75,
    ) -> float:
        """Normalize raw grip ratio into ``[0.0, 1.0]`` (0=closed fist, 1=wide open)."""
        span = max(1e-4, float(open_ratio) - float(closed_ratio))
        normalized = (float(raw_ratio) - float(closed_ratio)) / span
        return max(0.0, min(1.0, normalized))

    @classmethod
    def compute_grip_ratio(
        cls,
        landmarks: Sequence[Sequence[float]],
        closed_ratio: float = 0.85,
        open_ratio: float = 1.75,
    ) -> float:
        """Compute clamped scale-invariant grip openness in ``[0.0, 1.0]``."""
        return cls.normalize_grip_ratio(
            cls.compute_raw_grip_ratio(landmarks),
            closed_ratio=closed_ratio,
            open_ratio=open_ratio,
        )

    @staticmethod
    def compute_steering_angle_deg(
        left_wrist: tuple[float, float],
        right_wrist: tuple[float, float],
    ) -> float:
        """Compute inter-wrist tilt angle in degrees via ``atan2(dy, dx)``.

        Strictly uses wrist landmarks (index ``0``) so opening or closing fingers
        to brake or accelerate does not disturb steering.
        """
        dx = float(right_wrist[0]) - float(left_wrist[0])
        dy = float(right_wrist[1]) - float(left_wrist[1])
        if abs(dx) < 1e-5 and abs(dy) < 1e-5:
            return 0.0
        return math.degrees(math.atan2(dy, dx))

    @staticmethod
    def normalize_steering(
        angle_deg: float,
        neutral_angle_deg: float = 0.0,
        max_steer_angle_deg: float = 60.0,
        deadzone: float = 0.10,
        gamma: float = 1.0,
    ) -> float:
        """Normalize raw wrist angle to ``[-1.0, 1.0]`` with deadzone and gamma curve."""
        rel = float(angle_deg) - float(neutral_angle_deg)
        rel = (rel + 180.0) % 360.0 - 180.0
        max_deg = max(5.0, float(max_steer_angle_deg))
        unit = max(-1.0, min(1.0, rel / max_deg))

        dz = max(0.0, min(0.5, float(deadzone)))
        if abs(unit) <= dz:
            return 0.0
        scaled = (abs(unit) - dz) / (1.0 - dz)
        curved = scaled ** max(1.0, float(gamma))
        return math.copysign(curved, unit)

    @staticmethod
    def map_grip_to_pedals(
        avg_grip: float,
        throttle_full: float = 0.20,
        throttle_start: float = 0.35,
        brake_start: float = 0.55,
        brake_full: float = 0.90,
    ) -> tuple[float, float, str]:
        """Map ``avg_grip`` in ``[0.0, 1.0]`` to ``(throttle, brake, state)``.

        - ``avg_grip <= 0.35``: Throttle proportional from ``0.0`` to ``1.0``
          (reaching ``1.0`` at ``<= 0.20``), ``brake = 0.0``, state ``"GAS"``.
        - ``0.35 < avg_grip < 0.55``: Coast deadzone (both ``0.0``), state ``"COAST"``.
        - ``avg_grip >= 0.55``: Brake proportional from ``0.0`` to ``1.0``
          (reaching ``1.0`` at ``>= 0.90``), ``throttle = 0.0``, state ``"BRAKE"``.
        """
        grip = max(0.0, min(1.0, float(avg_grip)))

        if grip <= throttle_start:
            span = max(1e-4, float(throttle_start) - float(throttle_full))
            throttle = max(0.0, min(1.0, (float(throttle_start) - grip) / span))
            state = "GAS" if throttle > 0.0 else "COAST"
            return throttle, 0.0, state

        if grip >= brake_start:
            span = max(1e-4, float(brake_full) - float(brake_start))
            brake = max(0.0, min(1.0, (grip - float(brake_start)) / span))
            state = "BRAKE" if brake > 0.0 else "COAST"
            return 0.0, brake, state

        return 0.0, 0.0, "COAST"

    def _build_tracked_hand(
        self,
        side: str,
        raw_landmarks: Sequence[Any],
        config: CalibrationConfig,
    ) -> TrackedHand:
        pts = [(float(lm.x), float(lm.y), float(lm.z)) for lm in raw_landmarks]
        wrist = (pts[WRIST_IDX][0], pts[WRIST_IDX][1])
        raw_grip = self.compute_raw_grip_ratio(pts)
        grip_ratio = self.normalize_grip_ratio(
            raw_grip,
            closed_ratio=config.grip_closed_ratio,
            open_ratio=config.grip_open_ratio,
        )
        return TrackedHand(
            side=side,
            landmarks=pts,
            wrist=wrist,
            raw_grip_ratio=raw_grip,
            grip_ratio=grip_ratio,
        )

    @staticmethod
    def _decay_toward_zero(value: float, factor: float = 0.80, eps: float = 0.005) -> float:
        decayed = value * factor
        return 0.0 if abs(decayed) < eps else decayed

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        config: CalibrationConfig,
        timestamp_ms: int | None = None,
    ) -> HandTrackingResult:
        """Run MediaPipe HandLandmarker on a mirrored BGR frame and extract controls."""
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts_ms = int(time.perf_counter() * 1000.0) if timestamp_ms is None else int(timestamp_ms)
        if ts_ms <= self._last_timestamp_ms:
            ts_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts_ms

        detection = self._landmarker.detect_for_video(mp_image, ts_ms)
        detected_lists = getattr(detection, "hand_landmarks", None) or []

        sorted_hands = sorted(detected_lists, key=lambda lms: float(lms[WRIST_IDX].x))
        all_pts = [[(float(lm.x), float(lm.y), float(lm.z)) for lm in lms] for lms in sorted_hands]

        if len(sorted_hands) >= 2:
            self._missing_hands_frames = 0
            left_hand = self._build_tracked_hand("left", sorted_hands[0], config)
            right_hand = self._build_tracked_hand("right", sorted_hands[-1], config)
            raw_angle_deg = self.compute_steering_angle_deg(left_hand.wrist, right_hand.wrist)
            raw_steering = self.normalize_steering(
                raw_angle_deg,
                neutral_angle_deg=config.neutral_angle_deg,
                max_steer_angle_deg=config.max_steer_angle_deg,
                deadzone=config.deadzone,
                gamma=config.steer_gamma,
            )
            avg_grip = 0.5 * (left_hand.grip_ratio + right_hand.grip_ratio)
            raw_throttle, raw_brake, grip_state = self.map_grip_to_pedals(
                avg_grip,
                throttle_full=config.grip_throttle_full,
                throttle_start=config.grip_throttle_start,
                brake_start=config.grip_brake_start,
                brake_full=config.grip_brake_full,
            )
            self._last_raw_steering = raw_steering
            self._last_raw_throttle = raw_throttle
            self._last_raw_brake = raw_brake
            self._last_grip_state = grip_state

            return HandTrackingResult(
                hands_detected=len(sorted_hands),
                left_hand=left_hand,
                right_hand=right_hand,
                raw_angle_deg=raw_angle_deg,
                raw_steering=raw_steering,
                avg_grip=avg_grip,
                raw_throttle=raw_throttle,
                raw_brake=raw_brake,
                grip_state=grip_state,
                failsafe_active=False,
                hand_landmarks=all_pts,
            )

        # Fewer than 2 hands visible: apply grace window, then decay safely to neutral
        self._missing_hands_frames += 1
        left_hand = None
        right_hand = None
        avg_grip_partial: float | None = None
        if len(sorted_hands) == 1:
            single = sorted_hands[0]
            side = "left" if float(single[WRIST_IDX].x) < 0.5 else "right"
            tracked = self._build_tracked_hand(side, single, config)
            avg_grip_partial = tracked.grip_ratio
            if side == "left":
                left_hand = tracked
            else:
                right_hand = tracked

        failsafe_active = self._missing_hands_frames > config.hands_off_grace_frames
        if failsafe_active:
            self._last_raw_steering = self._decay_toward_zero(self._last_raw_steering)
            self._last_raw_throttle = self._decay_toward_zero(self._last_raw_throttle)
            self._last_raw_brake = 0.0
            self._last_grip_state = "COAST"
        grip_state = self._last_grip_state

        return HandTrackingResult(
            hands_detected=len(sorted_hands),
            left_hand=left_hand,
            right_hand=right_hand,
            raw_angle_deg=None,
            raw_steering=self._last_raw_steering,
            avg_grip=avg_grip_partial,
            raw_throttle=self._last_raw_throttle,
            raw_brake=self._last_raw_brake,
            grip_state=grip_state,
            failsafe_active=failsafe_active,
            hand_landmarks=all_pts,
        )

    def close(self) -> None:
        """Release MediaPipe HandLandmarker native resources."""
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
