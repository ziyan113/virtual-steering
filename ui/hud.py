"""OpenCV HUD overlay showing hand skeletons, virtual wheel, driver, FPS, and latency."""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from core.vision_tracker import HAND_CONNECTIONS, HandTrackingResult


class TelemetryHUD:
    """Renders real-time steering wheel graphics and telemetry onto the camera frame."""

    def __init__(self, max_visual_lock_deg: float = 120.0) -> None:
        """Initialize HUD rendering parameters.

        Args:
            max_visual_lock_deg: Visual rotation in degrees at full steering lock.
        """
        self.max_visual_lock_deg = float(max_visual_lock_deg)

    @staticmethod
    def _draw_hand_skeleton(
        frame: np.ndarray,
        landmarks: Sequence[tuple[float, float, float]],
        color: tuple[int, int, int],
    ) -> None:
        h, w = frame.shape[:2]
        px_pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in landmarks]
        for start_idx, end_idx in HAND_CONNECTIONS:
            if start_idx < len(px_pts) and end_idx < len(px_pts):
                cv2.line(frame, px_pts[start_idx], px_pts[end_idx], color, 2, cv2.LINE_AA)
        for idx, pt in enumerate(px_pts):
            radius = 5 if idx in (0, 4, 8) else 3
            dot_color = (255, 255, 255) if idx in (0, 4, 8) else color
            cv2.circle(frame, pt, radius, dot_color, -1, cv2.LINE_AA)

    def _draw_steering_wheel(
        self,
        frame: np.ndarray,
        center: tuple[int, int],
        radius: int,
        steering: float,
    ) -> None:
        cx, cy = center
        angle_rad = math.radians(steering * self.max_visual_lock_deg)

        cv2.circle(frame, (cx, cy), radius, (45, 50, 58), 14, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), radius, (215, 225, 235), 2, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), int(radius * 0.24), (35, 40, 46), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), int(radius * 0.24), (0, 210, 255), 2, cv2.LINE_AA)

        for base_deg in (0.0, 120.0, 240.0):
            spoke_rad = math.radians(base_deg) + angle_rad - math.pi / 2.0
            inner_pt = (
                int(cx + math.cos(spoke_rad) * radius * 0.24),
                int(cy + math.sin(spoke_rad) * radius * 0.24),
            )
            outer_pt = (
                int(cx + math.cos(spoke_rad) * (radius - 6)),
                int(cy + math.sin(spoke_rad) * (radius - 6)),
            )
            if base_deg == 0.0:
                stripe_inner = (
                    int(cx + math.cos(spoke_rad) * (radius - 13)),
                    int(cy + math.sin(spoke_rad) * (radius - 13)),
                )
                stripe_outer = (
                    int(cx + math.cos(spoke_rad) * (radius + 3)),
                    int(cy + math.sin(spoke_rad) * (radius + 3)),
                )
                cv2.line(frame, stripe_inner, stripe_outer, (0, 195, 255), 6, cv2.LINE_AA)
            else:
                cv2.line(frame, inner_pt, outer_pt, (175, 185, 195), 7, cv2.LINE_AA)

        for side_rad in (angle_rad, angle_rad + math.pi):
            p1 = (
                int(cx + math.cos(side_rad) * radius * 0.24),
                int(cy + math.sin(side_rad) * radius * 0.24),
            )
            p2 = (
                int(cx + math.cos(side_rad) * (radius - 6)),
                int(cy + math.sin(side_rad) * (radius - 6)),
            )
            cv2.line(frame, p1, p2, (195, 205, 215), 7, cv2.LINE_AA)

    @staticmethod
    def _draw_dual_pedal_bars(
        frame: np.ndarray,
        origin: tuple[int, int],
        bar_size: tuple[int, int],
        throttle: float,
        brake: float,
    ) -> None:
        """Draw a dual green (Throttle) / red (Brake) vertical bar pair."""
        x, y = origin
        bw, bh = bar_size
        gap = 8

        for idx, (val, label, fill_color) in enumerate(
            (
                (brake, "BRK", (60, 70, 235)),
                (throttle, "THR", (70, 220, 90)),
            )
        ):
            bx = x + idx * (bw + gap)
            cv2.rectangle(frame, (bx, y), (bx + bw, y + bh), (35, 38, 44), -1)
            cv2.rectangle(frame, (bx, y), (bx + bw, y + bh), (140, 150, 160), 1)
            fill_h = int(max(0.0, min(1.0, val)) * bh)
            if fill_h > 0:
                cv2.rectangle(
                    frame, (bx + 2, y + bh - fill_h), (bx + bw - 2, y + bh - 1), fill_color, -1
                )
            cv2.putText(
                frame,
                label,
                (bx - 2, y + bh + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (230, 235, 240),
                1,
                cv2.LINE_AA,
            )

    @staticmethod
    def _draw_grip_gauge(
        frame: np.ndarray,
        origin: tuple[int, int],
        size: tuple[int, int],
        avg_grip: float | None,
        grip_state: str,
    ) -> None:
        """Draw horizontal Grip % bar with GAS / COAST / BRAKE zones and active marker."""
        x, y = origin
        gw, gh = size

        # Zone segments: [0.00, 0.35] GAS (green), (0.35, 0.55) COAST (amber), [0.55, 1.00] BRAKE (red)
        gas_x = x + int(0.35 * gw)
        coast_x = x + int(0.55 * gw)
        cv2.rectangle(frame, (x, y), (gas_x, y + gh), (35, 95, 45), -1)
        cv2.rectangle(frame, (gas_x, y), (coast_x, y + gh), (65, 65, 72), -1)
        cv2.rectangle(frame, (coast_x, y), (x + gw, y + gh), (40, 45, 110), -1)
        cv2.rectangle(frame, (x, y), (x + gw, y + gh), (150, 160, 175), 1)

        if avg_grip is not None:
            clamped = max(0.0, min(1.0, avg_grip))
            mx = x + int(clamped * gw)
            cv2.line(frame, (mx, y - 3), (mx, y + gh + 3), (255, 255, 255), 3, cv2.LINE_AA)
            grip_label = f"Grip: {clamped * 100.0:4.0f}%"
        else:
            grip_label = "Grip:  --%"

        state_colors = {
            "GAS": (70, 230, 100),
            "COAST": (220, 210, 120),
            "BRAKE": (70, 80, 245),
        }
        badge_color = state_colors.get(grip_state, (200, 200, 200))

        cv2.putText(
            frame,
            grip_label,
            (x, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (235, 240, 245),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            grip_state,
            (x + gw - 58, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            badge_color,
            2,
            cv2.LINE_AA,
        )

    def render(
        self,
        frame_bgr: np.ndarray,
        tracking: HandTrackingResult,
        steering: float,
        throttle: float,
        brake: float,
        driver_name: str,
        fps: float,
        latency_ms: float,
        calibration_remaining: float = 0.0,
    ) -> np.ndarray:
        """Draw skeletons, virtual steering wheel, dual throttle/brake bars, Grip %, and state."""
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        for idx, lms in enumerate(tracking.hand_landmarks):
            color = (255, 190, 50) if idx == 0 else (80, 240, 140)
            self._draw_hand_skeleton(canvas, lms, color)

        if tracking.left_hand is not None and tracking.right_hand is not None:
            lw = (int(tracking.left_hand.wrist[0] * w), int(tracking.left_hand.wrist[1] * h))
            rw = (int(tracking.right_hand.wrist[0] * w), int(tracking.right_hand.wrist[1] * h))
            cv2.line(canvas, lw, rw, (0, 215, 255), 3, cv2.LINE_AA)

        overlay = canvas.copy()
        panel_w = min(w - 12, 540)
        cv2.rectangle(overlay, (12, 12), (panel_w, 134), (18, 22, 28), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)

        cv2.putText(
            canvas,
            f"SteerCV  |  Driver: {driver_name}",
            (24, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )
        grip_pct_str = (
            f"{tracking.avg_grip * 100.0:3.0f}%" if tracking.avg_grip is not None else "--%"
        )
        cv2.putText(
            canvas,
            f"FPS: {fps:5.1f}   Lat: {latency_ms:5.2f} ms   Hands: {tracking.hands_detected}/2   Grip: {grip_pct_str}",
            (24, 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (235, 240, 245),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Steer: {steering:+.2f}   Thr: {throttle:4.2f}   Brk: {brake:4.2f}   State: {tracking.grip_state}",
            (24, 94),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (185, 205, 220),
            1,
            cv2.LINE_AA,
        )
        status_hint = (
            "FAILSAFE: <2 hands detected (>10 frames) - decaying to neutral"
            if tracking.failsafe_active
            else "[R] Recalibrate   [Q / Esc] Quit"
        )
        hint_color = (60, 175, 255) if tracking.failsafe_active else (145, 165, 185)
        cv2.putText(
            canvas,
            status_hint,
            (24, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            hint_color,
            1,
            cv2.LINE_AA,
        )

        wheel_radius = max(48, min(70, h // 8))
        wheel_center = (w // 2, h - wheel_radius - 36)
        self._draw_steering_wheel(canvas, wheel_center, wheel_radius, steering)

        bar_h = wheel_radius * 2 - 14
        bar_y = wheel_center[1] - wheel_radius + 7
        self._draw_dual_pedal_bars(
            canvas,
            (wheel_center[0] + wheel_radius + 26, bar_y),
            (22, bar_h),
            throttle=throttle,
            brake=brake,
        )
        self._draw_grip_gauge(
            canvas,
            (wheel_center[0] - wheel_radius - 190, wheel_center[1] - 6),
            (164, 14),
            avg_grip=tracking.avg_grip,
            grip_state=tracking.grip_state,
        )

        if calibration_remaining > 0.0:
            banner_w = min(w - 40, 560)
            bx1 = (w - banner_w) // 2
            by1 = h // 2 - 42
            cv2.rectangle(canvas, (bx1, by1), (bx1 + banner_w, by1 + 84), (20, 30, 50), -1)
            cv2.rectangle(canvas, (bx1, by1), (bx1 + banner_w, by1 + 84), (0, 210, 255), 2)
            banner_title = (
                "SHOW BOTH HANDS TO CALIBRATE"
                if tracking.hands_detected < 2 and calibration_remaining >= 2.95
                else f"HOLD NEUTRAL STEERING POSE: {calibration_remaining:.1f}s"
            )
            cv2.putText(
                canvas,
                banner_title,
                (bx1 + 26, by1 + 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.66,
                (0, 230, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                "Hold both hands level facing each other on the wheel",
                (bx1 + 34, by1 + 66),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (230, 235, 240),
                1,
                cv2.LINE_AA,
            )

        return canvas
