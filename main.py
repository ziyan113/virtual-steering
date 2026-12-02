"""SteerCV main application entrypoint."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2

from benchmarks.plot_filter import DEFAULT_CSV_PATH, FilterBenchmarkLogger
from core.calibration import CalibrationSession, DEFAULT_CONFIG_PATH, load_config
from core.signal_filter import OneEuroFilter
from core.vision_tracker import VisionTracker
from drivers.driver_factory import create_driver
from ui.hud import TelemetryHUD

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("steercv")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse SteerCV command-line options."""
    parser = argparse.ArgumentParser(
        prog="steercv",
        description="Turn webcam dual-hand movements into smooth analog racing controller inputs.",
    )
    parser.add_argument("--camera", type=int, default=0, help="OpenCV webcam device index.")
    parser.add_argument("--width", type=int, default=960, help="Capture width in pixels.")
    parser.add_argument("--height", type=int, default=540, help="Capture height in pixels.")
    parser.add_argument(
        "--websocket-only",
        action="store_true",
        help="Force WebSocketDriver (ws://localhost:8765) instead of native OS driver.",
    )
    parser.add_argument(
        "--keyboard",
        action="store_true",
        help="Emit PWM virtual keyboard key presses (for CrazyGames / keyboard-only games).",
    )
    parser.add_argument(
        "--key-scheme",
        choices=("arrows", "wasd"),
        default="arrows",
        help="Key layout used with --keyboard (default: arrows).",
    )
    parser.add_argument("--ws-host", type=str, default="localhost", help="WebSocket bind host.")
    parser.add_argument("--ws-port", type=int, default=8765, help="WebSocket bind port.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to calibration config.json.",
    )
    parser.add_argument(
        "--recalibrate",
        action="store_true",
        help="Run the 3-second startup neutral-pose calibration even if config.json exists.",
    )
    parser.add_argument(
        "--max-angle",
        type=float,
        default=None,
        help="Degrees of wrist tilt for full steering lock (higher = calmer, default: 60).",
    )
    parser.add_argument(
        "--deadzone",
        type=float,
        default=None,
        help="Center steering deadzone fraction [0.0..0.4] (default: 0.10).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Non-linear steering curve exponent (>=1.0; higher = gentler center, default: 1.65).",
    )
    parser.add_argument(
        "--log-benchmark",
        action="store_true",
        help="Record raw vs. One-Euro filtered steering telemetry to CSV.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening an OpenCV preview window.",
    )
    return parser.parse_args(argv)


def run_app(args: argparse.Namespace) -> int:
    """Execute the SteerCV capture -> vision -> filter -> driver loop."""
    config_path = Path(args.config)
    config = load_config(config_path)
    if args.max_angle is not None:
        config.max_steer_angle_deg = max(15.0, float(args.max_angle))
    if args.deadzone is not None:
        config.deadzone = max(0.0, min(0.45, float(args.deadzone)))
    if args.gamma is not None:
        config.steer_gamma = max(1.0, float(args.gamma))

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        logger.error("Unable to open webcam index %d.", args.camera)
        return 1

    driver = create_driver(
        prefer_websocket=args.websocket_only,
        prefer_keyboard=args.keyboard,
        key_scheme=args.key_scheme,
        ws_host=args.ws_host,
        ws_port=args.ws_port,
    )
    tracker = VisionTracker()
    hud = TelemetryHUD()

    steer_filter = OneEuroFilter(
        min_cutoff=config.min_cutoff, beta=config.beta, d_cutoff=config.d_cutoff
    )
    throttle_filter = OneEuroFilter(min_cutoff=1.5, beta=0.25, d_cutoff=1.0)
    brake_filter = OneEuroFilter(min_cutoff=1.5, beta=0.25, d_cutoff=1.0)

    calibrator: CalibrationSession | None = None
    if args.recalibrate or not config_path.exists():
        calibrator = CalibrationSession(
            config=config, duration_seconds=3.0, config_path=config_path
        )
        calibrator.start()
        logger.info(
            "Startup calibration active: hold both hands level on the virtual wheel for 3.0s..."
        )

    bench_logger: FilterBenchmarkLogger | None = (
        FilterBenchmarkLogger(DEFAULT_CSV_PATH) if args.log_benchmark else None
    )

    prev_frame_t = time.perf_counter()
    fps = 0.0
    t0 = prev_frame_t

    logger.info("SteerCV started using %s", driver.driver_name)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                logger.warning("Webcam frame read failed; exiting loop.")
                break

            frame_start = time.perf_counter()
            # Mirror horizontally so left/right matches intuitive steering motion
            frame = cv2.flip(frame, 1)

            tracking = tracker.process_frame(frame, config)

            cal_remaining = 0.0
            if calibrator is not None and not calibrator.is_completed:
                completed, cal_remaining = calibrator.update(
                    tracking.raw_angle_deg, now=frame_start
                )
                if completed:
                    logger.info(
                        "Calibration complete: neutral_angle_deg=%.2f deg",
                        config.neutral_angle_deg,
                    )

            steer = steer_filter.filter(tracking.raw_steering, timestamp=frame_start)
            throttle = throttle_filter.filter(tracking.raw_throttle, timestamp=frame_start)
            brake = brake_filter.filter(tracking.raw_brake, timestamp=frame_start)

            # Hold outputs neutral while startup calibration is still in progress
            if cal_remaining > 0.0:
                driver.set_steering(0.0)
                driver.set_throttle(0.0)
                driver.set_brake(0.0)
            else:
                driver.set_steering(steer)
                driver.set_throttle(throttle)
                driver.set_brake(brake)

            if bench_logger is not None:
                bench_logger.log(
                    timestamp_s=frame_start - t0,
                    raw_angle=tracking.raw_steering,
                    filtered_angle=steer,
                    velocity=abs(steer_filter.last_velocity),
                    cutoff_hz=steer_filter.last_cutoff,
                )

            now = time.perf_counter()
            dt = max(1e-6, now - prev_frame_t)
            inst_fps = 1.0 / dt
            fps = inst_fps if fps == 0.0 else (0.9 * fps + 0.1 * inst_fps)
            prev_frame_t = now
            latency_ms = (now - frame_start) * 1000.0

            if not args.headless:
                rendered = hud.render(
                    frame_bgr=frame,
                    tracking=tracking,
                    steering=steer,
                    throttle=throttle,
                    brake=brake,
                    driver_name=driver.driver_name,
                    fps=fps,
                    latency_ms=latency_ms,
                    calibration_remaining=cal_remaining,
                )
                cv2.imshow("SteerCV - Virtual Steering Wheel", rendered)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    calibrator = CalibrationSession(
                        config=config, duration_seconds=3.0, config_path=config_path
                    )
                    calibrator.start()
                    steer_filter.reset()
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        if bench_logger is not None:
            bench_logger.close()
        tracker.close()
        driver.close()
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


def main() -> None:
    """CLI entrypoint."""
    sys.exit(run_app(parse_args()))


if __name__ == "__main__":
    main()
