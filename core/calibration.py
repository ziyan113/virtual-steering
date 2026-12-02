"""3-second startup neutral-pose calibration and JSON persistence."""

from __future__ import annotations

import json
import logging
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("config.json")


@dataclass
class CalibrationConfig:
    """Persistent user calibration, deadzone, and One-Euro filter settings."""

    neutral_angle_deg: float = 0.0
    max_steer_angle_deg: float = 48.0
    deadzone: float = 0.08
    steer_gamma: float = 1.45
    min_cutoff: float = 0.8
    beta: float = 1.2
    d_cutoff: float = 1.0
    grip_closed_ratio: float = 0.85
    grip_open_ratio: float = 1.75
    grip_throttle_full: float = 0.20
    grip_throttle_start: float = 0.35
    grip_brake_start: float = 0.55
    grip_brake_full: float = 0.90
    hands_off_grace_frames: int = 10

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationConfig:
        """Create a ``CalibrationConfig`` from a dictionary, ignoring unknown keys."""
        valid_fields = cls.__dataclass_fields__
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


def save_config(
    config: CalibrationConfig,
    path: str | Path = DEFAULT_CONFIG_PATH,
) -> Path:
    """Save calibration settings to ``config.json``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8")
    logger.info("Saved calibration settings to %s", target)
    return target


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> CalibrationConfig:
    """Load calibration settings from ``config.json`` or return defaults."""
    target = Path(path)
    if not target.exists():
        return CalibrationConfig()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return CalibrationConfig.from_dict(raw)
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        logger.warning("Failed to load %s (%s); using defaults.", target, exc)
    return CalibrationConfig()


class CalibrationSession:
    """3-second startup neutral-pose calibration collector.

    Users hold their hands at a comfortable neutral steering position for
    ``duration_seconds`` (default 3.0s). The median wrist tilt angle is stored
    as ``neutral_angle_deg`` and persisted to ``config.json``.
    """

    def __init__(
        self,
        config: CalibrationConfig | None = None,
        duration_seconds: float = 3.0,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
    ) -> None:
        """Initialize a calibration session.

        Args:
            config: Base configuration to update and persist.
            duration_seconds: Duration of the neutral-pose sampling window.
            config_path: Output JSON path for persisted settings.
        """
        self.config = config if config is not None else CalibrationConfig()
        self.duration_seconds = max(0.5, float(duration_seconds))
        self.config_path = Path(config_path)

        self._samples_deg: list[float] = []
        self._start_time: float | None = None
        self._completed: bool = False

    @property
    def is_completed(self) -> bool:
        """Whether the calibration window has completed."""
        return self._completed

    @property
    def sample_count(self) -> int:
        """Number of valid two-hand angle samples collected so far."""
        return len(self._samples_deg)

    def start(self, now: float | None = None) -> None:
        """Begin (or restart) the 3-second calibration countdown."""
        self._samples_deg.clear()
        self._start_time = time.perf_counter() if now is None else float(now)
        self._completed = False

    def update(
        self,
        raw_angle_deg: float | None,
        now: float | None = None,
    ) -> tuple[bool, float]:
        """Record a sample and check whether calibration has completed.

        Args:
            raw_angle_deg: Observed inter-wrist tilt angle in degrees, or ``None``
                if fewer than two hands are visible.
            now: Optional monotonic timestamp in seconds.

        Returns:
            Tuple ``(completed, remaining_seconds)``.
        """
        ts = time.perf_counter() if now is None else float(now)
        if self._start_time is None:
            self.start(now=ts)
            assert self._start_time is not None

        if self._completed:
            return True, 0.0

        # Wait until both hands are visible before starting the 3-second countdown
        if raw_angle_deg is None:
            if not self._samples_deg:
                self._start_time = ts
                return False, self.duration_seconds
        else:
            self._samples_deg.append(float(raw_angle_deg))

        elapsed = ts - self._start_time
        remaining = max(0.0, self.duration_seconds - elapsed)

        if elapsed >= self.duration_seconds:
            if self._samples_deg:
                # Trim the first 20% settle samples if enough frames were captured
                trim = len(self._samples_deg) // 5 if len(self._samples_deg) >= 10 else 0
                steady = self._samples_deg[trim:]
                self.config.neutral_angle_deg = round(float(statistics.median(steady)), 3)
            save_config(self.config, self.config_path)
            self._completed = True
            return True, 0.0

        return False, remaining
