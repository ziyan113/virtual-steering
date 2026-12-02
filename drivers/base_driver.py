"""Abstract base class for SteerCV controller output drivers."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseControllerDriver(ABC):
    """Abstract interface for virtual controller output backends.

    All concrete drivers expose normalized analog controls for steering,
    throttle, and brake, and implement deterministic cleanup via ``close()``.
    """

    @staticmethod
    def clamp_steering(angle: float) -> float:
        """Clamp steering input to the valid range ``[-1.0, 1.0]``."""
        return max(-1.0, min(1.0, float(angle)))

    @staticmethod
    def clamp_unit(val: float) -> float:
        """Clamp throttle or brake input to the valid range ``[0.0, 1.0]``."""
        return max(0.0, min(1.0, float(val)))

    @property
    def driver_name(self) -> str:
        """Human-readable name of the active driver for HUD telemetry."""
        return self.__class__.__name__

    @abstractmethod
    def set_steering(self, angle: float) -> None:
        """Set virtual steering axis in ``[-1.0, 1.0]`` (-1 left, +1 right)."""

    @abstractmethod
    def set_throttle(self, val: float) -> None:
        """Set virtual throttle trigger in ``[0.0, 1.0]``."""

    @abstractmethod
    def set_brake(self, val: float) -> None:
        """Set virtual brake trigger in ``[0.0, 1.0]``."""

    @abstractmethod
    def close(self) -> None:
        """Reset controller inputs to neutral and release system resources."""

    def __enter__(self) -> BaseControllerDriver:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()
