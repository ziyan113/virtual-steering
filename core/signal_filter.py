"""Mathematical One-Euro Filter for low-latency webcam jitter removal."""

from __future__ import annotations

import math
import time


class OneEuroFilter:
    """Adaptive speed-dependent low-pass filter (Casiez et al., CHI 2012).

    At low angular velocities (holding the virtual wheel steady), the cutoff
    frequency drops toward ``min_cutoff`` to suppress webcam landmark jitter.
    During rapid turns, the cutoff scales linearly with ``beta * |dx/dt|``,
    eliminating phase lag without sacrificing smoothness.
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 1.5,
        d_cutoff: float = 1.0,
    ) -> None:
        """Initialize One-Euro Filter parameters.

        Args:
            min_cutoff: Minimum cutoff frequency in Hz (controls idle jitter).
            beta: Speed coefficient (controls lag reduction during fast motion).
            d_cutoff: Fixed cutoff frequency in Hz for derivative estimation.
        """
        if min_cutoff <= 0.0:
            raise ValueError("min_cutoff must be strictly positive.")
        if beta < 0.0:
            raise ValueError("beta must be non-negative.")
        if d_cutoff <= 0.0:
            raise ValueError("d_cutoff must be strictly positive.")

        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)

        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None
        self._last_cutoff: float = self.min_cutoff
        self._last_velocity: float = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        """Compute exponential smoothing factor ``alpha`` for cutoff and ``dt``."""
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    @property
    def last_cutoff(self) -> float:
        """Most recent adaptive cutoff frequency in Hz."""
        return self._last_cutoff

    @property
    def last_velocity(self) -> float:
        """Most recent filtered signal derivative (units per second)."""
        return self._last_velocity

    def reset(self) -> None:
        """Clear filter history so the next sample initializes cleanly."""
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None
        self._last_cutoff = self.min_cutoff
        self._last_velocity = 0.0

    def filter(self, value: float, timestamp: float | None = None) -> float:
        """Filter a scalar signal sample at ``timestamp`` (seconds).

        Args:
            value: Raw noisy input measurement.
            timestamp: Monotonic timestamp in seconds; defaults to ``time.perf_counter()``.

        Returns:
            Smoothed output value.
        """
        x = float(value)
        now = time.perf_counter() if timestamp is None else float(timestamp)

        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = now
            self._last_cutoff = self.min_cutoff
            self._last_velocity = 0.0
            return x

        dt = now - self._t_prev
        if dt <= 1e-6:
            return self._x_prev

        dx = (x - self._x_prev) / dt
        alpha_d = self._alpha(self.d_cutoff, dt)
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        alpha = self._alpha(cutoff, dt)
        x_hat = alpha * x + (1.0 - alpha) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = now
        self._last_cutoff = cutoff
        self._last_velocity = dx_hat
        return x_hat
