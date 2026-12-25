"""Adaptive smoothing filter for bounding box coordinates.

Implements the 1-Euro Filter (Casiez, Roussel, & Vogel, CHI 2012).
The 1-Euro filter eliminates high-frequency jitter at low speeds while
dynamically opening up the cutoff frequency at high speeds to avoid
lag during rapid movements or abrupt direction changes.

CRITICAL: Raw tactical measurements remain untainted; this smoothing
is applied for temporal consistency and visual overlay stabilization.
"""

from __future__ import annotations
import math
from typing import Sequence


class _LowPassFilter:
    """First-order low-pass filter."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.prev_raw: float | None = None
        self.prev_filtered: float | None = None

    def filter(self, x: float, alpha: float | None = None) -> float:
        if alpha is not None:
            self.alpha = alpha
        if self.prev_filtered is None:
            s = x
        else:
            s = self.alpha * x + (1.0 - self.alpha) * self.prev_filtered
        self.prev_raw = x
        self.prev_filtered = s
        return s

    def reset(self) -> None:
        self.prev_raw = None
        self.prev_filtered = None


class OneEuroFilter:
    """1-Euro filter for a single scalar value.

    Parameters:
        min_cutoff: Minimum cutoff frequency in Hz (controls low-speed jitter).
        beta: Speed coefficient (controls responsiveness at high speed; higher = less lag).
        d_cutoff: Cutoff frequency for derivative filtering in Hz.
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
    ):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)

        self._x_filter = _LowPassFilter()
        self._dx_filter = _LowPassFilter()
        self._last_time: float | None = None

    @staticmethod
    def _alpha(rate: float, cutoff: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        te = 1.0 / rate if rate > 0 else 0.04
        return 1.0 / (1.0 + tau / te)

    def filter(self, val: float, timestamp: float | None = None) -> float:
        """Filter value `val` at `timestamp` (seconds or frame indices)."""
        if self._last_time is None or timestamp is None:
            # First sample or unit step
            dt = 0.04  # default assuming 25 fps
        else:
            dt = timestamp - self._last_time
            if dt <= 0:
                dt = 0.04

        rate = 1.0 / dt
        self._last_time = timestamp

        # Estimate derivative (speed)
        prev_x = self._x_filter.prev_raw
        if prev_x is None:
            dx = 0.0
        else:
            dx = (val - prev_x) * rate

        # Filter the derivative
        alpha_d = self._alpha(rate, self.d_cutoff)
        edx = self._dx_filter.filter(dx, alpha_d)

        # Dynamic cutoff based on speed
        cutoff = self.min_cutoff + self.beta * abs(edx)

        # Filter the signal
        alpha = self._alpha(rate, cutoff)
        return self._x_filter.filter(val, alpha)

    def reset(self) -> None:
        self._x_filter.reset()
        self._dx_filter.reset()
        self._last_time = None


class BoxSmoothingFilter:
    """Multi-channel 1-Euro filter for bounding boxes [x1, y1, x2, y2]."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.08,
        d_cutoff: float = 1.0,
    ):
        self.filters = [
            OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
            for _ in range(4)
        ]

    def filter_box(
        self,
        bbox: Sequence[float],
        timestamp: float | None = None,
    ) -> list[float]:
        """Apply 1-Euro filter to [x1, y1, x2, y2].

        Returns smoothed [x1, y1, x2, y2] while preserving valid box geometry.
        """
        if len(bbox) != 4:
            raise ValueError(f"Expected 4 coordinates, got {len(bbox)}")

        smoothed = [
            self.filters[i].filter(float(bbox[i]), timestamp)
            for i in range(4)
        ]

        # Enforce valid geometry: x2 > x1 + 1, y2 > y1 + 1
        if smoothed[2] <= smoothed[0] + 1.0:
            smoothed[2] = smoothed[0] + max(1.0, bbox[2] - bbox[0])
        if smoothed[3] <= smoothed[1] + 1.0:
            smoothed[3] = smoothed[1] + max(1.0, bbox[3] - bbox[1])

        return smoothed

    def reset(self) -> None:
        for f in self.filters:
            f.reset()
