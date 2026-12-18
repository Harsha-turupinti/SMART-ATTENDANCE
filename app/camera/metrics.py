"""Camera performance metrics tracking.

Measures capture FPS, consumer reading rate, display rendering rate, frame age,
intervals, and drop counts with thread safety and sliding windows.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Optional

from app.camera.types import CameraMetrics


class _RateTracker:
    """Sliding-window event rate tracker."""

    def __init__(self, window_seconds: float = 2.0) -> None:
        self._window = window_seconds
        self._timestamps: deque[float] = deque()

    def tick(self) -> None:
        now = time.monotonic()
        self._timestamps.append(now)
        cutoff = now - self._window
        while self._timestamps and self._timestamps[0] < cutoff:
            self._timestamps.popleft()

    @property
    def rate(self) -> float:
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0.0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed

    def clear(self) -> None:
        self._timestamps.clear()


class CameraMetricsTracker:
    """Thread-safe collector and calculator for camera metrics.

    Maintains running counters, interval averages, and sliding window rates.
    """

    def __init__(self, window_seconds: float = 2.0) -> None:
        self._lock = threading.Lock()
        self._start_time = time.monotonic()

        self._capture_rate = _RateTracker(window_seconds)
        self._consumer_rate = _RateTracker(window_seconds)
        self._display_rate = _RateTracker(window_seconds)

        self._last_frame_id: int = 0
        self._last_frame_timestamp: Optional[datetime] = None
        self._last_capture_mono: Optional[float] = None

        self._intervals: deque[float] = deque(maxlen=60)
        self._total_captured: int = 0
        self._total_dropped: int = 0
        self._total_failures: int = 0

    def start(self) -> None:
        """Mark start of camera capture."""
        with self._lock:
            self._start_time = time.monotonic()

    def record_capture(self, frame_id: int, timestamp: datetime) -> None:
        """Record a successful frame acquisition."""
        now_mono = time.monotonic()
        with self._lock:
            self._total_captured += 1
            self._last_frame_id = frame_id
            self._last_frame_timestamp = timestamp
            self._capture_rate.tick()

            if self._last_capture_mono is not None:
                interval_ms = (now_mono - self._last_capture_mono) * 1000.0
                if interval_ms > 0:
                    self._intervals.append(interval_ms)
            self._last_capture_mono = now_mono

    def record_consumer_read(self) -> None:
        """Record a consumer reading a frame."""
        with self._lock:
            self._consumer_rate.tick()

    def record_display_render(self) -> None:
        """Record a preview frame render."""
        with self._lock:
            self._display_rate.tick()

    def record_dropped_frames(self, count: int = 1) -> None:
        """Record dropped frames."""
        with self._lock:
            self._total_dropped += count

    def record_read_failure(self) -> None:
        """Record a frame read failure from the camera."""
        with self._lock:
            self._total_failures += 1

    def snapshot(self, current_frame_age_ms: float = 0.0) -> CameraMetrics:
        """Produce an immutable snapshot of current camera performance metrics."""
        with self._lock:
            uptime = max(0.0, time.monotonic() - self._start_time)
            avg_interval = (
                sum(self._intervals) / len(self._intervals)
                if self._intervals
                else 0.0
            )

            return CameraMetrics(
                capture_fps=round(self._capture_rate.rate, 2),
                consumer_fps=round(self._consumer_rate.rate, 2),
                display_fps=round(self._display_rate.rate, 2),
                last_frame_id=self._last_frame_id,
                last_frame_timestamp=self._last_frame_timestamp,
                latest_frame_age_ms=round(current_frame_age_ms, 2),
                total_frames_captured=self._total_captured,
                total_frames_dropped=self._total_dropped,
                total_read_failures=self._total_failures,
                average_capture_interval_ms=round(avg_interval, 2),
                uptime_seconds=round(uptime, 2),
            )

    def reset(self) -> None:
        """Reset all tracked metrics."""
        with self._lock:
            self._start_time = time.monotonic()
            self._capture_rate.clear()
            self._consumer_rate.clear()
            self._display_rate.clear()
            self._last_frame_id = 0
            self._last_frame_timestamp = None
            self._last_capture_mono = None
            self._intervals.clear()
            self._total_captured = 0
            self._total_dropped = 0
            self._total_failures = 0
