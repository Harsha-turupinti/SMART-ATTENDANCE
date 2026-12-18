"""Tracking performance metrics tracker.

Tracks real-time update throughput, latency distribution, and track state distributions
for the multi-object tracking subsystem.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Optional

logger = logging.getLogger(__name__)

_WINDOW_SIZE = 60


class TrackingMetrics:
    """Immutable snapshot of tracking subsystem performance metrics."""

    __slots__ = (
        "tracking_fps",
        "avg_update_ms",
        "p95_update_ms",
        "total_frames_tracked",
        "active_tracks",
        "confirmed_tracks",
        "tentative_tracks",
        "lost_tracks",
        "total_tracks_created",
        "uptime_seconds",
    )

    def __init__(
        self,
        tracking_fps: float,
        avg_update_ms: float,
        p95_update_ms: float,
        total_frames_tracked: int,
        active_tracks: int,
        confirmed_tracks: int,
        tentative_tracks: int,
        lost_tracks: int,
        total_tracks_created: int,
        uptime_seconds: float,
    ) -> None:
        self.tracking_fps = tracking_fps
        self.avg_update_ms = avg_update_ms
        self.p95_update_ms = p95_update_ms
        self.total_frames_tracked = total_frames_tracked
        self.active_tracks = active_tracks
        self.confirmed_tracks = confirmed_tracks
        self.tentative_tracks = tentative_tracks
        self.lost_tracks = lost_tracks
        self.total_tracks_created = total_tracks_created
        self.uptime_seconds = uptime_seconds

    def __repr__(self) -> str:
        return (
            f"TrackingMetrics("
            f"fps={self.tracking_fps:.1f}, "
            f"avg_ms={self.avg_update_ms:.2f}, "
            f"p95_ms={self.p95_update_ms:.2f}, "
            f"active={self.active_tracks}, "
            f"confirmed={self.confirmed_tracks}, "
            f"tentative={self.tentative_tracks}, "
            f"lost={self.lost_tracks})"
        )


class TrackingMetricsTracker:
    """Thread-safe sliding-window metrics tracker for the tracking subsystem."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._update_times: deque[tuple[float, float]] = deque(maxlen=_WINDOW_SIZE)

        self._total_frames_tracked: int = 0
        self._active_tracks: int = 0
        self._confirmed_tracks: int = 0
        self._tentative_tracks: int = 0
        self._lost_tracks: int = 0
        self._total_tracks_created: int = 0

        self._start_time: Optional[float] = None

    def start(self) -> None:
        """Start or restart the metrics recording period."""
        with self._lock:
            self._start_time = time.monotonic()

    def reset(self) -> None:
        """Reset all metric counters."""
        with self._lock:
            self._update_times.clear()
            self._total_frames_tracked = 0
            self._active_tracks = 0
            self._confirmed_tracks = 0
            self._tentative_tracks = 0
            self._lost_tracks = 0
            self._total_tracks_created = 0
            self._start_time = time.monotonic()

    def record_update(
        self,
        update_ms: float,
        active_count: int,
        confirmed_count: int,
        tentative_count: int,
        lost_count: int,
        new_tracks_count: int = 0,
    ) -> None:
        """Record a completed tracking update cycle."""
        with self._lock:
            now = time.monotonic()
            self._update_times.append((now, update_ms))
            self._total_frames_tracked += 1
            self._active_tracks = active_count
            self._confirmed_tracks = confirmed_count
            self._tentative_count = tentative_count
            self._lost_count = lost_count
            self._total_tracks_created += new_tracks_count

    def snapshot(self) -> TrackingMetrics:
        """Produce an immutable snapshot of current metrics."""
        with self._lock:
            now = time.monotonic()

            cutoff = now - 1.0
            recent = [ts for ts, _ in self._update_times if ts >= cutoff]
            tracking_fps = float(len(recent))

            latencies = [ms for _, ms in self._update_times]
            if latencies:
                avg_ms = sum(latencies) / len(latencies)
                sorted_lat = sorted(latencies)
                idx_p95 = max(0, int(len(sorted_lat) * 0.95) - 1)
                p95_ms = sorted_lat[idx_p95]
            else:
                avg_ms = 0.0
                p95_ms = 0.0

            uptime = (now - self._start_time) if self._start_time is not None else 0.0

            return TrackingMetrics(
                tracking_fps=tracking_fps,
                avg_update_ms=avg_ms,
                p95_update_ms=p95_ms,
                total_frames_tracked=self._total_frames_tracked,
                active_tracks=self._active_tracks,
                confirmed_tracks=self._confirmed_tracks,
                tentative_tracks=self._tentative_tracks,
                lost_tracks=self._lost_tracks,
                total_tracks_created=self._total_tracks_created,
                uptime_seconds=uptime,
            )
