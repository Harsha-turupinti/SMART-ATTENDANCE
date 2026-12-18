"""Metrics collection stubs.

Phase 0 provides the interface and a simple in-memory collector.
Future phases can add Prometheus export, dashboard integration, etc.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from datetime import datetime, timezone
from threading import Lock
from typing import Optional

from app.core.contracts import PipelineMetrics

logger = logging.getLogger(__name__)


class MetricsCollector:
    """Thread-safe in-memory metrics collector.

    Records latencies and counters for pipeline components.
    Produces ``PipelineMetrics`` snapshots on demand.

    Usage::

        metrics = MetricsCollector()
        with metrics.measure("detection"):
            # ... run detection ...
            pass
        snapshot = metrics.snapshot()
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._counters: dict[str, int] = defaultdict(int)
        self._latencies: dict[str, float] = defaultdict(float)
        self._latest_latencies: dict[str, float] = defaultdict(float)
        self._fps_trackers: dict[str, _FpsTracker] = {}
        self._start_time = time.monotonic()

    def increment(self, name: str, value: int = 1) -> None:
        """Increment a counter."""
        with self._lock:
            self._counters[name] += value

    def record_latency(self, name: str, latency_ms: float) -> None:
        """Record a latency measurement in milliseconds."""
        with self._lock:
            self._latencies[name] += latency_ms
            self._latest_latencies[name] = latency_ms

    def tick(self, name: str) -> None:
        """Record a tick for FPS calculation."""
        with self._lock:
            if name not in self._fps_trackers:
                self._fps_trackers[name] = _FpsTracker()
            self._fps_trackers[name].tick()

    def get_fps(self, name: str) -> float:
        """Get the current FPS for a named tracker."""
        with self._lock:
            tracker = self._fps_trackers.get(name)
            return tracker.fps if tracker else 0.0

    def get_counter(self, name: str) -> int:
        """Get the current value of a counter."""
        with self._lock:
            return self._counters.get(name, 0)

    def get_latency(self, name: str) -> float:
        """Get the latest latency for a component (ms)."""
        with self._lock:
            return self._latest_latencies.get(name, 0.0)

    def measure(self, name: str) -> _LatencyContext:
        """Context manager that measures and records latency.

        Usage::

            with metrics.measure("detection"):
                detections = detector.detect(frame)
        """
        return _LatencyContext(self, name)

    def snapshot(self) -> PipelineMetrics:
        """Create an immutable metrics snapshot."""
        with self._lock:
            return PipelineMetrics(
                capture_fps=self._fps_trackers.get("capture", _FpsTracker()).fps,
                processing_fps=self._fps_trackers.get("processing", _FpsTracker()).fps,
                display_fps=self._fps_trackers.get("display", _FpsTracker()).fps,
                detection_latency_ms=self._latest_latencies.get("detection", 0.0),
                tracking_latency_ms=self._latest_latencies.get("tracking", 0.0),
                face_detection_latency_ms=self._latest_latencies.get("face_detection", 0.0),
                liveness_latency_ms=self._latest_latencies.get("liveness", 0.0),
                recognition_latency_ms=self._latest_latencies.get("recognition", 0.0),
                active_tracks=self._counters.get("active_tracks", 0),
                frames_processed=self._counters.get("frames_processed", 0),
                frames_dropped=self._counters.get("frames_dropped", 0),
                timestamp=datetime.now(timezone.utc),
            )

    def reset(self) -> None:
        """Reset all metrics."""
        with self._lock:
            self._counters.clear()
            self._latencies.clear()
            self._latest_latencies.clear()
            self._fps_trackers.clear()
            self._start_time = time.monotonic()


class _FpsTracker:
    """Sliding-window FPS calculator."""

    def __init__(self, window_seconds: float = 2.0) -> None:
        self._window = window_seconds
        self._timestamps: list[float] = []

    def tick(self) -> None:
        now = time.monotonic()
        self._timestamps.append(now)
        # Trim to window
        cutoff = now - self._window
        self._timestamps = [t for t in self._timestamps if t > cutoff]

    @property
    def fps(self) -> float:
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed


class _LatencyContext:
    """Context manager for latency measurement."""

    def __init__(self, collector: MetricsCollector, name: str) -> None:
        self._collector = collector
        self._name = name
        self._start: float = 0.0

    def __enter__(self) -> _LatencyContext:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args: object) -> None:
        elapsed_ms = (time.perf_counter() - self._start) * 1000.0
        self._collector.record_latency(self._name, elapsed_ms)
