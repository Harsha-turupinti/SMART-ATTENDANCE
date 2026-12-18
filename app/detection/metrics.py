"""Detection performance metrics tracker.

Tracks real-time inference throughput, latency distribution, and
per-frame person counts for the person detection subsystem.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Optional

logger = logging.getLogger(__name__)

_WINDOW_SIZE = 60  # sliding window: last N timestamps for FPS calculation


class DetectionMetricsTracker:
    """Thread-safe sliding-window metrics tracker for the detection subsystem.

    Tracks:
    - Inference FPS (frames per second processed by the detector)
    - Average and p95 inference latency in milliseconds
    - Total frames detected (input to detector)
    - Total persons detected (sum across all frames)
    - Average persons per frame
    - Total frames dropped (overwritten in LatestDetectionBuffer before consumption)
    - Uptime since start()
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()

        # Sliding window of (monotonic_timestamp, inference_ms) tuples
        self._inference_times: deque[tuple[float, float]] = deque(maxlen=_WINDOW_SIZE)

        self._total_frames_detected: int = 0
        self._total_persons_detected: int = 0
        self._total_frames_dropped: int = 0

        self._start_time: Optional[float] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Record the start time for uptime calculation."""
        with self._lock:
            self._start_time = time.monotonic()
            logger.debug("DetectionMetricsTracker started")

    def reset(self) -> None:
        """Reset all counters (called on re-initialization)."""
        with self._lock:
            self._inference_times.clear()
            self._total_frames_detected = 0
            self._total_persons_detected = 0
            self._total_frames_dropped = 0
            self._start_time = time.monotonic()

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record_inference(self, inference_ms: float, person_count: int) -> None:
        """Record a completed inference pass.

        Args:
            inference_ms: Wall-clock inference time in milliseconds.
            person_count: Number of persons detected in this frame.
        """
        with self._lock:
            now = time.monotonic()
            self._inference_times.append((now, inference_ms))
            self._total_frames_detected += 1
            self._total_persons_detected += person_count

    def record_dropped_frames(self, count: int = 1) -> None:
        """Record frames dropped in the detection buffer (overwritten before consumed).

        Args:
            count: Number of frames dropped.
        """
        with self._lock:
            self._total_frames_dropped += count

    # ------------------------------------------------------------------
    # Snapshot
    # ------------------------------------------------------------------

    def snapshot(self) -> "DetectionMetrics":
        """Produce an immutable snapshot of current metrics."""
        with self._lock:
            now = time.monotonic()

            # --- Inference FPS: count frames in last 1.0 second ---
            cutoff = now - 1.0
            recent = [ts for ts, _ in self._inference_times if ts >= cutoff]
            inference_fps = float(len(recent))

            # --- Latency stats over sliding window ---
            latencies = [ms for _, ms in self._inference_times]
            if latencies:
                avg_ms = sum(latencies) / len(latencies)
                sorted_lat = sorted(latencies)
                idx_p95 = max(0, int(len(sorted_lat) * 0.95) - 1)
                p95_ms = sorted_lat[idx_p95]
            else:
                avg_ms = 0.0
                p95_ms = 0.0

            # --- Per-frame person average ---
            avg_persons = (
                self._total_persons_detected / self._total_frames_detected
                if self._total_frames_detected > 0
                else 0.0
            )

            uptime = (now - self._start_time) if self._start_time is not None else 0.0

            return DetectionMetrics(
                inference_fps=inference_fps,
                avg_inference_ms=avg_ms,
                p95_inference_ms=p95_ms,
                total_frames_detected=self._total_frames_detected,
                total_persons_detected=self._total_persons_detected,
                avg_persons_per_frame=avg_persons,
                total_frames_dropped=self._total_frames_dropped,
                uptime_seconds=uptime,
            )


class DetectionMetrics:
    """Immutable snapshot of detection subsystem performance metrics.

    Attributes:
        inference_fps: Frames processed per second (1-second sliding window).
        avg_inference_ms: Average inference latency over sliding window.
        p95_inference_ms: 95th percentile inference latency over sliding window.
        total_frames_detected: Total frames processed since start.
        total_persons_detected: Total persons detected across all frames.
        avg_persons_per_frame: Average persons per processed frame.
        total_frames_dropped: Detection results dropped before consumption.
        uptime_seconds: Seconds since tracker.start() was called.
    """

    __slots__ = (
        "inference_fps",
        "avg_inference_ms",
        "p95_inference_ms",
        "total_frames_detected",
        "total_persons_detected",
        "avg_persons_per_frame",
        "total_frames_dropped",
        "uptime_seconds",
    )

    def __init__(
        self,
        inference_fps: float,
        avg_inference_ms: float,
        p95_inference_ms: float,
        total_frames_detected: int,
        total_persons_detected: int,
        avg_persons_per_frame: float,
        total_frames_dropped: int,
        uptime_seconds: float,
    ) -> None:
        self.inference_fps = inference_fps
        self.avg_inference_ms = avg_inference_ms
        self.p95_inference_ms = p95_inference_ms
        self.total_frames_detected = total_frames_detected
        self.total_persons_detected = total_persons_detected
        self.avg_persons_per_frame = avg_persons_per_frame
        self.total_frames_dropped = total_frames_dropped
        self.uptime_seconds = uptime_seconds

    def __repr__(self) -> str:
        return (
            f"DetectionMetrics("
            f"fps={self.inference_fps:.1f}, "
            f"avg_ms={self.avg_inference_ms:.1f}, "
            f"p95_ms={self.p95_inference_ms:.1f}, "
            f"persons/frame={self.avg_persons_per_frame:.2f}, "
            f"dropped={self.total_frames_dropped})"
        )
