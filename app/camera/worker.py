"""Dedicated asynchronous camera capture worker.

Executes continuous frame acquisition in a dedicated thread to ensure that
downstream processing or display never blocks camera acquisition.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Optional, Tuple

import numpy as np

from app.camera.buffer import LatestFrameBuffer
from app.camera.health import CameraHealthTracker
from app.camera.metrics import CameraMetricsTracker
from app.core.contracts import Frame
from app.core.types import CameraHealthState

logger = logging.getLogger(__name__)

# Callback type returning (success, image_or_none)
RawReadCallable = Callable[[], Tuple[bool, Optional[np.ndarray]]]


class AsyncCaptureWorker:
    """Dedicated background capture thread for low-latency camera acquisition.

    Attributes:
        source_id: Camera identifier.
        target_fps: Desired frame rate.
        consecutive_failure_threshold: Number of failed reads before transitioning to DISCONNECTED.
    """

    def __init__(
        self,
        source_id: str,
        read_fn: RawReadCallable,
        buffer: LatestFrameBuffer,
        health: CameraHealthTracker,
        metrics: CameraMetricsTracker,
        target_fps: float = 30.0,
        consecutive_failure_threshold: int = 15,
        pace_capture: bool = False,
    ) -> None:
        self._source_id = source_id
        self._read_fn = read_fn
        self._buffer = buffer
        self._health = health
        self._metrics = metrics
        self._target_fps = max(1.0, target_fps)
        self._failure_threshold = max(1, consecutive_failure_threshold)
        self._pace_capture = pace_capture

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sequence_number: int = 0
        self._consecutive_failures: int = 0

    @property
    def is_running(self) -> bool:
        """Whether the capture worker thread is active."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def sequence_number(self) -> int:
        """Current monotonically increasing frame sequence number."""
        return self._sequence_number

    def start(self) -> None:
        """Start the background capture thread."""
        if self.is_running:
            logger.warning("Capture worker for '%s' is already running", self._source_id)
            return

        self._stop_event.clear()
        self._sequence_number = 0
        self._consecutive_failures = 0
        self._metrics.start()

        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"CaptureWorker-{self._source_id}",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "Capture worker started for '%s' (target_fps=%.1f)",
            self._source_id,
            self._target_fps,
        )

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the capture thread to stop and wait for termination."""
        if not self.is_running:
            return

        logger.info("Stopping capture worker for '%s'...", self._source_id)
        self._stop_event.set()

        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning(
                    "Capture worker thread for '%s' did not terminate within %.1fs",
                    self._source_id,
                    timeout,
                )
            self._thread = None

        logger.info("Capture worker stopped for '%s'", self._source_id)

    def _capture_loop(self) -> None:
        """Core continuous frame acquisition loop."""
        frame_interval = 1.0 / self._target_fps

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()

            try:
                success, image = self._read_fn()
            except Exception as exc:
                success, image = False, None
                logger.error("Exception in read_fn for '%s': %s", self._source_id, exc)

            if not success or image is None:
                self._consecutive_failures += 1
                self._metrics.record_read_failure()
                self._health.record_read_failure("Frame read returned False or None")

                if (
                    self._consecutive_failures >= self._failure_threshold
                    and self._health.state == CameraHealthState.STREAMING
                ):
                    logger.warning(
                        "Camera '%s' reached %d consecutive read failures -> DISCONNECTED",
                        self._source_id,
                        self._consecutive_failures,
                    )
                    try:
                        self._health.transition_to(
                            CameraHealthState.DISCONNECTED,
                            error_message="Repeated frame read failures",
                        )
                    except Exception as exc:
                        logger.debug("Failed transition to DISCONNECTED: %s", exc)

                # Avoid 100% CPU spinning during disconnects
                self._stop_event.wait(timeout=min(0.05, frame_interval))
                continue

            # Read succeeded
            self._consecutive_failures = 0
            self._sequence_number += 1

            capture_latency_ms = (time.perf_counter() - loop_start) * 1000.0
            capture_time = datetime.now(timezone.utc)
            resolution = (
                int(image.shape[1]),
                int(image.shape[0]),
            ) if image.ndim >= 2 else (0, 0)

            frame = Frame(
                image=image,
                timestamp=capture_time,
                sequence_number=self._sequence_number,
                source_id=self._source_id,
                capture_latency_ms=capture_latency_ms,
                resolution=resolution,
            )

            # Record stats
            prev_dropped = self._buffer.total_dropped
            self._buffer.put(frame)
            new_dropped = self._buffer.total_dropped - prev_dropped
            if new_dropped > 0:
                self._metrics.record_dropped_frames(new_dropped)
                self._health.record_dropped_frames(new_dropped)

            self._metrics.record_capture(self._sequence_number, capture_time)
            self._health.record_frame(capture_time)

            # Pacing if requested (e.g. for video files or unthrottled streams)
            if self._pace_capture:
                elapsed = time.perf_counter() - loop_start
                sleep_time = frame_interval - elapsed
                if sleep_time > 0.001:
                    self._stop_event.wait(timeout=sleep_time)
