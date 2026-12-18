"""Dedicated asynchronous detection worker.

Runs the person detector in a background daemon thread, consuming frames
from the Phase 1 LatestFrameBuffer and publishing DetectionResult objects
to a LatestDetectionBuffer.

Key guarantees:
- Camera capture thread is NEVER blocked by inference.
- If detection is slower than capture, frames are dropped (buffer overwrites).
- Clean shutdown via threading.Event — no zombie threads.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional

from app.camera.buffer import LatestFrameBuffer
from app.core.interfaces import PersonDetector
from app.detection.buffer import LatestDetectionBuffer
from app.detection.metrics import DetectionMetricsTracker

logger = logging.getLogger(__name__)

# Timeout (seconds) for blocking wait on LatestFrameBuffer.get()
_FRAME_WAIT_TIMEOUT = 0.1


class DetectionWorker:
    """Background detection thread.

    Consumes frames from a ``LatestFrameBuffer`` (Phase 1) and publishes
    ``DetectionResult`` objects to a ``LatestDetectionBuffer``.

    The worker is completely independent of the camera capture thread.
    Both can run at their native speed — the single-slot buffer ensures
    the detector always works on the newest available frame.

    Usage::

        worker = DetectionWorker(detector, detection_buffer, metrics)
        worker.start(frame_buffer)   # starts background thread
        ...
        result = detection_buffer.get_latest_nowait()
        ...
        worker.stop()               # signals thread to exit, joins it

    Args:
        detector: Initialized PersonDetector implementation.
        detection_buffer: LatestDetectionBuffer to publish results to.
        metrics: DetectionMetricsTracker for performance recording.
        source_id: Camera source identifier for log context.
    """

    def __init__(
        self,
        detector: PersonDetector,
        detection_buffer: LatestDetectionBuffer,
        metrics: DetectionMetricsTracker,
        source_id: str = "camera_0",
    ) -> None:
        self._detector = detector
        self._detection_buffer = detection_buffer
        self._metrics = metrics
        self._source_id = source_id

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """Whether the detection worker thread is active."""
        return self._thread is not None and self._thread.is_alive()

    def start(self, frame_buffer: LatestFrameBuffer) -> None:
        """Start the background detection thread.

        Args:
            frame_buffer: The Phase 1 LatestFrameBuffer to consume frames from.

        Raises:
            RuntimeError: If the worker is already running.
        """
        if self.is_running:
            logger.warning(
                "DetectionWorker for '%s' is already running", self._source_id
            )
            return

        self._stop_event.clear()
        self._metrics.start()

        self._thread = threading.Thread(
            target=self._detection_loop,
            args=(frame_buffer,),
            name=f"DetectionWorker-{self._source_id}",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "DetectionWorker started for source '%s' (model=%s)",
            self._source_id,
            self._detector.model_name,
        )

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the detection thread to stop and wait for termination.

        Args:
            timeout: Maximum seconds to wait for the thread to exit.
        """
        if not self.is_running:
            return

        logger.info("Stopping DetectionWorker for '%s'...", self._source_id)
        self._stop_event.set()

        # Also close the detection buffer to wake any waiting consumers
        self._detection_buffer.close()

        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning(
                    "DetectionWorker thread for '%s' did not terminate within %.1fs",
                    self._source_id,
                    timeout,
                )
            self._thread = None

        logger.info("DetectionWorker stopped for '%s'", self._source_id)

    # ------------------------------------------------------------------
    # Core loop
    # ------------------------------------------------------------------

    def _detection_loop(self, frame_buffer: LatestFrameBuffer) -> None:
        """Core detection loop — runs in the background daemon thread.

        For each iteration:
        1. Wait for a new frame from the camera buffer (up to _FRAME_WAIT_TIMEOUT).
        2. Run detector.detect_with_result(frame).
        3. Publish DetectionResult to detection buffer.
        4. Record metrics.
        5. Check for frames dropped in the detection buffer.
        """
        logger.debug("DetectionWorker loop started for '%s'", self._source_id)

        while not self._stop_event.is_set():
            # --- Step 1: Fetch the newest frame ---
            frame = frame_buffer.get(
                timeout=_FRAME_WAIT_TIMEOUT,
                wait_for_new=True,
            )

            if frame is None:
                # Timeout or buffer closed — check stop event and retry
                continue

            if self._stop_event.is_set():
                break

            # --- Step 2: Run inference ---
            try:
                # detect_with_result measures inference_ms internally
                result = self._detector.detect_with_result(frame)  # type: ignore[attr-defined]
            except AttributeError:
                # Fallback for detectors that only implement detect()
                import time
                t0 = time.perf_counter()
                detections = self._detector.detect(frame)
                inference_ms = (time.perf_counter() - t0) * 1000.0
                from app.core.contracts import DetectionResult
                result = DetectionResult.from_frame(
                    frame=frame,
                    detections=detections,
                    inference_ms=inference_ms,
                    model_name=self._detector.model_name,
                )
            except Exception as exc:
                logger.warning(
                    "Detection failed for frame %d (source='%s'): %s",
                    frame.sequence_number,
                    frame.source_id,
                    exc,
                )
                # Publish an empty result so downstream stays unblocked
                from app.core.contracts import DetectionResult
                result = DetectionResult.from_frame(
                    frame=frame,
                    detections=[],
                    inference_ms=0.0,
                    model_name=self._detector.model_name,
                )

            # --- Step 3: Publish result ---
            prev_dropped = self._detection_buffer.total_dropped
            self._detection_buffer.put(result)
            new_dropped = self._detection_buffer.total_dropped - prev_dropped

            # --- Step 4: Record metrics ---
            self._metrics.record_inference(
                inference_ms=result.inference_ms,
                person_count=result.person_count,
            )
            if new_dropped > 0:
                self._metrics.record_dropped_frames(new_dropped)

            logger.debug(
                "Detected %d person(s) in frame %d (%.1f ms) [dropped=%d]",
                result.person_count,
                result.frame_id,
                result.inference_ms,
                new_dropped,
            )

        logger.debug("DetectionWorker loop exited for '%s'", self._source_id)
