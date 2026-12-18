"""Dedicated asynchronous multi-object tracking worker.

Runs the multi-object tracker in a background daemon thread, consuming
DetectionResult objects from LatestDetectionBuffer and publishing
TrackingResult objects to LatestTrackingBuffer.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import numpy as np

from app.camera.buffer import LatestFrameBuffer
from app.core.contracts import Frame, TrackingResult
from app.core.interfaces import Tracker
from app.detection.buffer import LatestDetectionBuffer
from app.tracking.buffer import LatestTrackingBuffer
from app.tracking.metrics import TrackingMetricsTracker

logger = logging.getLogger(__name__)

_DETECTION_WAIT_TIMEOUT = 0.1


class TrackerWorker:
    """Background tracking thread.

    Consumes ``DetectionResult`` from ``LatestDetectionBuffer`` (Phase 2)
    and publishes ``TrackingResult`` to ``LatestTrackingBuffer``.
    """

    def __init__(
        self,
        tracker: Tracker,
        tracking_buffer: LatestTrackingBuffer,
        metrics: Optional[TrackingMetricsTracker] = None,
        source_id: str = "camera_0",
    ) -> None:
        self._tracker = tracker
        self._tracking_buffer = tracking_buffer
        self._metrics = metrics or TrackingMetricsTracker()
        self._source_id = source_id

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def is_running(self) -> bool:
        """Whether the tracking worker thread is active."""
        return self._thread is not None and self._thread.is_alive()

    def start(
        self,
        detection_buffer: LatestDetectionBuffer,
        frame_buffer: Optional[LatestFrameBuffer] = None,
    ) -> None:
        """Start the background tracking worker thread."""
        if self.is_running:
            logger.warning("TrackerWorker for '%s' is already running", self._source_id)
            return

        self._stop_event.clear()
        self._metrics.start()

        self._thread = threading.Thread(
            target=self._tracking_loop,
            args=(detection_buffer, frame_buffer),
            name=f"TrackerWorker-{self._source_id}",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "TrackerWorker started for source '%s' (tracker=%s)",
            self._source_id,
            getattr(self._tracker, "tracker_name", type(self._tracker).__name__),
        )

    def stop(self, timeout: float = 2.0) -> None:
        """Signal tracking thread to exit and join."""
        if not self.is_running:
            return

        logger.info("Stopping TrackerWorker for '%s'...", self._source_id)
        self._stop_event.set()
        self._tracking_buffer.close()

        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning(
                    "TrackerWorker thread for '%s' did not terminate within %.1fs",
                    self._source_id,
                    timeout,
                )
            self._thread = None

        logger.info("TrackerWorker stopped for '%s'", self._source_id)

    def _tracking_loop(
        self,
        detection_buffer: LatestDetectionBuffer,
        frame_buffer: Optional[LatestFrameBuffer],
    ) -> None:
        """Main tracking execution loop."""
        logger.debug("TrackerWorker loop started for '%s'", self._source_id)

        while not self._stop_event.is_set():
            det_result = detection_buffer.get(
                timeout=_DETECTION_WAIT_TIMEOUT,
                wait_for_new=True,
            )

            if det_result is None:
                continue

            if self._stop_event.is_set():
                break

            # Try to fetch actual frame if available; otherwise construct lightweight Frame
            frame: Optional[Frame] = None
            if frame_buffer is not None:
                frame = frame_buffer.peek()

            if frame is None or frame.sequence_number != det_result.frame_id:
                frame = Frame(
                    image=np.empty((0, 0, 3), dtype=np.uint8),
                    timestamp=det_result.timestamp,
                    sequence_number=det_result.frame_id,
                    source_id=det_result.source_id,
                    resolution=(det_result.frame_width, det_result.frame_height),
                )

            # Perform tracker update
            try:
                if hasattr(self._tracker, "update_with_result"):
                    tracking_result = self._tracker.update_with_result(
                        det_result.detections,
                        frame,
                    )
                else:
                    t0 = time.perf_counter()
                    tracks = self._tracker.update(det_result.detections, frame)
                    update_ms = (time.perf_counter() - t0) * 1000.0
                    from app.core.contracts import PersonTrack
                    person_tracks = [
                        t if isinstance(t, PersonTrack) else PersonTrack(
                            track_id=t.track_id,
                            source_id=frame.source_id,
                            bbox=t.bbox,
                            confidence=t.confidence,
                            age=t.age,
                            hits=t.hits,
                            time_since_update=t.time_since_update,
                            state=t.state,
                        )
                        for t in tracks
                    ]
                    tracking_result = TrackingResult(
                        frame_id=frame.sequence_number,
                        timestamp=frame.timestamp,
                        source_id=frame.source_id,
                        tracks=person_tracks,
                        tracker_name=getattr(self._tracker, "tracker_name", "tracker"),
                        update_ms=update_ms,
                    )
            except Exception as exc:
                logger.warning(
                    "Tracker update failed for frame %d (source='%s'): %s",
                    frame.sequence_number,
                    frame.source_id,
                    exc,
                )
                tracking_result = TrackingResult(
                    frame_id=frame.sequence_number,
                    timestamp=frame.timestamp,
                    source_id=frame.source_id,
                    tracks=[],
                    tracker_name=getattr(self._tracker, "tracker_name", "tracker"),
                    update_ms=0.0,
                )

            # Publish result
            self._tracking_buffer.put(tracking_result)

            # Record metrics
            self._metrics.record_update(
                update_ms=tracking_result.update_ms,
                active_count=tracking_result.active_count,
                confirmed_count=tracking_result.confirmed_count,
                tentative_count=tracking_result.tentative_count,
                lost_count=tracking_result.lost_count,
            )

        logger.debug("TrackerWorker loop exited for '%s'", self._source_id)
