"""Dedicated asynchronous face detection and quality analysis worker.

Runs face detection and face quality assessment in a background daemon thread,
consuming TrackingResult from LatestTrackingBuffer and Frame from LatestFrameBuffer,
and publishing FaceAnalysisResult to LatestFaceBuffer.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

from app.camera.buffer import LatestFrameBuffer
from app.core.contracts import FaceAnalysisResult, FaceObservation, FaceQualityResult, Frame, TrackingResult
from app.core.interfaces import FaceDetector, FaceQualityAnalyzer
from app.core.types import FaceProcessingStatus
from app.face.buffer import LatestFaceBuffer
from app.face.metrics import FaceMetricsTracker
from app.face.scheduler import FaceProcessingScheduler
from app.tracking.buffer import LatestTrackingBuffer

logger = logging.getLogger(__name__)

_TRACKING_WAIT_TIMEOUT = 0.1


class FaceWorker:
    """Background face detection and quality analysis worker thread."""

    def __init__(
        self,
        face_detector: FaceDetector,
        quality_analyzer: FaceQualityAnalyzer,
        face_buffer: LatestFaceBuffer,
        scheduler: Optional[FaceProcessingScheduler] = None,
        metrics: Optional[FaceMetricsTracker] = None,
        source_id: str = "camera_0",
    ) -> None:
        self._detector = face_detector
        self._quality_analyzer = quality_analyzer
        self._face_buffer = face_buffer
        self._scheduler = scheduler or FaceProcessingScheduler()
        self._metrics = metrics or FaceMetricsTracker()
        self._source_id = source_id

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def is_running(self) -> bool:
        """Whether the worker thread is currently active."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def metrics(self) -> FaceMetricsTracker:
        return self._metrics

    @property
    def scheduler(self) -> FaceProcessingScheduler:
        return self._scheduler

    def start(
        self,
        tracking_buffer: LatestTrackingBuffer,
        frame_buffer: Optional[LatestFrameBuffer] = None,
    ) -> None:
        """Start the face worker thread."""
        if self.is_running:
            logger.warning("FaceWorker for '%s' is already running", self._source_id)
            return

        self._stop_event.clear()

        self._thread = threading.Thread(
            target=self._worker_loop,
            args=(tracking_buffer, frame_buffer),
            name=f"FaceWorker-{self._source_id}",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "FaceWorker started for source '%s' (detector=%s, quality=%s)",
            self._source_id,
            getattr(self._detector, "model_name", type(self._detector).__name__),
            type(self._quality_analyzer).__name__,
        )

    def stop(self, timeout: float = 2.0) -> None:
        """Signal worker thread to exit and join."""
        if not self.is_running:
            return

        logger.info("Stopping FaceWorker for '%s'...", self._source_id)
        self._stop_event.set()
        self._face_buffer.close()

        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning("FaceWorker thread did not stop within %.1fs timeout", timeout)
            self._thread = None

        logger.info("FaceWorker stopped for '%s'", self._source_id)

    def _worker_loop(
        self,
        tracking_buffer: LatestTrackingBuffer,
        frame_buffer: Optional[LatestFrameBuffer],
    ) -> None:
        logger.debug("FaceWorker loop entered for '%s'", self._source_id)

        while not self._stop_event.is_set():
            try:
                tracking_res = tracking_buffer.get(
                    timeout=_TRACKING_WAIT_TIMEOUT,
                    wait_for_new=True,
                )
                if tracking_res is None:
                    continue

                # Retrieve matching frame
                frame: Optional[Frame] = None
                if frame_buffer is not None:
                    frame = frame_buffer.peek()

                if frame is None or frame.image is None or frame.image.size == 0:
                    continue

                self._process_frame_tracks(frame, tracking_res)

            except Exception as exc:
                if self._stop_event.is_set():
                    break
                logger.error("Error in FaceWorker loop for '%s': %s", self._source_id, exc, exc_info=True)

        logger.debug("FaceWorker loop exited for '%s'", self._source_id)

    def _process_frame_tracks(
        self,
        frame: Frame,
        tracking_res: TrackingResult,
    ) -> None:
        """Execute face detection and quality assessment for tracks."""
        tracks = getattr(tracking_res, "active_tracks", None) or getattr(tracking_res, "tracks", [])

        # If no active person tracks, publish empty or no-persons result
        if not tracks:
            empty_res = FaceAnalysisResult(
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                status=FaceProcessingStatus.NO_PERSONS,
            )
            self._face_buffer.put(empty_res)
            return

        # Adaptive scheduling
        tracks_to_process = self._scheduler.filter_tracks_to_process(tracks, frame.frame_id)
        if not tracks_to_process:
            # All active tracks are throttled on this frame
            return

        # 1. Detection pass
        t_det_start = time.perf_counter()
        detections = self._detector.detect(frame, regions=tracks_to_process)
        det_latency_ms = (time.perf_counter() - t_det_start) * 1000.0

        # Mark tracks as processed in scheduler
        for trk in tracks_to_process:
            self._scheduler.record_processed(trk.track_id, frame.frame_id)

        # 2. Quality analysis pass
        t_qual_start = time.perf_counter()
        observations: list[FaceObservation] = []
        qualities: list[FaceQualityResult] = []

        for det in detections:
            q_res = self._quality_analyzer.analyze_result(det, frame)
            qualities.append(q_res)

            obs = FaceObservation(
                track_id=det.track_id,
                bbox=det.bbox,
                confidence=det.confidence,
                landmarks=det.landmarks,
                source_frame_id=frame.frame_id,
                quality=q_res,
            )
            observations.append(obs)

            if det.track_id is not None:
                self._scheduler.cache.add(det.track_id, obs, q_res)

        qual_latency_ms = (time.perf_counter() - t_qual_start) * 1000.0
        total_latency_ms = det_latency_ms + qual_latency_ms

        status = FaceProcessingStatus.SUCCESS if observations else FaceProcessingStatus.NO_FACES

        result = FaceAnalysisResult(
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            faces=detections,
            observations=observations,
            latency_ms=round(total_latency_ms, 2),
            status=status,
            faces_detected=len(observations),
        )

        self._metrics.record_analysis(result, qualities, det_latency_ms, qual_latency_ms)
        self._face_buffer.put(result)
