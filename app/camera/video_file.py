"""Video file implementation of CameraProvider for testing and benchmarks.

Reads frames from a video file with frame pacing and optional looping,
enabling reproducible testing without physical camera hardware.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from app.camera.buffer import LatestFrameBuffer
from app.camera.health import CameraHealthTracker
from app.camera.metrics import CameraMetrics, CameraMetricsTracker
from app.camera.worker import AsyncCaptureWorker
from app.config.schema import CameraConfig
from app.core.contracts import CameraStatus, Frame
from app.core.exceptions import CameraConnectionError, CameraError
from app.core.interfaces import CameraProvider
from app.core.types import CameraHealthState

logger = logging.getLogger(__name__)


def create_synthetic_video(
    output_path: str | Path,
    num_frames: int = 60,
    resolution: tuple[int, int] = (640, 480),
    fps: float = 30.0,
) -> str:
    """Utility to generate a synthetic test video file if none is provided.

    Args:
        output_path: File destination.
        num_frames: Number of frames to generate.
        resolution: (width, height).
        fps: Target frame rate.

    Returns:
        String path to the generated file.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = resolution
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))

    for i in range(num_frames):
        # Draw dynamic background with frame counter
        img = np.zeros((h, w, 3), dtype=np.uint8)
        color = int((i * 4) % 255)
        cv2.rectangle(img, (20, 20), (w - 20, h - 20), (color, 128, 255 - color), 2)
        cv2.putText(
            img,
            f"Test Video Frame {i + 1}/{num_frames}",
            (40, h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        writer.write(img)

    writer.release()
    return str(path)


class VideoFileCameraProvider(CameraProvider):
    """CameraProvider reading from a recorded video file.

    Simulates a live camera stream with pacing, looping, and latest-frame buffering.
    """

    def __init__(
        self,
        config: Optional[CameraConfig] = None,
        source_path: str = "",
        resolution: tuple[int, int] = (640, 480),
        fps: int = 30,
        source_id: str = "video_file_0",
        loop: bool = True,
        buffer_size: int = 1,
    ) -> None:
        if config is not None:
            self._source_path = config.source
            self._resolution = config.resolution
            self._fps = config.fps
            self._source_id = config.source_id
            self._loop = config.loop
            self._buffer_size = config.buffer_size
        else:
            self._source_path = source_path
            self._resolution = resolution
            self._fps = fps
            self._source_id = source_id
            self._loop = loop
            self._buffer_size = buffer_size

        self._lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._buffer = LatestFrameBuffer(capacity=self._buffer_size)
        self._health = CameraHealthTracker(
            source_id=self._source_id,
            resolution=self._resolution,
            target_fps=float(self._fps),
        )
        self._metrics = CameraMetricsTracker()
        self._worker: Optional[AsyncCaptureWorker] = None
        self._created_temp_file: Optional[str] = None

    @property
    def is_opened(self) -> bool:
        """Whether the video file source is active and streaming."""
        return self._health.is_connected

    @property
    def source_id(self) -> str:
        return self._source_id

    @property
    def buffer(self) -> LatestFrameBuffer:
        return self._buffer

    def initialize(self) -> None:
        """Open the video file and start the capture worker."""
        with self._lock:
            if self._health.is_connected:
                logger.warning("Video provider '%s' is already open", self._source_id)
                return

            try:
                self._health.transition_to(CameraHealthState.INITIALIZING)
            except Exception as exc:
                logger.debug("Transition to INITIALIZING: %s", exc)

            path_to_open = self._source_path
            if not path_to_open or not os.path.exists(path_to_open):
                # Auto-generate a synthetic video for testing if file missing
                temp_dir = Path("data/synthetic")
                temp_dir.mkdir(parents=True, exist_ok=True)
                synthetic_path = str(temp_dir / f"synthetic_{self._source_id}.mp4")
                create_synthetic_video(synthetic_path, resolution=self._resolution, fps=float(self._fps))
                path_to_open = synthetic_path
                self._created_temp_file = synthetic_path
                logger.info("Generated synthetic video file at '%s'", path_to_open)

            try:
                self._health.transition_to(CameraHealthState.CONNECTING)
            except Exception as exc:
                logger.debug("Transition to CONNECTING: %s", exc)

            cap = cv2.VideoCapture(path_to_open)
            if not cap.isOpened():
                cap.release()
                self._health.transition_to(
                    CameraHealthState.FAILED,
                    error_message=f"Failed to open video file: {path_to_open}",
                )
                raise CameraConnectionError(f"Cannot open video source: {path_to_open}")

            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            file_fps = cap.get(cv2.CAP_PROP_FPS)
            target_fps = file_fps if file_fps > 0 else float(self._fps)

            actual_res = (actual_w, actual_h) if actual_w > 0 and actual_h > 0 else self._resolution
            self._health.set_resolution(actual_res)
            self._cap = cap
            self._health.transition_to(CameraHealthState.CONNECTED)

            logger.info(
                "Video file opened '%s' (resolution=%s, fps=%.1f, loop=%s)",
                path_to_open,
                actual_res,
                target_fps,
                self._loop,
            )

            # Start worker thread with frame pacing enabled to simulate real time
            self._worker = AsyncCaptureWorker(
                source_id=self._source_id,
                read_fn=self._read_raw_frame,
                buffer=self._buffer,
                health=self._health,
                metrics=self._metrics,
                target_fps=target_fps,
                consecutive_failure_threshold=5,
                pace_capture=True,
            )
            self._worker.start()

    def _read_raw_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read frame, looping back to start at EOF if loop=True."""
        cap = self._cap
        if cap is None or not cap.isOpened():
            return False, None

        ret, frame = cap.read()
        if not ret:
            if self._loop:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
                return ret, frame
            return False, None

        return True, frame

    def read_frame(self) -> Optional[Frame]:
        """Read newest frame from latest-frame buffer.

        If buffer is empty (e.g. startup), waits briefly for first frame.
        """
        if self._buffer.is_empty:
            frame = self._buffer.get(timeout=0.25, wait_for_new=True)
        else:
            frame = self._buffer.get_latest_nowait()

        if frame is not None:
            self._metrics.record_consumer_read()
        return frame


    def read_frame_blocking(self, timeout: float = 1.0) -> Optional[Frame]:
        """Wait for fresh frame with timeout."""
        frame = self._buffer.get(timeout=timeout, wait_for_new=True)
        if frame is not None:
            self._metrics.record_consumer_read()
        return frame

    def get_status(self) -> CameraStatus:
        """Produce status snapshot."""
        current_fps = self._metrics.snapshot().capture_fps
        return self._health.get_status(current_fps=current_fps)

    def get_metrics(self) -> CameraMetrics:
        """Produce performance metrics snapshot."""
        frame_age = self._buffer.get_frame_age_ms()
        return self._metrics.snapshot(current_frame_age_ms=frame_age)

    def shutdown(self) -> None:
        """Shut down worker and release video resources."""
        with self._lock:
            logger.info("Shutting down video file provider '%s'...", self._source_id)

            if self._worker is not None:
                self._worker.stop(timeout=2.0)
                self._worker = None

            self._buffer.close()

            if self._cap is not None:
                self._cap.release()
                self._cap = None

            try:
                self._health.transition_to(CameraHealthState.STOPPED)
            except Exception:
                pass

            logger.info("Video file provider '%s' shut down complete", self._source_id)
