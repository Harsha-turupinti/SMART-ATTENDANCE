"""Webcam implementation of CameraProvider using OpenCV VideoCapture.

Operates with an asynchronous capture thread and latest-frame buffer to ensure
zero frame queue accumulation and hardware-independent integration.
"""

from __future__ import annotations

import logging
import platform
import threading
from typing import Any, Optional, Tuple

import cv2
import numpy as np

from app.camera.buffer import LatestFrameBuffer
from app.camera.health import CameraHealthTracker
from app.camera.metrics import CameraMetrics, CameraMetricsTracker
from app.camera.reconnect import ExponentialBackoffPolicy, ReconnectPolicy
from app.camera.worker import AsyncCaptureWorker
from app.config.schema import CameraConfig
from app.core.contracts import CameraStatus, Frame
from app.core.exceptions import CameraConnectionError, CameraError
from app.core.interfaces import CameraProvider
from app.core.types import CameraHealthState, CaptureBackend

logger = logging.getLogger(__name__)


class WebcamCameraProvider(CameraProvider):
    """Concrete CameraProvider capturing from USB or integrated webcams.

    Attributes:
        config: CameraConfig containing device_id, resolution, fps, etc.
    """

    def __init__(
        self,
        config: Optional[CameraConfig] = None,
        device_id: int = 0,
        resolution: tuple[int, int] = (1280, 720),
        fps: int = 30,
        source_id: str = "webcam_0",
        backend: str = "auto",
        buffer_size: int = 1,
        reconnect_attempts: int = 5,
        reconnect_delay_seconds: float = 2.0,
    ) -> None:
        if config is not None:
            self._device_id = config.device_id
            self._resolution = config.resolution
            self._fps = config.fps
            self._source_id = config.source_id
            self._backend_str = config.backend
            self._buffer_size = config.buffer_size
            self._reconnect_attempts = config.reconnect_attempts
            self._reconnect_delay = config.reconnect_delay_seconds
        else:
            self._device_id = device_id
            self._resolution = resolution
            self._fps = fps
            self._source_id = source_id
            self._backend_str = backend
            self._buffer_size = buffer_size
            self._reconnect_attempts = reconnect_attempts
            self._reconnect_delay = reconnect_delay_seconds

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
        self._reconnect_policy: ReconnectPolicy = ExponentialBackoffPolicy(
            max_attempts=self._reconnect_attempts,
            base_delay_seconds=self._reconnect_delay,
        )

    @property
    def is_opened(self) -> bool:
        """Whether the camera is currently connected and active."""
        return self._health.is_connected

    @property
    def source_id(self) -> str:
        """Camera source identifier."""
        return self._source_id

    @property
    def buffer(self) -> LatestFrameBuffer:
        """Access the underlying LatestFrameBuffer."""
        return self._buffer

    def _resolve_backend(self) -> int:
        """Map backend configuration to OpenCV VideoCapture backend flag."""
        backend_lower = self._backend_str.lower()
        if backend_lower == CaptureBackend.DSHOW.value or (
            backend_lower == CaptureBackend.AUTO.value and platform.system() == "Windows"
        ):
            return cv2.CAP_DSHOW
        elif backend_lower == CaptureBackend.MSMF.value:
            return cv2.CAP_MSMF
        elif backend_lower == CaptureBackend.V4L2.value:
            return cv2.CAP_V4L2
        elif backend_lower == CaptureBackend.FFMPEG.value:
            return cv2.CAP_FFMPEG
        return cv2.CAP_ANY

    def initialize(self) -> None:
        """Open the webcam device, configure settings, and launch capture thread."""
        with self._lock:
            if self._health.is_connected:
                logger.warning("Webcam '%s' is already initialized", self._source_id)
                return

            logger.info(
                "Initializing webcam '%s' (device_id=%d, requested_res=%s, fps=%d)",
                self._source_id,
                self._device_id,
                self._resolution,
                self._fps,
            )

            try:
                self._health.transition_to(CameraHealthState.INITIALIZING)
            except Exception as exc:
                logger.debug("State transition to INITIALIZING: %s", exc)

            api_pref = self._resolve_backend()
            try:
                self._health.transition_to(CameraHealthState.CONNECTING)
            except Exception as exc:
                logger.debug("State transition to CONNECTING: %s", exc)

            try:
                cap = cv2.VideoCapture(self._device_id, api_pref)
            except Exception as exc:
                self._health.transition_to(
                    CameraHealthState.FAILED,
                    error_message=f"Exception opening camera device: {exc}",
                )
                raise CameraConnectionError(
                    f"Failed to open webcam (device {self._device_id}): {exc}"
                ) from exc

            if not cap.isOpened():
                cap.release()
                self._health.transition_to(
                    CameraHealthState.FAILED,
                    error_message=f"Device {self._device_id} could not be opened",
                )
                raise CameraConnectionError(
                    f"Webcam device {self._device_id} is unavailable or permission denied"
                )

            # Apply camera hardware configurations
            width, height = self._resolution
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
            cap.set(cv2.CAP_PROP_FPS, float(self._fps))

            # Minimize internal buffer to prevent driver-level latency queueing
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = cap.get(cv2.CAP_PROP_FPS)
            actual_res = (actual_w, actual_h) if actual_w > 0 and actual_h > 0 else self._resolution
            self._health.set_resolution(actual_res)

            logger.info(
                "Webcam opened: actual_resolution=%s, reported_fps=%.1f",
                actual_res,
                actual_fps,
            )

            self._cap = cap
            self._health.transition_to(CameraHealthState.CONNECTED)

            # Create and launch capture worker thread
            self._worker = AsyncCaptureWorker(
                source_id=self._source_id,
                read_fn=self._read_raw_frame,
                buffer=self._buffer,
                health=self._health,
                metrics=self._metrics,
                target_fps=float(self._fps),
                consecutive_failure_threshold=15,
                pace_capture=False,  # Hardware webcam reads at native clock
            )
            self._worker.start()

    def _read_raw_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a single frame from OpenCV VideoCapture."""
        cap = self._cap
        if cap is None or not cap.isOpened():
            return False, None
        try:
            return cap.read()
        except Exception as exc:
            logger.error("OpenCV read exception: %s", exc)
            return False, None

    def read_frame(self) -> Optional[Frame]:
        """Retrieve the newest frame from the latest-frame buffer.

        If buffer is empty (e.g. immediately upon startup), waits briefly for
        the first frame to arrive before returning.

        Returns:
            The most recent Frame, or None if buffer is empty or disconnected.
        """
        if self._buffer.is_empty:
            frame = self._buffer.get(timeout=0.25, wait_for_new=True)
        else:
            frame = self._buffer.get_latest_nowait()

        if frame is not None:
            self._metrics.record_consumer_read()
        return frame


    def read_frame_blocking(self, timeout: float = 1.0) -> Optional[Frame]:
        """Wait for a fresh frame with timeout."""
        frame = self._buffer.get(timeout=timeout, wait_for_new=True)
        if frame is not None:
            self._metrics.record_consumer_read()
        return frame

    def get_status(self) -> CameraStatus:
        """Return current camera health status snapshot."""
        current_fps = self._metrics.snapshot().capture_fps
        return self._health.get_status(current_fps=current_fps)

    def get_metrics(self) -> CameraMetrics:
        """Return real-time camera metrics snapshot."""
        frame_age = self._buffer.get_frame_age_ms()
        return self._metrics.snapshot(current_frame_age_ms=frame_age)

    def reconnect(self) -> bool:
        """Attempt to reconnect to the camera device."""
        logger.info("Attempting webcam reconnection for '%s'...", self._source_id)
        self.shutdown()
        try:
            self.initialize()
            return True
        except Exception as exc:
            logger.warning("Reconnection attempt failed for '%s': %s", self._source_id, exc)
            return False

    def shutdown(self) -> None:
        """Stop worker, release camera resources, and close buffer."""
        with self._lock:
            logger.info("Shutting down webcam provider '%s'...", self._source_id)

            if self._worker is not None:
                self._worker.stop(timeout=2.0)
                self._worker = None

            self._buffer.close()

            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception as exc:
                    logger.warning("Error releasing cv2.VideoCapture: %s", exc)
                self._cap = None

            try:
                self._health.transition_to(CameraHealthState.STOPPED)
            except Exception:
                pass

            logger.info("Webcam provider '%s' successfully shut down", self._source_id)
