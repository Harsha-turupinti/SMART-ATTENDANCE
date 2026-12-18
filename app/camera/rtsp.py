"""RTSP / IP Camera implementation of CameraProvider.

Architectural extension point for classroom IP cameras, NVRs, and CCTV streams.
Configures low-latency RTSP options (TCP transport, single-frame buffer, socket timeouts),
provides credential redaction in all logs/diagnostics, runtime credential injection,
and automated exponential backoff reconnection policies.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from typing import Any, Callable, Optional, Tuple
from urllib.parse import urlparse, urlunparse

import cv2
import numpy as np

from app.camera.buffer import LatestFrameBuffer
from app.camera.health import CameraHealthTracker
from app.camera.metrics import CameraMetrics, CameraMetricsTracker
from app.camera.reconnect import ExponentialBackoffPolicy, ReconnectPolicy
from app.camera.worker import AsyncCaptureWorker
from app.config.schema import CameraConfig
from app.core.contracts import CameraStatus, Frame
from app.core.exceptions import CameraConnectionError
from app.core.interfaces import CameraProvider
from app.core.types import CameraHealthState

logger = logging.getLogger(__name__)


def sanitize_rtsp_url(url: str) -> str:
    """Mask credentials in RTSP/HTTP URLs for safe logging and exception reporting.

    Examples:
        rtsp://admin:secret123@192.168.1.100:554/stream -> rtsp://admin:***@192.168.1.100:554/stream
        rtsp://:secret123@192.168.1.100:554/stream      -> rtsp://:***@192.168.1.100:554/stream
        rtsp://192.168.1.100:554/stream                 -> rtsp://192.168.1.100:554/stream
    """
    if not url:
        return ""
    try:
        parsed = urlparse(url)
        if parsed.password:
            user = parsed.username or ""
            netloc = f"{user}:***@{parsed.hostname}"
            if parsed.port:
                netloc += f":{parsed.port}"
            return urlunparse(parsed._replace(netloc=netloc))
        return url
    except Exception:
        return re.sub(r"://([^:@]+):([^@]+)@", r"://\1:***@", url)


def validate_rtsp_url(url: str) -> None:
    """Validate RTSP URL format, scheme, and host.

    Raises:
        CameraConnectionError: If URL is empty, scheme is invalid, or host is missing.
    """
    if not url or not url.strip():
        raise CameraConnectionError("RTSP stream URL is empty")

    trimmed = url.strip()
    try:
        parsed = urlparse(trimmed)
    except Exception as exc:
        raise CameraConnectionError(f"Malformed RTSP stream URL: {exc}") from exc

    valid_schemes = ("rtsp", "rtsps", "http", "https")
    if parsed.scheme.lower() not in valid_schemes:
        raise CameraConnectionError(
            f"Invalid camera stream scheme '{parsed.scheme}': must be rtsp:// or rtsps://"
        )

    if not parsed.hostname:
        sanitized = sanitize_rtsp_url(trimmed)
        raise CameraConnectionError(
            f"Invalid camera stream URL: missing host/IP address in '{sanitized}'"
        )


def resolve_rtsp_credentials(raw_url: str) -> str:
    """Resolve RTSP stream URL with runtime environment credentials if available.

    Precedence:
    1. If raw_url already contains credentials (user:pass@host), use it.
    2. Else, check RTSP_URL or CAMERA_RTSP_URL environment variable if raw_url is empty.
    3. If raw_url has no credentials, check RTSP_USERNAME / RTSP_PASSWORD
       (or CAMERA_RTSP_USERNAME / CAMERA_RTSP_PASSWORD) and inject them securely.
    """
    url = raw_url.strip() if raw_url else ""
    if not url:
        url = os.environ.get("RTSP_URL") or os.environ.get("CAMERA_RTSP_URL") or ""
        url = url.strip()

    if not url:
        return ""

    try:
        parsed = urlparse(url)
        if not parsed.username and not parsed.password:
            username = os.environ.get("RTSP_USERNAME") or os.environ.get("CAMERA_RTSP_USERNAME")
            password = os.environ.get("RTSP_PASSWORD") or os.environ.get("CAMERA_RTSP_PASSWORD")
            if username:
                auth = f"{username}:{password}@" if password else f"{username}@"
                netloc = f"{auth}{parsed.hostname}"
                if parsed.port:
                    netloc += f":{parsed.port}"
                url = urlunparse(parsed._replace(netloc=netloc))
    except Exception:
        pass

    return url


class RTSPCameraProvider(CameraProvider):
    """CameraProvider for RTSP and network IP camera streams.

    Designed for classroom NVR/CCTV integration. Isolates network jitter,
    packet loss, and stream disconnects from the AI pipeline using:
    - Latest-frame single-slot buffer (zero queue buildup)
    - Automated exponential backoff reconnection
    - Redacted logging (credentials never leaked)
    - Socket timeout safeguards
    """

    def __init__(
        self,
        config: Optional[CameraConfig] = None,
        rtsp_url: str = "",
        resolution: tuple[int, int] = (1920, 1080),
        fps: int = 30,
        source_id: str = "classroom_rtsp_0",
        buffer_size: int = 1,
        reconnect_attempts: int = 10,
        reconnect_delay_seconds: float = 2.0,
        rtsp_transport: str = "tcp",
        connect_timeout_seconds: float = 5.0,
        read_timeout_seconds: float = 5.0,
        capture_factory: Optional[Callable[[str], Any]] = None,
    ) -> None:
        if config is not None:
            self._raw_url = config.source
            self._resolution = config.resolution
            self._fps = config.fps
            self._source_id = config.source_id
            self._buffer_size = config.buffer_size
            self._reconnect_attempts = config.reconnect_attempts
            self._reconnect_delay = config.reconnect_delay_seconds
            self._rtsp_transport = getattr(config, "rtsp_transport", "tcp")
            self._connect_timeout = getattr(config, "connect_timeout_seconds", 5.0)
            self._read_timeout = getattr(config, "read_timeout_seconds", 5.0)
        else:
            self._raw_url = rtsp_url
            self._resolution = resolution
            self._fps = fps
            self._source_id = source_id
            self._buffer_size = buffer_size
            self._reconnect_attempts = reconnect_attempts
            self._reconnect_delay = reconnect_delay_seconds
            self._rtsp_transport = rtsp_transport
            self._connect_timeout = connect_timeout_seconds
            self._read_timeout = read_timeout_seconds

        self._capture_factory = capture_factory
        self._effective_url = ""
        self._sanitized_url = ""

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._cap: Optional[Any] = None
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
            max_delay_seconds=30.0,
        )
        self._is_reconnecting = False

    @property
    def is_opened(self) -> bool:
        return self._health.is_connected

    @property
    def source_id(self) -> str:
        return self._source_id

    @property
    def buffer(self) -> LatestFrameBuffer:
        return self._buffer

    @property
    def sanitized_url(self) -> str:
        """Sanitized stream URL with passwords masked."""
        return self._sanitized_url

    def initialize(self) -> None:
        """Connect to the RTSP stream and start asynchronous capture worker."""
        with self._lock:
            if self._health.is_connected:
                logger.warning("RTSP stream '%s' is already initialized", self._source_id)
                return

            self._stop_event.clear()
            self._effective_url = resolve_rtsp_credentials(self._raw_url)
            validate_rtsp_url(self._effective_url)
            self._sanitized_url = sanitize_rtsp_url(self._effective_url)

            logger.info(
                "Connecting to RTSP stream '%s' at '%s' (transport=%s, timeout=%.1fs)...",
                self._source_id,
                self._sanitized_url,
                self._rtsp_transport,
                self._connect_timeout,
            )

            try:
                self._health.transition_to(CameraHealthState.INITIALIZING)
            except Exception:
                pass

            try:
                self._health.transition_to(CameraHealthState.CONNECTING)
            except Exception:
                pass

            cap = self._open_capture(self._effective_url)
            if cap is None:
                err_msg = f"RTSP connection failed for '{self._source_id}' at '{self._sanitized_url}'"
                self._health.transition_to(
                    CameraHealthState.FAILED,
                    error_message=f"Could not connect to RTSP URL: {self._sanitized_url}",
                )
                raise CameraConnectionError(err_msg)

            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if hasattr(cap, "get") else 0
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if hasattr(cap, "get") else 0
            actual_res = (actual_w, actual_h) if actual_w > 0 and actual_h > 0 else self._resolution
            self._health.set_resolution(actual_res)
            self._cap = cap
            self._health.transition_to(CameraHealthState.CONNECTED)
            self._reconnect_policy.record_success()

            logger.info("RTSP stream connected successfully: resolution=%s", actual_res)

            self._worker = AsyncCaptureWorker(
                source_id=self._source_id,
                read_fn=self._read_raw_frame,
                buffer=self._buffer,
                health=self._health,
                metrics=self._metrics,
                target_fps=float(self._fps),
                consecutive_failure_threshold=10,
                pace_capture=False,
            )
            self._worker.start()

    def _open_capture(self, url: str) -> Optional[Any]:
        """Open VideoCapture with low-latency and timeout configurations."""
        # Configure FFmpeg capture options via environment
        timeout_us = int(self._connect_timeout * 1_000_000)
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            f"rtsp_transport;{self._rtsp_transport}|stimeout;{timeout_us}|buffer_size;102400"
        )

        try:
            if self._capture_factory is not None:
                cap = self._capture_factory(url)
            else:
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

            if cap is None or not cap.isOpened():
                if cap is not None and hasattr(cap, "release"):
                    cap.release()
                return None

            # Apply buffer size and socket timeouts if supported by OpenCV
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

            if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                try:
                    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(self._connect_timeout * 1000))
                except Exception:
                    pass

            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                try:
                    cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(self._read_timeout * 1000))
                except Exception:
                    pass

            return cap
        except Exception as exc:
            logger.error("Exception while opening RTSP capture for '%s': %s", self._source_id, exc)
            return None

    def _read_raw_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Worker callback to read a single frame with automatic stream recovery."""
        if self._stop_event.is_set():
            return False, None

        with self._lock:
            cap = self._cap
            if cap is None or not cap.isOpened():
                return self._handle_stream_loss_locked()

            try:
                success, image = cap.read()
                if not success or image is None:
                    return self._handle_stream_loss_locked()
                return True, image
            except Exception as exc:
                logger.error("RTSP frame read exception on '%s': %s", self._source_id, exc)
                return self._handle_stream_loss_locked()

    def _handle_stream_loss_locked(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Handle consecutive frame dropouts and trigger automatic reconnection."""
        if self._stop_event.is_set():
            return False, None

        # If disconnected and retry policy permits, attempt reconnect
        if self._reconnect_policy.should_retry() and not self._is_reconnecting:
            self._is_reconnecting = True
            delay = self._reconnect_policy.next_delay() or self._reconnect_delay
            self._reconnect_policy.record_attempt()

            logger.warning(
                "RTSP stream '%s' lost. Reconnecting in %.1fs (attempt %d/%d)...",
                self._source_id,
                delay,
                self._reconnect_policy.attempts_made,
                self._reconnect_policy.max_attempts,
            )

            # Transition to DISCONNECTED first if currently active
            if self._health.state in (CameraHealthState.STREAMING, CameraHealthState.CONNECTED):
                try:
                    self._health.transition_to(
                        CameraHealthState.DISCONNECTED,
                        error_message="RTSP stream lost",
                    )
                except Exception:
                    pass

            try:
                self._health.transition_to(
                    CameraHealthState.RECONNECTING,
                    error_message=f"Reconnecting (attempt {self._reconnect_policy.attempts_made}/{self._reconnect_policy.max_attempts})",
                )
            except Exception:
                pass

            # Release dead capture
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

            # Sleep delay (respecting stop event)
            self._stop_event.wait(timeout=delay)
            if self._stop_event.is_set():
                self._is_reconnecting = False
                return False, None

            new_cap = self._open_capture(self._effective_url)
            if new_cap is not None:
                self._cap = new_cap
                self._reconnect_policy.record_success()
                try:
                    self._health.transition_to(CameraHealthState.STREAMING)
                except Exception:
                    pass
                self._is_reconnecting = False
                logger.info("RTSP stream '%s' reconnected successfully", self._source_id)
                try:
                    return self._cap.read()
                except Exception:
                    return False, None
            else:
                self._reconnect_policy.record_failure()
                self._is_reconnecting = False
                if not self._reconnect_policy.should_retry():
                    try:
                        self._health.transition_to(
                            CameraHealthState.FAILED,
                            error_message="Max RTSP reconnection attempts exceeded",
                        )
                    except Exception:
                        pass
                return False, None

        return False, None

    def read_frame(self) -> Optional[Frame]:
        """Retrieve the latest unread frame from buffer without blocking."""
        frame = self._buffer.get_latest_nowait()
        if frame is not None:
            self._metrics.record_consumer_read()
        return frame

    def get_status(self) -> CameraStatus:
        """Expose current camera status with redacted credentials."""
        current_fps = self._metrics.snapshot().capture_fps
        return self._health.get_status(current_fps=current_fps)

    def get_metrics(self) -> CameraMetrics:
        """Retrieve telemetry metrics."""
        frame_age = self._buffer.get_frame_age_ms()
        return self._metrics.snapshot(current_frame_age_ms=frame_age)

    def reconnect(self) -> bool:
        """Manually trigger stream reconnection."""
        with self._lock:
            if not self._reconnect_policy.should_retry():
                logger.error(
                    "Max RTSP reconnection attempts (%d) exceeded for '%s'",
                    self._reconnect_policy.max_attempts,
                    self._source_id,
                )
                return False

            self._reconnect_policy.record_attempt()
            if self._health.state in (CameraHealthState.STREAMING, CameraHealthState.CONNECTED):
                try:
                    self._health.transition_to(CameraHealthState.DISCONNECTED)
                except Exception:
                    pass

            try:
                self._health.transition_to(CameraHealthState.RECONNECTING)
            except Exception:
                pass

            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

            new_cap = self._open_capture(self._effective_url)
            if new_cap is not None:
                self._cap = new_cap
                self._reconnect_policy.record_success()
                try:
                    self._health.transition_to(CameraHealthState.CONNECTED)
                except Exception:
                    pass
                return True
            else:
                self._reconnect_policy.record_failure()
                return False

    def shutdown(self) -> None:
        """Release OpenCV/FFmpeg resources and terminate worker thread."""
        with self._lock:
            self._stop_event.set()

            if self._worker is not None:
                self._worker.stop(timeout=2.0)
                self._worker = None

            self._buffer.close()

            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

            try:
                self._health.transition_to(CameraHealthState.STOPPED)
            except Exception:
                pass

            logger.info("RTSP camera provider '%s' shut down cleanly", self._source_id)
