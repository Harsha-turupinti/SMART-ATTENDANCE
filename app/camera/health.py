"""Camera lifecycle health tracking and state management.

Implements the camera state machine:
INITIALIZING -> CONNECTING -> CONNECTED -> STREAMING -> DISCONNECTED -> RECONNECTING -> FAILED -> STOPPED.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Optional

from app.core.contracts import CameraStatus
from app.core.exceptions import InvalidStateTransition
from app.core.types import CameraHealthState

logger = logging.getLogger(__name__)


# Valid camera state transitions table
VALID_CAMERA_TRANSITIONS: dict[CameraHealthState, set[CameraHealthState]] = {
    CameraHealthState.STOPPED: {
        CameraHealthState.INITIALIZING,
        CameraHealthState.CONNECTING,
    },
    CameraHealthState.INITIALIZING: {
        CameraHealthState.CONNECTING,
        CameraHealthState.CONNECTED,
        CameraHealthState.FAILED,
        CameraHealthState.STOPPED,
    },
    CameraHealthState.CONNECTING: {
        CameraHealthState.CONNECTED,
        CameraHealthState.STREAMING,
        CameraHealthState.DISCONNECTED,
        CameraHealthState.FAILED,
        CameraHealthState.STOPPED,
    },
    CameraHealthState.CONNECTED: {
        CameraHealthState.STREAMING,
        CameraHealthState.DISCONNECTED,
        CameraHealthState.FAILED,
        CameraHealthState.STOPPED,
    },
    CameraHealthState.STREAMING: {
        CameraHealthState.DISCONNECTED,
        CameraHealthState.FAILED,
        CameraHealthState.STOPPED,
        CameraHealthState.STREAMING,  # Re-asserting streaming
    },
    CameraHealthState.DISCONNECTED: {
        CameraHealthState.RECONNECTING,
        CameraHealthState.CONNECTING,
        CameraHealthState.FAILED,
        CameraHealthState.STOPPED,
    },
    CameraHealthState.RECONNECTING: {
        CameraHealthState.CONNECTED,
        CameraHealthState.STREAMING,
        CameraHealthState.DISCONNECTED,
        CameraHealthState.FAILED,
        CameraHealthState.STOPPED,
    },
    CameraHealthState.FAILED: {
        CameraHealthState.INITIALIZING,
        CameraHealthState.CONNECTING,
        CameraHealthState.STOPPED,
    },
}


class CameraHealthTracker:
    """Thread-safe lifecycle state machine and health status tracker for camera sources."""

    def __init__(
        self,
        source_id: str = "camera_0",
        resolution: tuple[int, int] = (0, 0),
        target_fps: float = 30.0,
    ) -> None:
        self._source_id = source_id
        self._resolution = resolution
        self._target_fps = target_fps
        self._lock = threading.Lock()

        self._state: CameraHealthState = CameraHealthState.STOPPED
        self._error_message: str = ""
        self._start_time: Optional[float] = None
        self._last_frame_time: Optional[datetime] = None
        self._frames_captured: int = 0
        self._frames_dropped: int = 0
        self._read_failures: int = 0
        self._reconnect_count: int = 0

    @property
    def state(self) -> CameraHealthState:
        """Current health state."""
        with self._lock:
            return self._state

    @property
    def is_connected(self) -> bool:
        """Whether the camera is currently connected or actively streaming."""
        with self._lock:
            return self._state in (
                CameraHealthState.CONNECTED,
                CameraHealthState.STREAMING,
            )

    @property
    def is_streaming(self) -> bool:
        """Whether the camera is actively streaming frames."""
        with self._lock:
            return self._state == CameraHealthState.STREAMING

    @property
    def error_message(self) -> str:
        """Latest error message, if any."""
        with self._lock:
            return self._error_message

    def transition_to(
        self,
        target_state: CameraHealthState,
        error_message: str = "",
    ) -> None:
        """Attempt to transition the camera to a new health state.

        Args:
            target_state: The desired destination state.
            error_message: Optional context/error description.

        Raises:
            InvalidStateTransition: If transition is not allowed by state machine.
        """
        with self._lock:
            if target_state not in VALID_CAMERA_TRANSITIONS.get(self._state, set()):
                msg = f"Invalid camera state transition: {self._state.value} -> {target_state.value}"
                logger.error(msg)
                raise InvalidStateTransition(
                    current_state=self._state.value,
                    target_state=target_state.value,
                    message=msg,
                )

            old_state = self._state
            self._state = target_state
            if error_message:
                self._error_message = error_message
            elif target_state in (
                CameraHealthState.CONNECTED,
                CameraHealthState.STREAMING,
            ):
                self._error_message = ""

            if target_state == CameraHealthState.INITIALIZING:
                self._start_time = time.monotonic()
            elif target_state == CameraHealthState.RECONNECTING:
                self._reconnect_count += 1
            elif target_state == CameraHealthState.STOPPED:
                self._start_time = None

            logger.info(
                "Camera '%s' state transition: %s -> %s%s",
                self._source_id,
                old_state.value,
                target_state.value,
                f" ({error_message})" if error_message else "",
            )

    def record_frame(self, timestamp: datetime) -> None:
        """Record a successful frame acquisition."""
        with self._lock:
            self._frames_captured += 1
            self._last_frame_time = timestamp
            if self._state == CameraHealthState.CONNECTED:
                self._state = CameraHealthState.STREAMING

    def record_read_failure(self, error: str = "Frame read failed") -> None:
        """Record a failed frame read attempt."""
        with self._lock:
            self._read_failures += 1
            self._error_message = error

    def record_dropped_frames(self, count: int = 1) -> None:
        """Record dropped frames."""
        with self._lock:
            self._frames_dropped += count

    def set_resolution(self, resolution: tuple[int, int]) -> None:
        """Update reported resolution."""
        with self._lock:
            self._resolution = resolution

    def get_status(self, current_fps: float = 0.0) -> CameraStatus:
        """Produce a CameraStatus snapshot.

        Args:
            current_fps: Current measured FPS to report.

        Returns:
            Immutable CameraStatus model.
        """
        with self._lock:
            uptime = (
                max(0.0, time.monotonic() - self._start_time)
                if self._start_time is not None
                else 0.0
            )

            return CameraStatus(
                is_connected=self._state in (
                    CameraHealthState.CONNECTED,
                    CameraHealthState.STREAMING,
                ),
                source_id=self._source_id,
                resolution=self._resolution,
                fps=current_fps if current_fps > 0 else self._target_fps,
                frames_captured=self._frames_captured,
                last_frame_timestamp=self._last_frame_time,
                error_message=self._error_message,
                health_state=self._state,
                uptime_seconds=round(uptime, 2),
                frames_dropped=self._frames_dropped,
                read_failures=self._read_failures,
                reconnect_count=self._reconnect_count,
            )
