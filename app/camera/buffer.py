"""Thread-safe latest-frame buffer.

Ensures real-time low-latency performance by holding strictly the newest
captured frame. When capture rate exceeds consumption rate, stale frames
are atomically overwritten rather than queued indefinitely.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Optional

from app.core.contracts import Frame

logger = logging.getLogger(__name__)


class LatestFrameBuffer:
    """Thread-safe, bounded, single-slot latest-frame buffer.

    In real-time computer vision, queueing multiple frames causes growing
    latency behind slow AI inference (YOLO, tracking, recognition). By keeping
    only the latest frame (size 1), the downstream pipeline always processes
    the most recent data with zero accumulated delay.

    Attributes:
        capacity: Maximum number of frames stored (always 1 for latest-frame strategy).
    """

    def __init__(self, capacity: int = 1) -> None:
        if capacity < 1:
            raise ValueError(f"Buffer capacity must be >= 1, got {capacity}")
        self._capacity = capacity
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)

        self._frame: Optional[Frame] = None
        self._has_new_frame: bool = False
        self._is_closed: bool = False

        self._total_put: int = 0
        self._total_dropped: int = 0
        self._total_consumed: int = 0

    @property
    def capacity(self) -> int:
        """Capacity of the buffer."""
        return self._capacity

    @property
    def is_empty(self) -> bool:
        """Whether the buffer currently holds no frame."""
        with self._lock:
            return self._frame is None

    @property
    def is_closed(self) -> bool:
        """Whether the buffer has been closed for shutdown."""
        with self._lock:
            return self._is_closed

    @property
    def has_new_frame(self) -> bool:
        """Whether a frame has arrived that has not yet been consumed."""
        with self._lock:
            return self._has_new_frame

    @property
    def total_put(self) -> int:
        """Cumulative count of frames pushed to the buffer."""
        with self._lock:
            return self._total_put

    @property
    def total_dropped(self) -> int:
        """Cumulative count of frames overwritten before consumption."""
        with self._lock:
            return self._total_dropped

    @property
    def total_consumed(self) -> int:
        """Cumulative count of frames retrieved by consumer."""
        with self._lock:
            return self._total_consumed

    def put(self, frame: Frame) -> bool:
        """Atomically place a new frame into the buffer, overwriting any stale frame.

        Args:
            frame: The newly captured Frame.

        Returns:
            True if placed successfully, False if buffer is closed.
        """
        with self._not_empty:
            if self._is_closed:
                return False

            self._total_put += 1
            if self._has_new_frame:
                # An unconsumed frame was already present and is being overwritten
                self._total_dropped += 1

            self._frame = frame
            self._has_new_frame = True
            self._not_empty.notify_all()
            return True

    def get(
        self,
        timeout: Optional[float] = None,
        wait_for_new: bool = False,
    ) -> Optional[Frame]:
        """Retrieve the latest frame from the buffer.

        Args:
            timeout: Maximum seconds to wait if waiting for a frame.
                     None means wait indefinitely (if wait_for_new or empty).
                     0.0 means non-blocking.
            wait_for_new: If True, blocks until a NEW (unconsumed) frame arrives.
                          If False and a frame is present, returns it immediately.

        Returns:
            The newest Frame, or None if timeout expired or buffer is empty/closed.
        """
        with self._not_empty:
            # Determine if we need to wait
            need_to_wait = (wait_for_new and not self._has_new_frame) or (self._frame is None)

            if need_to_wait and not self._is_closed:
                if timeout is not None and timeout <= 0.0:
                    # Non-blocking request with condition unmet
                    return None

                end_time = (time.monotonic() + timeout) if timeout is not None else None
                while (
                    ((wait_for_new and not self._has_new_frame) or (self._frame is None))
                    and not self._is_closed
                ):
                    if timeout is not None:
                        remaining = end_time - time.monotonic() # type: ignore
                        if remaining <= 0:
                            return None
                        self._not_empty.wait(timeout=remaining)
                    else:
                        self._not_empty.wait()

            if self._frame is None or self._is_closed:
                return None

            frame = self._frame
            if self._has_new_frame:
                self._total_consumed += 1
                self._has_new_frame = False

            return frame

    def get_latest_nowait(self) -> Optional[Frame]:
        """Retrieve latest frame immediately without blocking."""
        return self.get(timeout=0.0, wait_for_new=False)

    def peek(self) -> Optional[Frame]:
        """View the current frame without marking it as consumed."""
        with self._lock:
            return self._frame

    def get_frame_age_ms(self) -> float:
        """Return the age in milliseconds of the frame currently in the buffer.

        Returns:
            Age in ms if a frame is present, or 0.0 if empty.
        """
        with self._lock:
            if self._frame is None:
                return 0.0
            now = datetime.now(timezone.utc)
            ts = (
                self._frame.timestamp
                if self._frame.timestamp.tzinfo is not None
                else self._frame.timestamp.replace(tzinfo=timezone.utc)
            )
            return max(0.0, (now - ts).total_seconds() * 1000.0)

    def clear(self) -> None:
        """Clear stored frame and reset unconsumed status."""
        with self._lock:
            self._frame = None
            self._has_new_frame = False

    def close(self) -> None:
        """Close the buffer and wake up any waiting consumers."""
        with self._not_empty:
            self._is_closed = True
            self._not_empty.notify_all()
