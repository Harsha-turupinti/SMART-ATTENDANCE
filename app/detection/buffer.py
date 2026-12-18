"""Thread-safe latest-detection buffer.

Single-slot bounded buffer for DetectionResult objects. Mirrors the
LatestFrameBuffer pattern from Phase 1: if detection is slower than
camera capture, results are overwritten rather than queued, preserving
real-time freshness.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Optional

from app.core.contracts import DetectionResult

logger = logging.getLogger(__name__)


class LatestDetectionBuffer:
    """Thread-safe, bounded, single-slot latest-detection buffer.

    Identical threading pattern to ``LatestFrameBuffer``. Stores only the
    newest ``DetectionResult`` — if the consumer (Phase 3 tracker) is slower
    than the detector, stale results are atomically overwritten.

    Attributes:
        capacity: Always 1; exposed for symmetry with LatestFrameBuffer.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)

        self._result: Optional[DetectionResult] = None
        self._has_new_result: bool = False
        self._is_closed: bool = False

        self._total_put: int = 0
        self._total_dropped: int = 0
        self._total_consumed: int = 0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def capacity(self) -> int:
        """Buffer capacity (always 1)."""
        return 1

    @property
    def is_empty(self) -> bool:
        """Whether the buffer holds no result."""
        with self._lock:
            return self._result is None

    @property
    def is_closed(self) -> bool:
        """Whether the buffer is closed for shutdown."""
        with self._lock:
            return self._is_closed

    @property
    def has_new_result(self) -> bool:
        """Whether a result has arrived that has not yet been consumed."""
        with self._lock:
            return self._has_new_result

    @property
    def total_put(self) -> int:
        """Cumulative count of results pushed to the buffer."""
        with self._lock:
            return self._total_put

    @property
    def total_dropped(self) -> int:
        """Cumulative count of results overwritten before consumption."""
        with self._lock:
            return self._total_dropped

    @property
    def total_consumed(self) -> int:
        """Cumulative count of results retrieved by consumer."""
        with self._lock:
            return self._total_consumed

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def put(self, result: DetectionResult) -> bool:
        """Atomically place a new DetectionResult into the buffer.

        Overwrites any unconsumed result. Returns False if the buffer is closed.

        Args:
            result: The newly produced DetectionResult.

        Returns:
            True if placed successfully, False if buffer is closed.
        """
        with self._not_empty:
            if self._is_closed:
                return False

            self._total_put += 1
            if self._has_new_result:
                # Unconsumed result is being overwritten
                self._total_dropped += 1

            self._result = result
            self._has_new_result = True
            self._not_empty.notify_all()
            return True

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get(
        self,
        timeout: Optional[float] = None,
        wait_for_new: bool = False,
    ) -> Optional[DetectionResult]:
        """Retrieve the latest DetectionResult from the buffer.

        Args:
            timeout: Maximum seconds to wait. None = indefinite, 0.0 = non-blocking.
            wait_for_new: If True, blocks until a NEW (unconsumed) result arrives.

        Returns:
            The newest DetectionResult, or None if timeout expired or closed.
        """
        with self._not_empty:
            need_to_wait = (wait_for_new and not self._has_new_result) or (self._result is None)

            if need_to_wait and not self._is_closed:
                if timeout is not None and timeout <= 0.0:
                    return None

                end_time = (time.monotonic() + timeout) if timeout is not None else None
                while (
                    ((wait_for_new and not self._has_new_result) or (self._result is None))
                    and not self._is_closed
                ):
                    if timeout is not None:
                        remaining = end_time - time.monotonic()  # type: ignore[operator]
                        if remaining <= 0:
                            return None
                        self._not_empty.wait(timeout=remaining)
                    else:
                        self._not_empty.wait()

            if self._result is None or self._is_closed:
                return None

            result = self._result
            if self._has_new_result:
                self._total_consumed += 1
                self._has_new_result = False

            return result

    def get_latest_nowait(self) -> Optional[DetectionResult]:
        """Retrieve latest result immediately without blocking."""
        return self.get(timeout=0.0, wait_for_new=False)

    def peek(self) -> Optional[DetectionResult]:
        """View the current result without marking it as consumed."""
        with self._lock:
            return self._result

    def get_result_age_ms(self) -> float:
        """Return the age in milliseconds of the result currently in the buffer.

        Returns:
            Age in ms relative to result.timestamp, or 0.0 if empty.
        """
        with self._lock:
            if self._result is None:
                return 0.0
            now = datetime.now(timezone.utc)
            ts = (
                self._result.timestamp
                if self._result.timestamp.tzinfo is not None
                else self._result.timestamp.replace(tzinfo=timezone.utc)
            )
            return max(0.0, (now - ts).total_seconds() * 1000.0)

    def clear(self) -> None:
        """Clear stored result and reset unconsumed flag."""
        with self._lock:
            self._result = None
            self._has_new_result = False

    def close(self) -> None:
        """Close the buffer and wake up any waiting consumers."""
        with self._not_empty:
            self._is_closed = True
            self._not_empty.notify_all()
