"""Thread-safe latest-face buffer.

Single-slot bounded buffer for FaceAnalysisResult objects. Mirrors the
LatestTrackingBuffer and LatestDetectionBuffer patterns: if downstream
inference (e.g. Phase 5 liveness or Phase 6 recognition) is slower,
older face analysis results are overwritten rather than queued.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

from app.core.contracts import FaceAnalysisResult

logger = logging.getLogger(__name__)


class LatestFaceBuffer:
    """Thread-safe, bounded, single-slot latest-face buffer.

    Stores only the newest ``FaceAnalysisResult`` — if downstream consumers
    are slower than the face engine, stale results are atomically overwritten.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)

        self._result: Optional[FaceAnalysisResult] = None
        self._has_new_result: bool = False
        self._is_closed: bool = False

        self._total_put: int = 0
        self._total_dropped: int = 0
        self._total_consumed: int = 0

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

    def put(self, result: FaceAnalysisResult) -> bool:
        """Atomically place a new FaceAnalysisResult into the buffer."""
        with self._not_empty:
            if self._is_closed:
                return False

            self._total_put += 1
            if self._has_new_result:
                self._total_dropped += 1

            self._result = result
            self._has_new_result = True
            self._not_empty.notify_all()
            return True

    def get(
        self,
        timeout: Optional[float] = None,
        wait_for_new: bool = False,
    ) -> Optional[FaceAnalysisResult]:
        """Retrieve the latest FaceAnalysisResult from the buffer."""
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
                        assert end_time is not None
                        remaining = end_time - time.monotonic()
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

    def get_latest_nowait(self) -> Optional[FaceAnalysisResult]:
        """Retrieve latest result immediately without blocking."""
        return self.get(timeout=0.0, wait_for_new=False)

    def peek(self) -> Optional[FaceAnalysisResult]:
        """View the current result without marking it as consumed."""
        with self._lock:
            return self._result

    def close(self) -> None:
        """Close the buffer and wake up any waiting consumers."""
        with self._not_empty:
            self._is_closed = True
            self._not_empty.notify_all()

    def clear(self) -> None:
        """Reset buffer state."""
        with self._not_empty:
            self._result = None
            self._has_new_result = False
