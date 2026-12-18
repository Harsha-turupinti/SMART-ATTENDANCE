"""Track-aware temporal identity aggregation.

Maintains bounded rolling histories of RecognitionResult observations per TrackId,
performs temporal consensus voting, detects identity switches/instability, manages
stale expirations, and guarantees clean lifecycle cleanup when vision tracks terminate.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import logging
import threading
import time
from typing import Optional

from app.core.contracts import RecognitionResult
from app.core.types import RecognitionState, StudentId, TrackId

logger = logging.getLogger(__name__)


class TrackIdentityHistory:
    """Bounded temporal identity history for a single vision track."""

    def __init__(
        self,
        track_id: TrackId,
        max_observations: int = 30,
        window_duration_seconds: float = 5.0,
    ) -> None:
        self.track_id = track_id
        self.max_observations = max_observations
        self.window_duration_seconds = window_duration_seconds

        self.observations: deque[RecognitionResult] = deque(maxlen=max_observations)
        self.timestamps: deque[float] = deque(maxlen=max_observations)

        self.first_seen_mono = time.monotonic()
        self.last_seen_mono = time.monotonic()

        self.current_state = RecognitionState.NOT_EVALUATED
        self.confirmed_student_id: Optional[StudentId] = None
        self.confirmed_student_name: Optional[str] = None
        self.consecutive_matches: int = 0
        self.last_candidate_id: Optional[StudentId] = None

    def add_observation(self, result: RecognitionResult, now_mono: float) -> None:
        """Add a recognition observation and prune timestamps outside window."""
        self.observations.append(result)
        self.timestamps.append(now_mono)
        self.last_seen_mono = now_mono

        # Prune entries older than window_duration_seconds
        while len(self.timestamps) > 1 and (now_mono - self.timestamps[0]) > self.window_duration_seconds:
            self.timestamps.popleft()
            self.observations.popleft()


class TrackIdentityTracker:
    """Production tracker for aggregating recognition observations over time per track."""

    def __init__(
        self,
        temporal_confirmation_count: int = 3,
        window_duration_seconds: float = 5.0,
        stale_timeout_seconds: float = 30.0,
        max_history_per_track: int = 30,
        required_confirmations: Optional[int] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._tracks: dict[TrackId, TrackIdentityHistory] = {}
        count = required_confirmations if required_confirmations is not None else temporal_confirmation_count
        self.temporal_confirmation_count = max(1, count)
        self.window_duration_seconds = max(0.5, window_duration_seconds)
        self.stale_timeout_seconds = max(1.0, stale_timeout_seconds)
        self.max_history_per_track = max(5, max_history_per_track)

    def update(
        self,
        track_id: TrackId,
        fresh_result: RecognitionResult,
        now_mono: Optional[float] = None,
    ) -> RecognitionResult:
        """Update track history with a fresh frame recognition result and resolve consensus.

        Args:
            track_id: Track identifier.
            fresh_result: RecognitionResult produced for current frame.
            now_mono: Optional monotonic timestamp.

        Returns:
            Consensus-aggregated RecognitionResult for this track.
        """
        now = now_mono if now_mono is not None else time.monotonic()

        with self._lock:
            if track_id not in self._tracks:
                self._tracks[track_id] = TrackIdentityHistory(
                    track_id=track_id,
                    max_observations=self.max_history_per_track,
                    window_duration_seconds=self.window_duration_seconds,
                )

            history = self._tracks[track_id]
            history.add_observation(fresh_result, now)

            # Evaluate state transitions
            if fresh_result.state in (RecognitionState.SKIPPED, RecognitionState.INSUFFICIENT_QUALITY):
                # Do not disrupt existing confirmed identity on temporary low-quality frames
                if history.current_state == RecognitionState.IDENTIFIED:
                    return fresh_result.model_copy(
                        update={
                            "student_id": history.confirmed_student_id,
                            "student_name": history.confirmed_student_name,
                            "state": RecognitionState.IDENTIFIED,
                            "reason": f"Holding identified state ({fresh_result.reason})",
                        }
                    )
                return fresh_result

            # 1. If track is already IDENTIFIED, check for identity retention (jitter resistance)
            if history.current_state == RecognitionState.IDENTIFIED and history.confirmed_student_id is not None:
                if fresh_result.student_id == history.confirmed_student_id:
                    history.consecutive_matches += 1
                    return fresh_result.model_copy(
                        update={
                            "state": RecognitionState.IDENTIFIED,
                            "is_recognized": True,
                            "student_id": history.confirmed_student_id,
                            "student_name": history.confirmed_student_name or fresh_result.student_name,
                            "reason": f"Maintained identity {history.confirmed_student_id} ({history.consecutive_matches} hits)",
                        }
                    )
                else:
                    # Transient mismatch: verify majority in recent history window
                    recent_ids = [obs.student_id for obs in history.observations if obs.student_id is not None]
                    confirmed_count = recent_ids.count(history.confirmed_student_id)
                    if confirmed_count >= max(1, len(recent_ids) // 2):
                        # Retain confirmed identity (jitter suppression)
                        return fresh_result.model_copy(
                            update={
                                "state": RecognitionState.IDENTIFIED,
                                "is_recognized": True,
                                "student_id": history.confirmed_student_id,
                                "student_name": history.confirmed_student_name,
                                "reason": f"Maintained identity {history.confirmed_student_id} via window consensus ({confirmed_count}/{len(recent_ids)})",
                            }
                        )
                    else:
                        # Mismatches dominate: revert to CANDIDATE
                        history.current_state = RecognitionState.CANDIDATE
                        history.confirmed_student_id = None
                        history.confirmed_student_name = None
                        history.consecutive_matches = 1
                        history.last_candidate_id = fresh_result.student_id

            if fresh_result.state == RecognitionState.UNKNOWN:
                history.consecutive_matches = 0
                history.last_candidate_id = None
                history.current_state = RecognitionState.UNKNOWN
                return fresh_result.model_copy(update={"is_recognized": False})

            if fresh_result.state == RecognitionState.AMBIGUOUS:
                history.consecutive_matches = 0
                history.last_candidate_id = None
                history.current_state = RecognitionState.AMBIGUOUS
                return fresh_result.model_copy(update={"is_recognized": False})

            if fresh_result.state == RecognitionState.CANDIDATE:
                candidate_id = fresh_result.student_id
                if candidate_id == history.last_candidate_id:
                    history.consecutive_matches += 1
                else:
                    history.consecutive_matches = 1
                    history.last_candidate_id = candidate_id

                # Temporal consensus reached
                if history.consecutive_matches >= self.temporal_confirmation_count:
                    history.current_state = RecognitionState.IDENTIFIED
                    history.confirmed_student_id = candidate_id
                    history.confirmed_student_name = fresh_result.student_name

                    # Promote result state to IDENTIFIED
                    return fresh_result.model_copy(
                        update={
                            "state": RecognitionState.IDENTIFIED,
                            "is_recognized": True,
                            "reason": (
                                f"Identified {fresh_result.student_name or fresh_result.student_id} after "
                                f"{history.consecutive_matches} consistent observations"
                            ),
                        }
                    )
                else:
                    history.current_state = RecognitionState.CANDIDATE
                    return fresh_result.model_copy(
                        update={
                            "state": RecognitionState.CANDIDATE,
                            "is_recognized": False,
                            "reason": (
                                f"Candidate match ({history.consecutive_matches}/"
                                f"{self.temporal_confirmation_count} observations). "
                                f"Awaiting temporal consensus ({history.consecutive_matches}/"
                                f"{self.temporal_confirmation_count})"
                            ),
                        }
                    )

            return fresh_result

    @property
    def active_track_ids(self) -> set[TrackId]:
        """Set of active track IDs currently retained in memory."""
        with self._lock:
            return set(self._tracks.keys())

    def check_stale(self, track_id: TrackId, now_mono: Optional[float] = None) -> bool:
        """Check if an existing track identity has become stale."""
        now = now_mono if now_mono is not None else time.monotonic()
        with self._lock:
            history = self._tracks.get(track_id)
            if history is not None and (now - history.last_seen_mono) > self.stale_timeout_seconds:
                history.current_state = RecognitionState.STALE
                return True
        return False

    def get_track_history(self, track_id: TrackId) -> Optional[TrackIdentityHistory]:
        """Return history object for track if present."""
        with self._lock:
            return self._tracks.get(track_id)

    def get_history(self, track_id: TrackId) -> Optional[TrackIdentityHistory]:
        """Alias for get_track_history."""
        return self.get_track_history(track_id)

    def expire_track(self, track_id: TrackId) -> None:
        """Release all history and memory for a terminated track."""
        with self._lock:
            if track_id in self._tracks:
                del self._tracks[track_id]
                logger.debug("Expired track identity history for TrackId(%s)", track_id)

    def prune_dead_tracks(self, active_track_ids: set[TrackId]) -> None:
        """Prune tracks that are no longer active in the vision tracker."""
        with self._lock:
            current_ids = set(self._tracks.keys())
            dead_ids = current_ids - active_track_ids
            for tid in dead_ids:
                del self._tracks[tid]
            if dead_ids:
                logger.debug("Pruned %d dead track(s) from identity tracker", len(dead_ids))

    def clear(self) -> None:
        """Clear all track histories."""
        with self._lock:
            self._tracks.clear()
