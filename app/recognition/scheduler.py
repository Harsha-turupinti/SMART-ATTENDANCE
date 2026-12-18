"""Track-aware recognition scheduler.

Throttles recognition frequency for confirmed, stable tracks while ensuring new,
ambiguous, or candidate tracks receive frequent evaluations. Preserves camera pipeline
responsiveness and bounds CPU/GPU utilization in crowded classroom environments.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional

from app.core.contracts import FaceDetection, FaceQuality
from app.core.types import RecognitionState, TrackId

logger = logging.getLogger(__name__)


class RecognitionScheduler:
    """Manages per-track evaluation cadence to prevent unnecessary inference."""

    def __init__(
        self,
        schedule_interval_frames: int = 5,
        min_quality_score: float = 0.50,
    ) -> None:
        self._lock = threading.RLock()
        self.schedule_interval_frames = max(1, schedule_interval_frames)
        self.min_quality_score = min_quality_score

        self._last_eval_frame: dict[TrackId, int] = {}
        self._eval_count: dict[TrackId, int] = {}

    def should_evaluate(
        self,
        track_id: Optional[TrackId],
        frame_id: int,
        quality: Optional[FaceQuality],
        current_state: Optional[RecognitionState] = None,
    ) -> tuple[bool, str]:
        """Determine whether recognition should run for this face observation.

        Args:
            track_id: Vision track identifier (or None for untracked face).
            frame_id: Frame sequence number.
            quality: Face quality assessment from Phase 4.
            current_state: Current temporal recognition state if already tracked.

        Returns:
            Tuple of (should_run: bool, reason: str).
        """
        # Untracked face: evaluate if quality is acceptable
        if track_id is None:
            if quality is not None and not quality.is_usable:
                return False, "Untracked face quality insufficient"
            return True, "Untracked face"

        # Quality gating check
        if quality is not None:
            if not quality.is_usable:
                return False, "Face quality flagged unusable"
            q_score = getattr(quality, "overall_score", None) or getattr(quality, "score", 0.0)
            if q_score < self.min_quality_score:
                return False, f"Quality score {q_score:.2f} < threshold {self.min_quality_score:.2f}"

        with self._lock:
            last_frame = self._last_eval_frame.get(track_id)
            evals = self._eval_count.get(track_id, 0)

            # 1. New track with few evaluations: run eagerly to identify quickly
            if last_frame is None or evals < 3:
                return True, f"New track evaluation ({evals + 1}/3)"

            # 2. Candidate state: evaluate continuously to accumulate temporal consensus
            if current_state == RecognitionState.CANDIDATE:
                return True, "Candidate track gathering temporal consensus"

            # 3. Ambiguous / Unknown: evaluate every 2-3 frames to resolve
            if current_state in (RecognitionState.AMBIGUOUS, RecognitionState.UNKNOWN):
                if (frame_id - last_frame) >= 2:
                    return True, f"Retrying {current_state.value} track"
                return False, f"Throttled {current_state.value} retry"

            # 4. Confirmed IDENTIFIED state: throttle according to schedule_interval_frames
            if current_state == RecognitionState.IDENTIFIED:
                if (frame_id - last_frame) >= self.schedule_interval_frames:
                    return True, "Periodic re-verification for confirmed identity"
                return False, f"Throttled confirmed track (cadence={self.schedule_interval_frames} frames)"

            # Default: run if interval has elapsed
            if (frame_id - last_frame) >= self.schedule_interval_frames:
                return True, "Scheduled evaluation interval elapsed"

            return False, "Scheduled interval not reached"

    def record_evaluation(self, track_id: Optional[TrackId], frame_id: int) -> None:
        """Record that an evaluation was executed for this track."""
        if track_id is None:
            return
        with self._lock:
            self._last_eval_frame[track_id] = frame_id
            self._eval_count[track_id] = self._eval_count.get(track_id, 0) + 1

    def expire_track(self, track_id: TrackId) -> None:
        """Release scheduler records when track terminates."""
        with self._lock:
            self._last_eval_frame.pop(track_id, None)
            self._eval_count.pop(track_id, None)

    def prune_dead_tracks(self, active_track_ids: set[TrackId]) -> None:
        """Prune tracks no longer active."""
        with self._lock:
            for tid in set(self._last_eval_frame.keys()) - active_track_ids:
                self._last_eval_frame.pop(tid, None)
                self._eval_count.pop(tid, None)

    def clear(self) -> None:
        """Clear all scheduler tracking state."""
        with self._lock:
            self._last_eval_frame.clear()
            self._eval_count.clear()
