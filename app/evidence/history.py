"""Phase 8 Evidence Fusion — Bounded Per-Track Evidence History.

Maintains timestamped, independence-aware observation history per vision track.
Computes identity consistency, detects identity switches, prunes stale observations,
and guarantees bounded memory without cross-track leakage.
"""

from __future__ import annotations

from collections import Counter, deque
from datetime import datetime, timezone
import logging
import threading
import time
from typing import Optional

from app.core.contracts import Track
from app.core.types import (
    FaceQualityLevel,
    LivenessState,
    PadDecision,
    RecognitionState,
    StudentId,
    TemporalLivenessState,
    TrackId,
    TrackState,
)
from app.evidence.policy import EvidenceFusionPolicy
from app.evidence.types import EvidenceSnapshot

logger = logging.getLogger(__name__)


class TrackEvidenceHistory:
    """Bounded, thread-safe observation history for a single vision track."""

    def __init__(
        self,
        track_id: TrackId,
        source_id: str,
        policy: EvidenceFusionPolicy,
    ) -> None:
        self.track_id = track_id
        self.source_id = source_id
        self.policy = policy

        self._lock = threading.RLock()
        self.snapshots: deque[EvidenceSnapshot] = deque(maxlen=policy.max_observations_per_track)

        self.first_seen_mono = time.monotonic()
        self.last_seen_mono = time.monotonic()
        self.last_sample_mono = 0.0
        self.raw_frame_count: int = 0

        # State hysteresis & confirmation memory
        self.is_verified: bool = False
        self.verified_at_mono: float = 0.0
        self.last_verified_student_id: Optional[StudentId] = None
        self.last_verified_student_name: Optional[str] = None
        self.consecutive_contradictions: int = 0
        self.last_spoof_seen_mono: float = 0.0

    def add_snapshot(self, snapshot: EvidenceSnapshot, now_mono: Optional[float] = None) -> bool:
        """Record an observation snapshot.

        Enforces independence-aware temporal downsampling. If frames arrive faster than
        min_observation_interval_seconds, only the latest state is updated rather than
        artificially inflating independent observation count.

        Returns:
            True if this snapshot was accepted as an independent temporal observation.
        """
        now = now_mono if now_mono is not None else time.monotonic()

        with self._lock:
            self.raw_frame_count += 1
            self.last_seen_mono = now

            # Check if this frame is a presentation attack
            is_spoof = (
                snapshot.pad_decision == PadDecision.PRESENTATION_ATTACK
                or snapshot.pad_state == LivenessState.SPOOF
                or snapshot.temporal_state == TemporalLivenessState.TEMPORAL_SPOOF
            )
            if is_spoof:
                self.last_spoof_seen_mono = now

            # Independence-aware temporal sampling check
            time_since_last = now - self.last_sample_mono
            is_independent = (time_since_last >= self.policy.min_observation_interval_seconds) or not self.snapshots

            if is_independent:
                self.snapshots.append(snapshot)
                self.last_sample_mono = now
            else:
                # Replace the latest observation so we preserve the most current frame details
                if self.snapshots:
                    self.snapshots[-1] = snapshot

            # Window eviction: prune observations older than temporal_window_seconds
            window_cutoff = now - self.policy.temporal_window_seconds
            while self.snapshots and self.snapshots[0].monotonic_time < window_cutoff:
                self.snapshots.popleft()

            return is_independent

    @property
    def observation_count(self) -> int:
        """Count of independent temporal observations in the current rolling window."""
        with self._lock:
            return len(self.snapshots)

    @property
    def window_duration_seconds(self) -> float:
        """Span of time covered by current buffered snapshots."""
        with self._lock:
            if len(self.snapshots) < 2:
                return 0.0
            return max(0.0, self.snapshots[-1].monotonic_time - self.snapshots[0].monotonic_time)

    def get_latest_snapshot(self) -> Optional[EvidenceSnapshot]:
        """Return the most recent snapshot in buffer."""
        with self._lock:
            return self.snapshots[-1] if self.snapshots else None

    def get_identity_vote_distribution(self) -> tuple[Optional[StudentId], Optional[str], float, int]:
        """Calculate the dominant candidate student ID and its consistency ratio.

        Returns:
            (dominant_student_id, student_name, consistency_ratio, total_valid_votes)
        """
        with self._lock:
            votes: list[tuple[StudentId, Optional[str]]] = []
            for s in self.snapshots:
                if s.student_id is not None and s.recognition_state in (
                    RecognitionState.CANDIDATE,
                    RecognitionState.IDENTIFIED,
                ):
                    votes.append((s.student_id, s.student_name))

            if not votes:
                return None, None, 0.0, 0

            counter = Counter(sid for sid, _ in votes)
            dominant_id, count = counter.most_common(1)[0]
            consistency = count / len(votes)

            # Find display name
            dom_name = next((name for sid, name in votes if sid == dominant_id and name), str(dominant_id))

            return dominant_id, dom_name, consistency, len(votes)

    def check_identity_switch(self, incoming_id: Optional[StudentId], now_mono: float) -> bool:
        """Detect whether an incoming identity constitutes an unauthorized or abrupt switch.

        Requires contradiction_threshold consecutive mismatches before allowing a verified
        identity to switch to another candidate.
        """
        with self._lock:
            if not self.is_verified or self.last_verified_student_id is None:
                return False

            if incoming_id is None:
                return False

            if incoming_id != self.last_verified_student_id:
                self.consecutive_contradictions += 1
                if self.consecutive_contradictions < self.policy.contradiction_threshold:
                    return True  # Block the switch
                else:
                    logger.info(
                        "Track %s re-identified from %s to %s after %d contradictions",
                        self.track_id,
                        self.last_verified_student_id,
                        incoming_id,
                        self.consecutive_contradictions,
                    )
                    self.consecutive_contradictions = 0
                    return False
            else:
                self.consecutive_contradictions = 0
                return False

    def mark_verified(self, student_id: StudentId, student_name: Optional[str], now_mono: float) -> None:
        """Record positive verification state."""
        with self._lock:
            self.is_verified = True
            self.verified_at_mono = now_mono
            self.last_verified_student_id = student_id
            self.last_verified_student_name = student_name
            self.consecutive_contradictions = 0

    def mark_unverified(self) -> None:
        """Revoke verified status."""
        with self._lock:
            self.is_verified = False


class EvidenceHistoryManager:
    """Manages active TrackEvidenceHistory instances across camera sources."""

    def __init__(self, policy: EvidenceFusionPolicy) -> None:
        self.policy = policy
        self._lock = threading.RLock()
        self._histories: dict[tuple[str, TrackId], TrackEvidenceHistory] = {}
        self._last_cleanup_mono = time.monotonic()

    def get_or_create(self, track_id: TrackId, source_id: str = "default") -> TrackEvidenceHistory:
        """Retrieve or initialize bounded history for a track."""
        key = (source_id, track_id)
        with self._lock:
            if key not in self._histories:
                self._histories[key] = TrackEvidenceHistory(
                    track_id=track_id,
                    source_id=source_id,
                    policy=self.policy,
                )
            return self._histories[key]

    def prune_dead_tracks(self, active_track_ids: set[TrackId], source_id: str = "default") -> int:
        """Evict histories for tracks that are no longer being tracked by the vision tracker."""
        with self._lock:
            to_remove = [
                key for key in self._histories
                if key[0] == source_id and key[1] not in active_track_ids
            ]
            for key in to_remove:
                del self._histories[key]
            return len(to_remove)

    def prune_expired(self, max_idle_seconds: float = 30.0, now_mono: Optional[float] = None) -> int:
        """Purge tracks that have been idle without updates longer than max_idle_seconds."""
        now = now_mono if now_mono is not None else time.monotonic()
        with self._lock:
            to_remove = [
                key for key, hist in self._histories.items()
                if (now - hist.last_seen_mono) > max_idle_seconds
            ]
            for key in to_remove:
                del self._histories[key]
            return len(to_remove)

    def clear(self) -> None:
        """Clear all track histories."""
        with self._lock:
            self._histories.clear()
