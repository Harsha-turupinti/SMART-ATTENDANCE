"""Unit tests for Phase 8 Per-Track Temporal Evidence History.

Verifies:
  - Bounded memory guarantees (deque limit).
  - Independence-aware temporal downsampling (burst protection).
  - Rolling window time-based eviction.
  - Multi-candidate identity voting and consensus ratio calculation.
  - Identity switch blocking and re-identification threshold.
  - EvidenceHistoryManager multi-track isolation and dead-track eviction.
"""

from __future__ import annotations

from datetime import datetime, timezone
import pytest
import time

from app.config.schema import EvidenceConfig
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
from app.evidence.history import EvidenceHistoryManager, TrackEvidenceHistory
from app.evidence.policy import EvidenceFusionPolicy
from app.evidence.types import EvidenceSnapshot


def _make_snap(
    track_id: int = 1,
    student_id: str | None = "ST001",
    student_name: str | None = "Alice",
    recognition_state: RecognitionState = RecognitionState.IDENTIFIED,
    mono_time: float = 0.0,
) -> EvidenceSnapshot:
    return EvidenceSnapshot(
        monotonic_time=mono_time,
        wall_time=datetime.now(timezone.utc),
        track_id=TrackId(track_id),
        student_id=StudentId(student_id) if student_id else None,
        student_name=student_name,
        recognition_state=recognition_state,
        similarity=0.92,
        margin=0.3,
        is_usable_quality=True,
        quality_score=0.88,
        quality_level=FaceQualityLevel.GOOD,
        pad_decision=PadDecision.BONA_FIDE,
        pad_score=0.95,
        pad_state=LivenessState.LIVE,
        temporal_state=TemporalLivenessState.TEMPORAL_LIVE,
        temporal_live_score=0.93,
        temporal_spoof_score=0.0,
        temporal_stability=1.0,
        track_state=TrackState.CONFIRMED,
        track_age_frames=10,
    )


class TestTrackEvidenceHistory:
    """Test suite for TrackEvidenceHistory."""

    def setup_method(self) -> None:
        self.config = EvidenceConfig(
            min_observation_interval_seconds=0.10,
            temporal_window_seconds=2.0,
            max_observations_per_track=10,
            contradiction_threshold=3,
        )
        self.policy = EvidenceFusionPolicy(self.config)
        self.history = TrackEvidenceHistory(TrackId(1), "cam_01", self.policy)

    def test_burst_frames_do_not_inflate_observation_count(self) -> None:
        """Video frames arriving every 33ms update latest snapshot without inflating count."""
        base_t = 100.0
        # 10 burst frames spaced by 5ms (45ms total < 100ms interval)
        for i in range(10):
            t = base_t + i * 0.005
            accepted = self.history.add_snapshot(_make_snap(mono_time=t), now_mono=t)
            if i == 0:
                assert accepted is True
            else:
                # Arrived too soon after previous sample -> merged into latest
                assert accepted is False

        # Only 1 independent observation should be recorded
        assert self.history.observation_count == 1
        # Raw frame count is faithfully tracked
        assert self.history.raw_frame_count == 10

    def test_independent_observations_accumulate(self) -> None:
        """Observations spaced >= min_observation_interval_seconds accumulate."""
        base_t = 100.0
        for i in range(5):
            t = base_t + i * 0.15  # 150ms >= 100ms
            accepted = self.history.add_snapshot(_make_snap(mono_time=t), now_mono=t)
            assert accepted is True

        assert self.history.observation_count == 5
        assert self.history.window_duration_seconds == pytest.approx(0.60, abs=0.01)

    def test_window_eviction_prunes_old_observations(self) -> None:
        """Observations older than temporal_window_seconds (2.0s) are evicted."""
        base_t = 100.0
        for i in range(5):
            t = base_t + i * 0.20
            self.history.add_snapshot(_make_snap(mono_time=t), now_mono=t)

        assert self.history.observation_count == 5

        # Jump forward past 2.0s
        t_future = base_t + 2.50
        self.history.add_snapshot(_make_snap(mono_time=t_future), now_mono=t_future)

        # Observations older than 2.50 - 2.0 = 0.50 (i.e. t < 100.50) must be evicted
        assert self.history.observation_count <= 4

    def test_bounded_max_observations_per_track(self) -> None:
        """Deque bounds observations strictly to max_observations_per_track."""
        base_t = 100.0
        for i in range(25):
            t = base_t + i * 0.11
            self.history.add_snapshot(_make_snap(mono_time=t), now_mono=t)

        assert self.history.observation_count <= self.config.max_observations_per_track

    def test_identity_vote_distribution(self) -> None:
        """Dominant identity and consistency ratio accurately computed."""
        base_t = 100.0
        # 4 votes for Alice, 1 vote for Bob
        for i in range(4):
            t = base_t + i * 0.12
            self.history.add_snapshot(_make_snap(student_id="ALICE", student_name="Alice", mono_time=t), now_mono=t)
        t_bob = base_t + 0.60
        self.history.add_snapshot(_make_snap(student_id="BOB", student_name="Bob", mono_time=t_bob), now_mono=t_bob)

        dom_id, dom_name, consistency, total_votes = self.history.get_identity_vote_distribution()
        assert dom_id == "ALICE"
        assert dom_name == "Alice"
        assert total_votes == 5
        assert consistency == pytest.approx(4 / 5, abs=0.01)

    def test_identity_switch_blocking(self) -> None:
        """Verified track blocks candidate switch until contradiction threshold."""
        now = 100.0
        self.history.mark_verified(StudentId("ALICE"), "Alice", now_mono=now)
        assert self.history.is_verified is True

        # Attempt 1 mismatch with Bob: BLOCKED
        is_blocked = self.history.check_identity_switch(StudentId("BOB"), now_mono=now + 0.1)
        assert is_blocked is True
        assert self.history.consecutive_contradictions == 1

        # Attempt 2 mismatch with Bob: BLOCKED
        is_blocked = self.history.check_identity_switch(StudentId("BOB"), now_mono=now + 0.2)
        assert is_blocked is True
        assert self.history.consecutive_contradictions == 2

        # Attempt 3 mismatch with Bob: THRESHOLD MET -> ALLOW SWITCH
        is_blocked = self.history.check_identity_switch(StudentId("BOB"), now_mono=now + 0.3)
        assert is_blocked is False


class TestEvidenceHistoryManager:
    """Test suite for EvidenceHistoryManager."""

    def setup_method(self) -> None:
        self.config = EvidenceConfig()
        self.policy = EvidenceFusionPolicy(self.config)
        self.mgr = EvidenceHistoryManager(self.policy)

    def test_multi_track_isolation(self) -> None:
        """Different tracks maintain completely independent history instances."""
        h1 = self.mgr.get_or_create(TrackId(1), "cam1")
        h2 = self.mgr.get_or_create(TrackId(2), "cam1")

        h1.add_snapshot(_make_snap(track_id=1, student_id="ALICE", mono_time=10.0), now_mono=10.0)
        assert h1.observation_count == 1
        assert h2.observation_count == 0

    def test_prune_dead_tracks(self) -> None:
        """Dead tracks absent from active tracker list are evicted from memory."""
        self.mgr.get_or_create(TrackId(1), "cam1")
        self.mgr.get_or_create(TrackId(2), "cam1")
        self.mgr.get_or_create(TrackId(3), "cam1")

        active_tids = {TrackId(1), TrackId(3)}
        evicted = self.mgr.prune_dead_tracks(active_tids, source_id="cam1")

        assert evicted == 1
        # Track 2 is gone, Track 1 and 3 remain
        assert len(self.mgr._histories) == 2
