"""Unit tests for Phase 7 TrackIdentityTracker and temporal aggregation."""

from __future__ import annotations

from datetime import datetime, timezone
import pytest

from app.core.contracts import RecognitionCandidate, RecognitionResult
from app.core.types import RecognitionState, StudentId, TrackId
from app.recognition.tracker import TrackIdentityHistory, TrackIdentityTracker


def _make_result(
    student_id: str | None = "STU001",
    state: RecognitionState = RecognitionState.CANDIDATE,
    sim: float = 0.85,
    track_id: int = 1,
) -> RecognitionResult:
    return RecognitionResult(
        state=state,
        student_id=StudentId(student_id) if student_id else None,
        similarity=sim,
        margin=0.3,
        confidence=0.85,
        candidates=[
            RecognitionCandidate(
                student_id=StudentId(student_id) if student_id else StudentId("UNKNOWN"),
                similarity=sim,
                rank=1,
            )
        ] if student_id else [],
        is_recognized=(state == RecognitionState.IDENTIFIED),
        track_id=TrackId(track_id),
        timestamp=datetime.now(timezone.utc),
    )


class TestTrackIdentityTracker:
    def test_single_observation_is_candidate(self) -> None:
        tracker = TrackIdentityTracker(required_confirmations=3)
        res1 = _make_result("ALICE", RecognitionState.CANDIDATE, sim=0.85)

        agg = tracker.update(TrackId(1), res1)
        assert agg.state == RecognitionState.CANDIDATE
        assert agg.student_id == StudentId("ALICE")
        assert agg.is_recognized is False
        assert "Awaiting temporal consensus (1/3)" in (agg.reason or "")

    def test_three_observations_transition_to_identified(self) -> None:
        tracker = TrackIdentityTracker(required_confirmations=3)
        res = _make_result("ALICE", RecognitionState.CANDIDATE, sim=0.85)

        # 1st observation -> CANDIDATE
        r1 = tracker.update(TrackId(1), res)
        assert r1.state == RecognitionState.CANDIDATE
        assert r1.is_recognized is False

        # 2nd observation -> CANDIDATE (2/3)
        r2 = tracker.update(TrackId(1), res)
        assert r2.state == RecognitionState.CANDIDATE
        assert r2.is_recognized is False

        # 3rd observation -> IDENTIFIED (3/3)
        r3 = tracker.update(TrackId(1), res)
        assert r3.state == RecognitionState.IDENTIFIED
        assert r3.student_id == StudentId("ALICE")
        assert r3.is_recognized is True

    def test_isolated_frame_jitter_resistance(self) -> None:
        """Once IDENTIFIED, a single transient frame does not instantly flip identity."""
        tracker = TrackIdentityTracker(required_confirmations=3)
        res_alice = _make_result("ALICE", RecognitionState.CANDIDATE, sim=0.85)

        for _ in range(3):
            tracker.update(TrackId(1), res_alice)

        # 4th frame: transient noise / different match
        res_bob = _make_result("BOB", RecognitionState.CANDIDATE, sim=0.80)
        r4 = tracker.update(TrackId(1), res_bob)
        # Should retain ALICE due to consensus majority in window
        assert r4.student_id == StudentId("ALICE")
        assert r4.state == RecognitionState.IDENTIFIED

    def test_unknown_observations_tracked(self) -> None:
        tracker = TrackIdentityTracker(required_confirmations=3)
        res_unk = _make_result(None, RecognitionState.UNKNOWN, sim=0.0)

        for _ in range(3):
            r = tracker.update(TrackId(2), res_unk)

        assert r.state == RecognitionState.UNKNOWN
        assert r.student_id is None
        assert r.is_recognized is False

    def test_track_expiration_and_cleanup(self) -> None:
        tracker = TrackIdentityTracker(required_confirmations=3)
        res = _make_result("ALICE", RecognitionState.CANDIDATE, sim=0.85)
        tracker.update(TrackId(10), res)
        assert TrackId(10) in tracker.active_track_ids

        tracker.expire_track(TrackId(10))
        assert TrackId(10) not in tracker.active_track_ids
        assert tracker.get_history(TrackId(10)) is None

    def test_prune_dead_tracks(self) -> None:
        tracker = TrackIdentityTracker(required_confirmations=3)
        tracker.update(TrackId(1), _make_result("ALICE", track_id=1))
        tracker.update(TrackId(2), _make_result("BOB", track_id=2))
        tracker.update(TrackId(3), _make_result("CHARLIE", track_id=3))

        assert len(tracker.active_track_ids) == 3
        # Only tracks 1 and 3 are active
        tracker.prune_dead_tracks({TrackId(1), TrackId(3)})
        assert tracker.active_track_ids == {TrackId(1), TrackId(3)}
