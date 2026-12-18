"""Unit tests for Per-Detection LIVE / NOT-LIVE Security Status.

Validates the fundamental biometric security invariants:
    DETECTED != LIVE
    TRACKED != LIVE
    FACE DETECTED != STUDENT
    LIVE != ATTENDANCE

Verifies:
- All 7 security states (LIVE, NOT_LIVE, UNCERTAIN, QUALITY_INSUFFICIENT, PAD_PENDING, PAD_ERROR, NO_FACE)
- Fail-closed security invariants (is_live and is_attendance_eligible)
- Multi-track isolation and cross-track contamination prevention
- Stale result protection and TTL expiry
- Track disappearance and lifecycle cleanup
- Future attendance safety contract (AttendanceCandidate.is_attendance_allowed)
"""

from datetime import datetime, timezone
import time

import numpy as np
import pytest

from app.core.contracts import (
    AttendanceCandidate,
    BoundingBox,
    DetectionSecurityStatus,
    Evidence,
    FaceDetection,
    FaceObservation,
    FaceQualityResult,
    LivenessResult,
    PersonTrack,
    RecognitionCandidate,
    RecognitionResult,
    Track,
)
from app.core.types import (
    AttackType,
    DetectionSecurityState,
    FaceQualityLevel,
    LivenessState,
    ObservationType,
    PadDecision,
    PersonState,
    StudentId,
    TrackId,
    TrackState,
)
from app.liveness.visualization import LivenessVisualizer


def _make_face(track_id: int, x1: int = 100, y1: int = 100, x2: int = 200, y2: int = 200) -> FaceDetection:
    return FaceDetection(
        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
        confidence=0.98,
        track_id=TrackId(track_id),
    )


def _make_track(track_id: int, x1: int = 80, y1: int = 80, x2: int = 220, y2: int = 400) -> PersonTrack:
    return PersonTrack(
        track_id=TrackId(track_id),
        source_id="cam_01",
        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
        confidence=0.95,
        track_state=TrackState.CONFIRMED,
        observation_type=ObservationType.DETECTED,
        age=10,
        hits=10,
    )


def _make_quality(is_usable: bool = True, score: float = 0.85, flags: list[str] | None = None) -> FaceQualityResult:
    return FaceQualityResult(
        score=score,
        level=FaceQualityLevel.GOOD if is_usable else FaceQualityLevel.UNUSABLE,
        sharpness=120.0 if is_usable else 20.0,
        is_usable=is_usable,
        ready_for_liveness=is_usable,
        ready_for_recognition=is_usable,
        flags=flags or ([] if is_usable else ["LOW_SHARPNESS"]),
    )


def _make_pad_result(
    track_id: int,
    decision: PadDecision,
    score: float,
    attack_type: AttackType = AttackType.NONE,
    reason: str = "",
) -> LivenessResult:
    return LivenessResult(
        state=decision.to_liveness_state(),
        decision=decision,
        score=score,
        attack_suspected=(decision == PadDecision.PRESENTATION_ATTACK),
        attack_type=attack_type,
        reason=reason,
        signals=[],
        track_id=TrackId(track_id),
        timestamp=datetime.now(timezone.utc),
    )


class TestSingleTrackSecurityStates:
    """Test resolution of each security state for an individual track."""

    def test_single_track_live(self):
        viz = LivenessVisualizer()
        face = _make_face(track_id=1)
        quality = _make_quality(is_usable=True)
        res = _make_pad_result(track_id=1, decision=PadDecision.BONA_FIDE, score=0.96)

        sec = viz.resolve_security_status(TrackId(1), face=face, quality=quality, fresh_result=res)

        assert sec.track_id == TrackId(1)
        assert sec.security_state == DetectionSecurityState.LIVE
        assert sec.is_live is True
        assert sec.is_attendance_eligible is True
        assert sec.live_score == 0.96
        assert sec.spoof_score == 0.04
        assert sec.face_detected is True
        assert sec.person_detected is True

    def test_single_track_not_live_spoof(self):
        viz = LivenessVisualizer()
        face = _make_face(track_id=2)
        quality = _make_quality(is_usable=True)
        res = _make_pad_result(
            track_id=2,
            decision=PadDecision.PRESENTATION_ATTACK,
            score=0.07,
            attack_type=AttackType.PRINT,
            reason="Printed photo attack detected",
        )

        sec = viz.resolve_security_status(TrackId(2), face=face, quality=quality, fresh_result=res)

        assert sec.track_id == TrackId(2)
        assert sec.security_state == DetectionSecurityState.NOT_LIVE
        assert sec.is_live is False
        assert sec.is_attendance_eligible is False
        assert sec.live_score == 0.07
        assert sec.spoof_score == 0.93
        assert "Printed photo attack" in sec.reason

    def test_single_track_uncertain(self):
        viz = LivenessVisualizer()
        face = _make_face(track_id=3)
        quality = _make_quality(is_usable=True)
        res = _make_pad_result(track_id=3, decision=PadDecision.UNCERTAIN, score=0.51, reason="Inconclusive")

        sec = viz.resolve_security_status(TrackId(3), face=face, quality=quality, fresh_result=res)

        assert sec.track_id == TrackId(3)
        assert sec.security_state == DetectionSecurityState.UNCERTAIN
        assert sec.is_live is False
        assert sec.is_attendance_eligible is False

    def test_single_track_quality_insufficient(self):
        viz = LivenessVisualizer()
        face = _make_face(track_id=4)
        quality = _make_quality(is_usable=False, score=0.25, flags=["SEVERELY_BLURRY"])

        sec = viz.resolve_security_status(TrackId(4), face=face, quality=quality, fresh_result=None)

        assert sec.track_id == TrackId(4)
        assert sec.security_state == DetectionSecurityState.QUALITY_INSUFFICIENT
        assert sec.is_live is False
        assert sec.is_attendance_eligible is False
        assert sec.live_score == 0.0
        assert sec.pad_status == PadDecision.INSUFFICIENT_QUALITY
        assert "Severely Blurry" in sec.reason

    def test_single_track_pad_pending(self):
        viz = LivenessVisualizer()
        face = _make_face(track_id=5)
        quality = _make_quality(is_usable=True)

        # No PAD result produced yet for this face
        sec = viz.resolve_security_status(TrackId(5), face=face, quality=quality, fresh_result=None)

        assert sec.track_id == TrackId(5)
        assert sec.security_state == DetectionSecurityState.PAD_PENDING
        assert sec.is_live is False
        assert sec.is_attendance_eligible is False
        assert sec.live_score is None

    def test_single_track_pad_error(self):
        viz = LivenessVisualizer()
        face = _make_face(track_id=6)
        quality = _make_quality(is_usable=True)
        res = _make_pad_result(
            track_id=6,
            decision=PadDecision.PROCESSING_ERROR,
            score=0.0,
            reason="ONNX runtime provider failure",
        )

        sec = viz.resolve_security_status(TrackId(6), face=face, quality=quality, fresh_result=res)

        assert sec.track_id == TrackId(6)
        assert sec.security_state == DetectionSecurityState.PAD_ERROR
        assert sec.is_live is False
        assert sec.is_attendance_eligible is False
        assert "failure" in sec.reason.lower()

    def test_single_track_no_face(self):
        viz = LivenessVisualizer()

        # Tracked person has no detected face observation (facing away / occluded)
        sec = viz.resolve_security_status(TrackId(7), face=None, quality=None, fresh_result=None)

        assert sec.track_id == TrackId(7)
        assert sec.security_state == DetectionSecurityState.NO_FACE
        assert sec.face_detected is False
        assert sec.person_detected is True
        assert sec.is_live is False
        assert sec.is_attendance_eligible is False
        assert "No face detected" in sec.reason


class TestFailClosedSecurityBoundary:
    """Validate that unverified states NEVER default to LIVE."""

    @pytest.mark.parametrize(
        "state",
        [
            DetectionSecurityState.NOT_LIVE,
            DetectionSecurityState.UNCERTAIN,
            DetectionSecurityState.QUALITY_INSUFFICIENT,
            DetectionSecurityState.PAD_PENDING,
            DetectionSecurityState.PAD_ERROR,
            DetectionSecurityState.NO_FACE,
        ],
    )
    def test_non_live_states_never_eligible(self, state: DetectionSecurityState):
        status = DetectionSecurityStatus(
            track_id=TrackId(99),
            security_state=state,
        )
        assert status.is_live is False
        assert status.is_attendance_eligible is False

    def test_only_live_state_is_eligible(self):
        status = DetectionSecurityStatus(
            track_id=TrackId(100),
            security_state=DetectionSecurityState.LIVE,
            live_score=0.92,
        )
        assert status.is_live is True
        assert status.is_attendance_eligible is True


class TestMultiPersonIsolation:
    """Validate strict per-track multi-person isolation without cross-track leakage."""

    def test_multi_person_isolated_states(self):
        viz = LivenessVisualizer()
        t0 = time.monotonic()

        # Track 1: genuine person -> LIVE
        # Track 2: printed photo -> NOT LIVE
        # Track 3: genuine person -> LIVE
        # Track 4: uncertain -> UNCERTAIN
        faces = [
            _make_face(track_id=1, x1=50, y1=50, x2=150, y2=150),
            _make_face(track_id=2, x1=200, y1=50, x2=300, y2=150),
            _make_face(track_id=3, x1=350, y1=50, x2=450, y2=150),
            _make_face(track_id=4, x1=500, y1=50, x2=600, y2=150),
        ]
        results = [
            _make_pad_result(1, PadDecision.BONA_FIDE, score=0.94),
            _make_pad_result(2, PadDecision.PRESENTATION_ATTACK, score=0.08, attack_type=AttackType.PRINT),
            _make_pad_result(3, PadDecision.BONA_FIDE, score=0.91),
            _make_pad_result(4, PadDecision.UNCERTAIN, score=0.52),
        ]

        # Ingest through render
        frame = np.zeros((480, 700, 3), dtype=np.uint8)
        viz.render(frame, faces=faces, liveness_results=results)

        # Inspect isolated verdicts
        s1 = viz.resolve_security_status(TrackId(1), face=faces[0], fresh_result=results[0], now=t0)
        s2 = viz.resolve_security_status(TrackId(2), face=faces[1], fresh_result=results[1], now=t0)
        s3 = viz.resolve_security_status(TrackId(3), face=faces[2], fresh_result=results[2], now=t0)
        s4 = viz.resolve_security_status(TrackId(4), face=faces[3], fresh_result=results[3], now=t0)

        assert s1.security_state == DetectionSecurityState.LIVE
        assert s2.security_state == DetectionSecurityState.NOT_LIVE
        assert s3.security_state == DetectionSecurityState.LIVE
        assert s4.security_state == DetectionSecurityState.UNCERTAIN

        assert s1.is_attendance_eligible is True
        assert s2.is_attendance_eligible is False
        assert s3.is_attendance_eligible is True
        assert s4.is_attendance_eligible is False

    def test_cross_track_contamination_prevented(self):
        viz = LivenessVisualizer()
        t0 = time.monotonic()

        # Feed Track 1 as LIVE
        res1 = _make_pad_result(1, PadDecision.BONA_FIDE, score=0.98)
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        viz.render(frame, faces=[_make_face(1)], liveness_results=[res1])

        # Query Track 2 without passing fresh results
        # Track 2 MUST NOT inherit Track 1's cached LIVE result
        s2 = viz.resolve_security_status(TrackId(2), face=_make_face(2), fresh_result=None, now=t0)
        assert s2.security_state == DetectionSecurityState.PAD_PENDING
        assert s2.is_attendance_eligible is False


class TestStaleResultAndLifecycle:
    """Validate TTL expiration and track lifecycle cleanup."""

    def test_stale_live_result_expires_to_pending(self):
        viz = LivenessVisualizer(ttl_seconds=1.0)
        t0 = time.monotonic()

        res = _make_pad_result(10, PadDecision.BONA_FIDE, score=0.95)
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        viz.render(frame, faces=[_make_face(10)], liveness_results=[res])

        # At t0 + 0.4s: fresh -> LIVE
        sec_fresh = viz.resolve_security_status(TrackId(10), face=_make_face(10), fresh_result=None, now=t0 + 0.4)
        assert sec_fresh.security_state == DetectionSecurityState.LIVE
        assert sec_fresh.is_attendance_eligible is True

        # At t0 + 1.2s: stale past TTL -> PAD_PENDING, strictly NOT live
        sec_stale = viz.resolve_security_status(TrackId(10), face=_make_face(10), fresh_result=None, now=t0 + 1.2)
        assert sec_stale.security_state == DetectionSecurityState.PAD_PENDING
        assert sec_stale.is_live is False
        assert sec_stale.is_attendance_eligible is False

    def test_track_disappearance_and_cache_cleanup(self):
        viz = LivenessVisualizer(ttl_seconds=2.0)
        t0 = time.monotonic()

        # Track 20 active at t0
        res = _make_pad_result(20, PadDecision.BONA_FIDE, score=0.93)
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        viz.render(frame, faces=[_make_face(20)], liveness_results=[res], tracks=[_make_track(20)])

        assert TrackId(20) in viz._cache

        # At t0 + 15s: Track 20 has disappeared; active tracks contains only Track 21
        active_tracks = [_make_track(21)]
        viz.render(frame, faces=[_make_face(21)], liveness_results=[], tracks=active_tracks)

        # Cache should prune inactive Track 20 past retention
        viz._prune_cache(active_tracks, now=t0 + 15.0)
        assert TrackId(20) not in viz._cache


class TestFutureAttendanceSafetyContract:
    """Validate that AttendanceCandidate enforces the security boundary."""

    def test_attendance_candidate_allowed_only_when_all_conditions_met(self):
        # 1. Live security status
        sec_status = DetectionSecurityStatus(
            track_id=TrackId(1),
            security_state=DetectionSecurityState.LIVE,
            live_score=0.95,
        )
        # 2. Verified identity
        identity = RecognitionResult(
            student_id=StudentId("STU_101"),
            similarity=0.88,
            confidence=0.90,
            is_recognized=True,
            track_id=TrackId(1),
        )
        # 3. Acceptable face quality
        quality = _make_quality(is_usable=True)
        # 4. Sufficient evidence
        evidence = Evidence(
            track_id=TrackId(1),
            student_id=StudentId("STU_101"),
            identity_score=0.88,
            liveness_score=0.95,
            quality_score=0.85,
            is_sufficient=True,
        )

        candidate = AttendanceCandidate(
            track_id=TrackId(1),
            security_status=sec_status,
            identity_result=identity,
            face_quality=quality,
            evidence_result=evidence,
        )
        assert candidate.is_attendance_allowed is True

    def test_attendance_candidate_rejected_if_not_live(self):
        sec_status = DetectionSecurityStatus(
            track_id=TrackId(2),
            security_state=DetectionSecurityState.NOT_LIVE,
            spoof_score=0.94,
        )
        identity = RecognitionResult(
            student_id=StudentId("STU_102"),
            similarity=0.92,
            confidence=0.95,
            is_recognized=True,
            track_id=TrackId(2),
        )
        quality = _make_quality(is_usable=True)
        evidence = Evidence(
            track_id=TrackId(2),
            student_id=StudentId("STU_102"),
            identity_score=0.92,
            liveness_score=0.06,
            is_sufficient=True,
        )

        # Even with high recognition confidence, attendance is STRICTLY rejected
        candidate = AttendanceCandidate(
            track_id=TrackId(2),
            security_status=sec_status,
            identity_result=identity,
            face_quality=quality,
            evidence_result=evidence,
        )
        assert candidate.is_attendance_allowed is False

    def test_attendance_candidate_rejected_if_uncertain_liveness(self):
        sec_status = DetectionSecurityStatus(
            track_id=TrackId(3),
            security_state=DetectionSecurityState.UNCERTAIN,
        )
        identity = RecognitionResult(
            student_id=StudentId("STU_103"),
            similarity=0.85,
            is_recognized=True,
            track_id=TrackId(3),
        )
        quality = _make_quality(is_usable=True)
        evidence = Evidence(
            track_id=TrackId(3),
            student_id=StudentId("STU_103"),
            is_sufficient=True,
        )

        candidate = AttendanceCandidate(
            track_id=TrackId(3),
            security_status=sec_status,
            identity_result=identity,
            face_quality=quality,
            evidence_result=evidence,
        )
        assert candidate.is_attendance_allowed is False

    def test_attendance_candidate_rejected_if_quality_unusable(self):
        sec_status = DetectionSecurityStatus(
            track_id=TrackId(4),
            security_state=DetectionSecurityState.QUALITY_INSUFFICIENT,
        )
        quality = _make_quality(is_usable=False)

        candidate = AttendanceCandidate(
            track_id=TrackId(4),
            security_status=sec_status,
            identity_result=None,
            face_quality=quality,
            evidence_result=None,
        )
        assert candidate.is_attendance_allowed is False

    def test_attendance_candidate_rejected_if_no_face(self):
        sec_status = DetectionSecurityStatus(
            track_id=TrackId(5),
            security_state=DetectionSecurityState.NO_FACE,
        )

        candidate = AttendanceCandidate(
            track_id=TrackId(5),
            security_status=sec_status,
            identity_result=None,
            face_quality=None,
            evidence_result=None,
        )
        assert candidate.is_attendance_allowed is False
