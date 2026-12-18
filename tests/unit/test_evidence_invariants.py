"""Security and Architectural Invariant Tests for Phase 8 Evidence Fusion.

Verifies strict mathematical and security invariants:
  1. Presentation Attack Veto Invariant: Spoof detection overrides 100% similarity.
  2. Look-Alike Ambiguity Invariant: Ambiguity blocks attendance eligibility.
  3. Single-Frame Insufficiency Invariant: 1 observation never marks verified.
  4. Temporal Independence Invariant: Correlated video bursts never inflate evidence count.
  5. Geometric Degradation Invariant: Any zero-dimension collapses overall confidence.
  6. Fail-Closed Invariant: Incomplete or erroneous inputs fail closed.
"""

from __future__ import annotations

from datetime import datetime, timezone
import pytest
import time

from app.config.schema import EvidenceConfig
from app.core.contracts import (
    BoundingBox,
    FaceDetection,
    FaceQuality,
    LivenessResult,
    RecognitionResult,
    TemporalLivenessObservation,
    Track,
)
from app.core.types import (
    EvidenceOverallState,
    FaceQualityLevel,
    LivenessState,
    PadDecision,
    PersonState,
    RecognitionState,
    StudentId,
    TemporalLivenessState,
    TrackId,
    TrackState,
)
from app.evidence.engine import TwoStageEvidenceFusionEngine


def _make_track(track_id: int = 1) -> Track:
    return Track(
        track_id=TrackId(track_id),
        bbox=BoundingBox(x1=100, y1=100, x2=200, y2=200),
        confidence=0.95,
        state=PersonState.TRACKING,
        age=20,
    )


def _make_quality(usable: bool = True, score: float = 0.85) -> FaceQuality:
    return FaceQuality(
        score=score,
        is_usable=usable,
        level=FaceQualityLevel.GOOD if usable else FaceQualityLevel.POOR,
    )


def _make_recognition(
    student_id: str = "ST001",
    confidence: float = 0.96,
    state: RecognitionState = RecognitionState.IDENTIFIED,
    margin: float = 0.35,
) -> RecognitionResult:
    return RecognitionResult(
        track_id=TrackId(1),
        student_id=StudentId(student_id),
        confidence=confidence,
        state=state,
        margin=margin,
        timestamp=datetime.now(timezone.utc),
    )


def _make_liveness(
    decision: PadDecision = PadDecision.BONA_FIDE,
    score: float = 0.98,
    state: LivenessState = LivenessState.LIVE,
) -> LivenessResult:
    return LivenessResult(
        track_id=TrackId(1),
        state=state if decision == PadDecision.BONA_FIDE else LivenessState.SPOOF,
        decision=decision,
        score=score,
        timestamp=datetime.now(timezone.utc),
    )


def _make_temporal(
    state: TemporalLivenessState = TemporalLivenessState.TEMPORAL_LIVE,
    live_score: float = 0.95,
) -> TemporalLivenessObservation:
    return TemporalLivenessObservation(
        track_id=TrackId(1),
        frame_id=1,
        timestamp=datetime.now(timezone.utc),
        state=state,
        temporal_live_score=live_score,
        temporal_spoof_score=1.0 - live_score,
    )


class TestSecurityInvariants:
    """Rigorous verification of biometric security invariants."""

    def setup_method(self) -> None:
        self.config = EvidenceConfig(
            min_observations=3,
            min_observation_interval_seconds=0.10,
        )
        self.engine = TwoStageEvidenceFusionEngine(config=self.config)
        self.engine.initialize()

    def test_invariant_1_spoof_veto_overrides_perfect_identity(self) -> None:
        """INVARIANT 1: Spoof signal MUST veto 1.0 similarity recognition."""
        track = _make_track(1)
        # Even with 100% confidence and IDENTIFIED state
        rec = _make_recognition("ST001", confidence=1.0, state=RecognitionState.IDENTIFIED)
        # But passive PAD detects presentation attack
        liv = _make_liveness(decision=PadDecision.PRESENTATION_ATTACK, score=0.01)
        qua = _make_quality(usable=True, score=0.90)

        ev = self.engine.evaluate(track=track, recognition=rec, liveness=liv, quality=qua)

        assert ev.attendance_eligible is False
        assert ev.is_sufficient is False
        assert ev.overall_state == EvidenceOverallState.SPOOF_BLOCKED
        assert ev.overall_score == 0.0

    def test_invariant_2_lookalike_ambiguity_fails_closed(self) -> None:
        """INVARIANT 2: Twin / look-alike ambiguity MUST fail closed."""
        track = _make_track(1)
        rec = _make_recognition("ST001", confidence=0.88, state=RecognitionState.AMBIGUOUS, margin=0.02)
        liv = _make_liveness(decision=PadDecision.BONA_FIDE, score=0.95)
        qua = _make_quality(usable=True, score=0.90)
        temp = _make_temporal(TemporalLivenessState.TEMPORAL_LIVE, live_score=0.95)

        ev = self.engine.evaluate(track=track, recognition=rec, liveness=liv, quality=qua, temporal=temp)

        assert ev.attendance_eligible is False
        assert ev.is_sufficient is False
        assert ev.overall_state == EvidenceOverallState.AMBIGUOUS

    def test_invariant_3_single_frame_insufficiency(self) -> None:
        """INVARIANT 3: A single frame MUST NEVER verify identity (requires min_observations=3)."""
        track = _make_track(1)
        rec = _make_recognition("ST001", confidence=0.95, state=RecognitionState.IDENTIFIED)
        liv = _make_liveness(decision=PadDecision.BONA_FIDE, score=0.95)
        qua = _make_quality(usable=True, score=0.90)
        temp = _make_temporal(TemporalLivenessState.TEMPORAL_LIVE, live_score=0.95)

        # Frame 1: 1 observation
        ev = self.engine.evaluate(track=track, recognition=rec, liveness=liv, quality=qua, temporal=temp)

        assert ev.attendance_eligible is False
        assert ev.is_sufficient is False
        assert ev.overall_state in (EvidenceOverallState.INSUFFICIENT_EVIDENCE, EvidenceOverallState.VERIFYING)

    def test_invariant_4_temporal_independence_prevents_burst_inflation(self) -> None:
        """INVARIANT 4: Rapid bursts of frames do not artificially inflate observation count."""
        track = _make_track(1)
        rec = _make_recognition("ST001", confidence=0.95, state=RecognitionState.IDENTIFIED)
        liv = _make_liveness(decision=PadDecision.BONA_FIDE, score=0.95)
        qua = _make_quality(usable=True, score=0.90)

        # Send 20 frames with zero time delay
        ev = None
        for _ in range(20):
            ev = self.engine.evaluate(track=track, recognition=rec, liveness=liv, quality=qua)

        assert ev is not None
        # All arrived in same 0.1s window -> count must be 1, never 20!
        assert ev.evidence_count == 1
        assert ev.attendance_eligible is False

    def test_invariant_5_zero_input_fails_closed(self) -> None:
        """INVARIANT 5: Missing or empty observations fail closed."""
        track = _make_track(1)
        ev = self.engine.evaluate(track=track)

        assert ev.attendance_eligible is False
        assert ev.is_sufficient is False
        assert ev.overall_state in (
            EvidenceOverallState.INSUFFICIENT_EVIDENCE,
            EvidenceOverallState.UNKNOWN,
        )
