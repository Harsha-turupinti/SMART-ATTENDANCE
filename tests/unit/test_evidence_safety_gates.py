"""Unit tests for Phase 8 Stage A Hard Decision Safety Gates.

Verifies non-negotiable security invariant gates:
  Gate 1: Explicit Spoof Veto (Overrides high recognition similarity)
  Gate 2: Contradiction / Cross-Modal Conflict
  Gate 3: Missing / Stale Critical Evidence Guard
  Gate 4: Insufficient Video Quality Floor
  Gate 5: Identity Ambiguity Guard (Twin / Look-alike separation)
  Gate 6: Unknown Identity Guard
"""

from __future__ import annotations

from datetime import datetime, timezone
import pytest
import time

from app.config.schema import EvidenceConfig
from app.core.types import (
    EvidenceOverallState,
    EvidenceReasonCode,
    FaceQualityLevel,
    LivenessState,
    PadDecision,
    RecognitionState,
    StudentId,
    TemporalLivenessState,
    TrackId,
    TrackState,
)
from app.evidence.gates import GateResult, SafetyGates
from app.evidence.history import TrackEvidenceHistory
from app.evidence.policy import EvidenceFusionPolicy
from app.evidence.types import EvidenceSnapshot


def _create_snapshot(
    student_id: str | None = "ST001",
    student_name: str | None = "Alice",
    recognition_state: RecognitionState = RecognitionState.IDENTIFIED,
    similarity: float = 0.95,
    margin: float = 0.35,
    is_usable_quality: bool = True,
    quality_score: float = 0.85,
    quality_level: FaceQualityLevel = FaceQualityLevel.GOOD,
    pad_decision: PadDecision = PadDecision.BONA_FIDE,
    pad_score: float = 0.98,
    pad_state: LivenessState = LivenessState.LIVE,
    temporal_state: TemporalLivenessState = TemporalLivenessState.TEMPORAL_LIVE,
    temporal_live_score: float = 0.95,
    now_mono: float | None = None,
) -> EvidenceSnapshot:
    """Helper to construct a valid base snapshot."""
    mono = now_mono if now_mono is not None else time.monotonic()
    return EvidenceSnapshot(
        monotonic_time=mono,
        wall_time=datetime.now(timezone.utc),
        track_id=TrackId(1),
        student_id=StudentId(student_id) if student_id else None,
        student_name=student_name,
        recognition_state=recognition_state,
        similarity=similarity,
        margin=margin,
        is_usable_quality=is_usable_quality,
        quality_score=quality_score,
        quality_level=quality_level,
        pad_decision=pad_decision,
        pad_score=pad_score,
        pad_state=pad_state,
        temporal_state=temporal_state,
        temporal_live_score=temporal_live_score,
        temporal_spoof_score=0.0,
        temporal_stability=1.0,
        track_state=TrackState.CONFIRMED,
        track_age_frames=15,
    )


class TestSafetyGates:
    """Test suite for Stage A SafetyGates."""

    def setup_method(self) -> None:
        self.config = EvidenceConfig()
        self.policy = EvidenceFusionPolicy(self.config)
        self.gates = SafetyGates(self.policy)
        self.history = TrackEvidenceHistory(TrackId(1), "test_cam", self.policy)

    def test_all_gates_pass_for_genuine_high_quality_face(self) -> None:
        """Genuine candidate with bona fide liveness and high quality passes all gates."""
        now = time.monotonic()
        snapshot = _create_snapshot(now_mono=now)
        result = self.gates.evaluate(snapshot, self.history, now_mono=now)

        assert result.passed is True
        assert result.overall_state is None
        assert len(result.reason_codes) == 0

    def test_gate1_passive_pad_spoof_vetoes_high_similarity(self) -> None:
        """Gate 1: Single-frame presentation attack vetoes even 99.9% identity match."""
        now = time.monotonic()
        snapshot = _create_snapshot(
            similarity=0.999,
            pad_decision=PadDecision.PRESENTATION_ATTACK,
            pad_state=LivenessState.SPOOF,
            pad_score=0.02,
            now_mono=now,
        )
        result = self.gates.evaluate(snapshot, self.history, now_mono=now)

        assert result.passed is False
        assert result.overall_state == EvidenceOverallState.SPOOF_BLOCKED
        assert EvidenceReasonCode.PAD_SPOOF_DETECTED in result.reason_codes

    def test_gate1_temporal_spoof_vetoes_decision(self) -> None:
        """Gate 1: Temporal dynamics spoof vetoes decision."""
        now = time.monotonic()
        snapshot = _create_snapshot(
            similarity=0.98,
            pad_decision=PadDecision.BONA_FIDE,
            temporal_state=TemporalLivenessState.TEMPORAL_SPOOF,
            now_mono=now,
        )
        result = self.gates.evaluate(snapshot, self.history, now_mono=now)

        assert result.passed is False
        assert result.overall_state == EvidenceOverallState.SPOOF_BLOCKED
        assert EvidenceReasonCode.TEMPORAL_SPOOF_DETECTED in result.reason_codes

    def test_gate2_contradiction_pad_conflict_state(self) -> None:
        """Gate 2: PAD_CONFLICT temporal state triggers conflict fail-closed."""
        now = time.monotonic()
        snapshot = _create_snapshot(
            temporal_state=TemporalLivenessState.PAD_CONFLICT,
            now_mono=now,
        )
        result = self.gates.evaluate(snapshot, self.history, now_mono=now)

        assert result.passed is False
        assert result.overall_state == EvidenceOverallState.CONFLICT
        assert EvidenceReasonCode.CONFLICTING_EVIDENCE in result.reason_codes
        assert "PAD_TEMPORAL_CONTRADICTION" in result.conflict_flags

    def test_gate3_stale_recognition_fails_closed(self) -> None:
        """Gate 3: Recognition older than stale_evidence_ttl_seconds fails closed."""
        now = time.monotonic()
        old_time = now - (self.policy.stale_evidence_ttl_seconds + 1.0)
        snapshot = _create_snapshot(now_mono=old_time)
        result = self.gates.evaluate(snapshot, self.history, now_mono=now)

        assert result.passed is False
        assert result.overall_state == EvidenceOverallState.INSUFFICIENT_EVIDENCE
        assert EvidenceReasonCode.STALE_RECOGNITION in result.reason_codes

    def test_gate4_insufficient_quality_fails_closed(self) -> None:
        """Gate 4: Unusable or low-score face quality is rejected."""
        now = time.monotonic()
        snapshot = _create_snapshot(
            is_usable_quality=False,
            quality_score=0.2,
            quality_level=FaceQualityLevel.POOR,
            now_mono=now,
        )
        result = self.gates.evaluate(snapshot, self.history, now_mono=now)

        assert result.passed is False
        assert result.overall_state == EvidenceOverallState.INSUFFICIENT_EVIDENCE
        assert EvidenceReasonCode.QUALITY_INSUFFICIENT in result.reason_codes

    def test_gate5_lookalike_ambiguity_fails_closed(self) -> None:
        """Gate 5: RecognitionState.AMBIGUOUS triggers lookalike guard."""
        now = time.monotonic()
        snapshot = _create_snapshot(
            recognition_state=RecognitionState.AMBIGUOUS,
            margin=0.03,  # tiny margin between candidate 1 and candidate 2
            now_mono=now,
        )
        result = self.gates.evaluate(snapshot, self.history, now_mono=now)

        assert result.passed is False
        assert result.overall_state == EvidenceOverallState.AMBIGUOUS
        assert EvidenceReasonCode.IDENTITY_AMBIGUOUS in result.reason_codes
        assert EvidenceReasonCode.IDENTITY_MARGIN_TOO_SMALL in result.reason_codes

    def test_gate6_unknown_identity_rejected(self) -> None:
        """Gate 6: Live human whose face is not in gallery fails closed as UNKNOWN."""
        now = time.monotonic()
        snapshot = _create_snapshot(
            student_id=None,
            student_name=None,
            recognition_state=RecognitionState.UNKNOWN,
            now_mono=now,
        )
        result = self.gates.evaluate(snapshot, self.history, now_mono=now)

        assert result.passed is False
        assert result.overall_state == EvidenceOverallState.UNKNOWN
        assert EvidenceReasonCode.IDENTITY_UNKNOWN in result.reason_codes
