"""Unit tests for Phase 8 EvidenceVisualizer HUD overlays."""

from __future__ import annotations

from datetime import datetime, timezone
import numpy as np
import pytest

from app.core.contracts import BoundingBox, Evidence, Track
from app.core.types import (
    EvidenceOverallState,
    EvidenceReasonCode,
    FaceQualityLevel,
    IdentityEvidenceState,
    LivenessState,
    PersonState,
    StudentId,
    TemporalLivenessState,
    TrackId,
    TrackState,
)
from app.evidence.visualization import EvidenceVisualizer


def _create_evidence(
    track_id: int = 1,
    state: EvidenceOverallState = EvidenceOverallState.IDENTITY_VERIFIED,
    student_id: str | None = "EL",
    student_name: str | None = "Harsha",
    score: float = 0.94,
) -> Evidence:
    return Evidence(
        track_id=TrackId(track_id),
        student_id=StudentId(student_id) if student_id else None,
        student_name=student_name,
        overall_state=state,
        overall_score=score,
        attendance_eligible=state.is_attendance_eligible,
        is_sufficient=state.is_attendance_eligible,
        identity_similarity=0.92,
        passive_pad_score=0.96,
        quality_score=0.88,
        evidence_count=5,
        evidence_window_seconds=1.2,
        reason="Verified test evidence",
        reason_codes=[EvidenceReasonCode.EVIDENCE_VERIFIED],
        timestamp=datetime.now(timezone.utc),
    )


class TestEvidenceVisualizer:
    """Test suite for EvidenceVisualizer."""

    def setup_method(self) -> None:
        self.visualizer = EvidenceVisualizer()
        self.dummy_image = np.full((480, 640, 3), 128, dtype=np.uint8)
        self.track = Track(
            track_id=TrackId(1),
            bbox=BoundingBox(x1=100, y1=100, x2=250, y2=300),
            confidence=0.95,
            state=PersonState.TRACKING,
            age=10,
        )

    def test_render_verified_state(self) -> None:
        """Renders green verified badge without mutating original image shape."""
        ev = _create_evidence(state=EvidenceOverallState.IDENTITY_VERIFIED)
        out = self.visualizer.render(self.dummy_image, [ev], [self.track])

        assert out is not None
        assert out.shape == self.dummy_image.shape
        # Pixels must have been drawn
        assert not np.array_equal(out, self.dummy_image)

    def test_render_all_evidence_states(self) -> None:
        """Renders every possible overall state without throwing errors."""
        states = [
            EvidenceOverallState.IDENTITY_VERIFIED,
            EvidenceOverallState.VERIFYING,
            EvidenceOverallState.SPOOF_BLOCKED,
            EvidenceOverallState.CONFLICT,
            EvidenceOverallState.AMBIGUOUS,
            EvidenceOverallState.UNKNOWN,
            EvidenceOverallState.INSUFFICIENT_EVIDENCE,
            EvidenceOverallState.ERROR,
        ]
        for st in states:
            ev = _create_evidence(state=st)
            out = self.visualizer.render(self.dummy_image, [ev], [self.track])
            assert out is not None
            assert out.shape == self.dummy_image.shape

    def test_render_empty_evidences(self) -> None:
        """Returns input image cleanly when no evidences exist."""
        out = self.visualizer.render(self.dummy_image, [], [self.track])
        assert np.array_equal(out, self.dummy_image)
