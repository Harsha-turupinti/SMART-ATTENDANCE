"""Unit tests for PipelineResultAdapter.

Validates that the adapter correctly maps PipelineResult contracts to
StudentOverlay objects without cross-track contamination or AI logic.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
from unittest.mock import MagicMock

import pytest

from app.core.contracts import (
    BoundingBox,
    DetectionSecurityStatus,
    Evidence,
    FaceDetection,
    LivenessResult,
    PersonTrack,
    RecognitionResult,
    TemporalLivenessObservation,
)
from app.core.types import (
    DetectionSecurityState,
    EvidenceOverallState,
    LivenessState,
    PadDecision,
    RecognitionState,
    StudentAttendanceState,
    TemporalLivenessState,
    TrackId,
    TrackState,
)
from app.visualization.adapter import PipelineResultAdapter
from app.visualization.types import LivenessLabel, AttendanceLabel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bbox(x1=10, y1=10, x2=100, y2=200):
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)


def _track(tid: int, bbox=None):
    return PersonTrack(
        track_id=TrackId(tid),
        source_id="test",
        bbox=bbox or _bbox(),
        track_state=TrackState.CONFIRMED,
    )


def _face(tid: int):
    return FaceDetection(
        bbox=_bbox(20, 20, 80, 100),
        confidence=0.9,
        track_id=TrackId(tid),
    )


def _sec_status(tid: int, state: DetectionSecurityState):
    return DetectionSecurityStatus(
        source_id="test",
        track_id=TrackId(tid),
        frame_id=1,
        timestamp=datetime.now(timezone.utc),
        person_detected=True,
        face_detected=state != DetectionSecurityState.NO_FACE,
        security_state=state,
    )


def _rec_result(tid: int, state: RecognitionState, name: Optional[str] = None, sid: Optional[str] = None):
    return RecognitionResult(
        track_id=TrackId(tid),
        state=state,
        student_name=name,
        student_id=sid,
        is_recognized=(state == RecognitionState.IDENTIFIED),
    )


def _pipeline_result(tracks=None, faces=None, sec_statuses=None, rec_results=None,
                     liveness_results=None, temporal_obs=None, evidences=None, qualities=None):
    r = MagicMock()
    r.tracks = tracks or []
    r.faces = faces or []
    r.security_statuses = sec_statuses or []
    r.recognition_results = rec_results or []
    r.liveness_results = liveness_results or []
    r.temporal_observations = temporal_obs or []
    r.evidences = evidences or []
    r.qualities = qualities or []
    return r


# ---------------------------------------------------------------------------
# Tests: Liveness label mapping
# ---------------------------------------------------------------------------

class TestLivenessMapping:
    """Verifies that security_state → liveness label is faithful to existing pipeline state."""

    adapter = PipelineResultAdapter()

    def _overlays(self, security_state: DetectionSecurityState):
        tid = 1
        result = _pipeline_result(
            tracks=[_track(tid)],
            faces=[_face(tid)],
            sec_statuses=[_sec_status(tid, security_state)],
        )
        overlays, _ = self.adapter.build_overlays(result)
        return overlays

    def test_live_state_maps_to_live_label(self):
        overlays = self._overlays(DetectionSecurityState.LIVE)
        assert len(overlays) == 1
        assert overlays[0].liveness_label == LivenessLabel.LIVE

    def test_not_live_state_maps_to_not_live_label(self):
        overlays = self._overlays(DetectionSecurityState.NOT_LIVE)
        assert overlays[0].liveness_label == LivenessLabel.NOT_LIVE

    def test_pad_pending_maps_to_verifying(self):
        overlays = self._overlays(DetectionSecurityState.PAD_PENDING)
        assert overlays[0].liveness_label == LivenessLabel.VERIFYING

    def test_uncertain_maps_to_verifying(self):
        overlays = self._overlays(DetectionSecurityState.UNCERTAIN)
        assert overlays[0].liveness_label == LivenessLabel.VERIFYING

    def test_quality_insufficient_maps_to_verifying(self):
        overlays = self._overlays(DetectionSecurityState.QUALITY_INSUFFICIENT)
        assert overlays[0].liveness_label == LivenessLabel.VERIFYING

    def test_pad_error_maps_to_verifying(self):
        overlays = self._overlays(DetectionSecurityState.PAD_ERROR)
        assert overlays[0].liveness_label == LivenessLabel.VERIFYING

    def test_no_face_does_not_show_live_label(self):
        overlays = self._overlays(DetectionSecurityState.NO_FACE)
        # Should not show LIVE or NOT LIVE when there's no face
        assert overlays[0].liveness_label != LivenessLabel.LIVE
        assert overlays[0].liveness_label != LivenessLabel.NOT_LIVE


# ---------------------------------------------------------------------------
# Tests: Identity mapping
# ---------------------------------------------------------------------------

class TestIdentityMapping:
    adapter = PipelineResultAdapter()

    def test_identified_student_shows_name(self):
        tid = 2
        result = _pipeline_result(
            tracks=[_track(tid)],
            sec_statuses=[_sec_status(tid, DetectionSecurityState.LIVE)],
            rec_results=[_rec_result(tid, RecognitionState.IDENTIFIED, name="Harsha Vardhan", sid="s001")],
        )
        overlays, _ = self.adapter.build_overlays(result)
        assert overlays[0].display_name == "Harsha Vardhan"
        assert overlays[0].is_identified is True

    def test_unknown_shows_unknown(self):
        tid = 3
        result = _pipeline_result(
            tracks=[_track(tid)],
            sec_statuses=[_sec_status(tid, DetectionSecurityState.LIVE)],
            rec_results=[_rec_result(tid, RecognitionState.UNKNOWN)],
        )
        overlays, _ = self.adapter.build_overlays(result)
        assert overlays[0].display_name == "Unknown"
        assert overlays[0].is_identified is False

    def test_no_recognition_result_shows_unknown(self):
        tid = 4
        result = _pipeline_result(
            tracks=[_track(tid)],
            sec_statuses=[_sec_status(tid, DetectionSecurityState.LIVE)],
        )
        overlays, _ = self.adapter.build_overlays(result)
        assert overlays[0].display_name == "Unknown"


# ---------------------------------------------------------------------------
# Tests: No cross-track contamination
# ---------------------------------------------------------------------------

class TestCrossTrackIsolation:
    adapter = PipelineResultAdapter()

    def test_two_tracks_independent_liveness(self):
        """Track 1 LIVE, Track 2 NOT_LIVE — labels must not bleed."""
        result = _pipeline_result(
            tracks=[_track(1), _track(2, bbox=_bbox(200, 200, 300, 400))],
            faces=[_face(1), FaceDetection(bbox=_bbox(210, 210, 270, 290), confidence=0.9, track_id=TrackId(2))],
            sec_statuses=[
                _sec_status(1, DetectionSecurityState.LIVE),
                _sec_status(2, DetectionSecurityState.NOT_LIVE),
            ],
        )
        overlays, _ = self.adapter.build_overlays(result)
        by_tid = {int(ov.track_id): ov for ov in overlays}
        assert by_tid[1].liveness_label == LivenessLabel.LIVE
        assert by_tid[2].liveness_label == LivenessLabel.NOT_LIVE

    def test_two_tracks_independent_identity(self):
        """Track 1 identified, Track 2 unknown — names must not bleed."""
        result = _pipeline_result(
            tracks=[_track(1), _track(2)],
            sec_statuses=[
                _sec_status(1, DetectionSecurityState.LIVE),
                _sec_status(2, DetectionSecurityState.LIVE),
            ],
            rec_results=[
                _rec_result(1, RecognitionState.IDENTIFIED, name="Alice", sid="s001"),
                _rec_result(2, RecognitionState.UNKNOWN),
            ],
        )
        overlays, _ = self.adapter.build_overlays(result)
        by_tid = {int(ov.track_id): ov for ov in overlays}
        assert by_tid[1].display_name == "Alice"
        assert by_tid[2].display_name == "Unknown"

    def test_no_duplicate_overlays(self):
        """Each track_id must produce exactly one overlay."""
        result = _pipeline_result(
            tracks=[_track(1), _track(2), _track(3)],
            sec_statuses=[
                _sec_status(1, DetectionSecurityState.LIVE),
                _sec_status(2, DetectionSecurityState.PAD_PENDING),
                _sec_status(3, DetectionSecurityState.NOT_LIVE),
            ],
        )
        overlays, _ = self.adapter.build_overlays(result)
        tids = [int(ov.track_id) for ov in overlays]
        assert len(tids) == len(set(tids)), "Duplicate track IDs found in overlays"


# ---------------------------------------------------------------------------
# Tests: Attendance state mapping
# ---------------------------------------------------------------------------

class TestAttendanceMapping:
    adapter = PipelineResultAdapter()

    def _mock_engine(self, sid: str, state: StudentAttendanceState):
        record = MagicMock()
        record.state = state
        engine = MagicMock()
        engine.get_all_records.return_value = {sid: record}
        engine.active_session_id = "sess_001"
        engine._active_session = None
        return engine

    def test_present_state_shows_present_label(self):
        tid = 10
        eng = self._mock_engine("s010", StudentAttendanceState.PRESENT)
        result = _pipeline_result(
            tracks=[_track(tid)],
            sec_statuses=[_sec_status(tid, DetectionSecurityState.LIVE)],
            rec_results=[_rec_result(tid, RecognitionState.IDENTIFIED, name="Bob", sid="s010")],
        )
        overlays, _ = self.adapter.build_overlays(result, attendance_engine=eng)
        assert overlays[0].attendance_label == AttendanceLabel.PRESENT

    def test_spoof_blocked_shows_blocked(self):
        tid = 11
        eng = self._mock_engine("s011", StudentAttendanceState.SPOOF_BLOCKED)
        result = _pipeline_result(
            tracks=[_track(tid)],
            sec_statuses=[_sec_status(tid, DetectionSecurityState.NOT_LIVE)],
            rec_results=[_rec_result(tid, RecognitionState.IDENTIFIED, name="Eve", sid="s011")],
        )
        overlays, _ = self.adapter.build_overlays(result, attendance_engine=eng)
        assert overlays[0].attendance_label == AttendanceLabel.BLOCKED

    def test_no_session_record_shows_no_attendance_label(self):
        tid = 12
        result = _pipeline_result(
            tracks=[_track(tid)],
            sec_statuses=[_sec_status(tid, DetectionSecurityState.PAD_PENDING)],
        )
        overlays, _ = self.adapter.build_overlays(result, attendance_engine=None)
        assert overlays[0].attendance_label is None


# ---------------------------------------------------------------------------
# Tests: Class summary
# ---------------------------------------------------------------------------

class TestClassSummary:
    adapter = PipelineResultAdapter()

    def test_summary_counts_correct(self):
        result = _pipeline_result(
            tracks=[_track(1), _track(2), _track(3)],
            sec_statuses=[
                _sec_status(1, DetectionSecurityState.LIVE),
                _sec_status(2, DetectionSecurityState.NOT_LIVE),
                _sec_status(3, DetectionSecurityState.PAD_PENDING),
            ],
        )
        _, summary = self.adapter.build_overlays(result)
        assert summary.total == 3
        assert summary.live == 1
        assert summary.not_live == 1
        assert summary.verifying == 1

    def test_empty_result_gives_zero_totals(self):
        result = _pipeline_result()
        _, summary = self.adapter.build_overlays(result)
        assert summary.total == 0
        assert summary.live == 0
