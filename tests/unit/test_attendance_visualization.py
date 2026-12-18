"""Unit tests for Phase 9 Attendance Visualizer.

Tests rendering of HUD attendance badges, pill tag labels, and state colors.
"""

import numpy as np
import pytest

from app.attendance.record import StudentSessionRecord
from app.attendance.visualization import AttendanceVisualizer
from app.core.contracts import BoundingBox, PersonTrack
from app.core.types import PersonState, StudentAttendanceState, StudentId, TrackId, TrackState


class TestAttendanceVisualizer:
    """Test AttendanceVisualizer HUD overlays."""

    def test_empty_canvas_or_empty_records(self) -> None:
        visualizer = AttendanceVisualizer()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Empty tracks/records
        out = visualizer.render(frame, [], [])
        assert np.array_equal(out, frame)

        # Empty image
        assert visualizer.render(np.empty((0, 0, 3), dtype=np.uint8), [], []).size == 0

    def test_render_present_student(self) -> None:
        visualizer = AttendanceVisualizer()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        track = PersonTrack(
            track_id=TrackId(101),
            bbox=BoundingBox(x1=100, y1=100, x2=200, y2=300),
            confidence=0.9,
            state=PersonState.TRACKING,
            track_state=TrackState.CONFIRMED,
        )

        record = StudentSessionRecord.create(StudentId("STU001"), "Alice")
        record.state = StudentAttendanceState.PRESENT
        record.associate_track(TrackId(101))

        out = visualizer.render(frame, [track], [record])
        assert out.shape == frame.shape
        # Pixels must be modified where badge is drawn
        assert not np.array_equal(out, frame)

    def test_format_labels_across_states(self) -> None:
        visualizer = AttendanceVisualizer()
        record = StudentSessionRecord.create(StudentId("STU001"), "Alice")

        record.state = StudentAttendanceState.PRESENT
        assert "PRESENT: [STU001] Alice" == visualizer._format_label(record)

        record.state = StudentAttendanceState.VERIFYING
        record.valid_observation_count = 3
        assert "VERIFYING: [STU001] (3 obs)" == visualizer._format_label(record)

        record.state = StudentAttendanceState.SPOOF_BLOCKED
        assert "SPOOF BLOCKED: [STU001]" == visualizer._format_label(record)

        record.state = StudentAttendanceState.AMBIGUOUS
        assert "AMBIGUOUS: [STU001]" == visualizer._format_label(record)

        record.state = StudentAttendanceState.TEMPORARILY_UNOBSERVED
        assert "UNOBSERVED: [STU001]" == visualizer._format_label(record)

        record.state = StudentAttendanceState.LEFT
        assert "LEFT: [STU001]" == visualizer._format_label(record)
