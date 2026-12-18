"""Unit tests for ClassroomDemoRenderer.

Smoke tests verifying the renderer does not crash under various conditions
and that Demo/Debug mode render correctly.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.core.types import TrackId
from app.visualization.renderer import ClassroomDemoRenderer
from app.visualization.types import (
    ClassSummary,
    COLOR_LIVE,
    COLOR_NOT_LIVE,
    COLOR_VERIFYING,
    DebugInfo,
    LivenessLabel,
    AttendanceLabel,
    StudentOverlay,
)


def _blank_frame(h=720, w=1280):
    return np.zeros((h, w, 3), dtype=np.uint8)


def _overlay(tid: int, liveness=LivenessLabel.LIVE, name="Test Student",
             person_box=True, face_box=True, att=None, debug=False) -> StudentOverlay:
    color = COLOR_LIVE if liveness == LivenessLabel.LIVE else (
        COLOR_NOT_LIVE if liveness == LivenessLabel.NOT_LIVE else COLOR_VERIFYING
    )
    dbg = DebugInfo(
        track_id=tid,
        track_state="confirmed",
        track_age=30,
        passive_pad_decision="bona_fide",
        passive_pad_live_score=0.92,
        temporal_state="temporal_live",
        recognition_state="identified",
        recognition_student_id=f"s{tid:03d}",
        security_state="live",
    ) if debug else None

    return StudentOverlay(
        track_id=TrackId(tid),
        person_bbox=(10 + tid * 120, 80, 110 + tid * 120, 400) if person_box else None,
        face_bbox=(30 + tid * 120, 100, 90 + tid * 120, 180) if face_box else None,
        person_box_color=color,
        face_box_color=color,
        display_name=name,
        is_identified=(name != "Unknown"),
        liveness_label=liveness,
        liveness_color=color,
        show_liveness=True,
        attendance_label=att,
        attendance_color=COLOR_LIVE if att == AttendanceLabel.PRESENT else COLOR_VERIFYING,
        debug_info=dbg,
    )


def _summary(total=3, present=2, verifying=1, live=2, not_live=0) -> ClassSummary:
    return ClassSummary(
        total=total,
        live=live,
        not_live=not_live,
        verifying=verifying,
        present=present,
        mode="QUICK",
        session_state="ACTIVE",
    )


# ---------------------------------------------------------------------------
# Demo Mode smoke tests
# ---------------------------------------------------------------------------

class TestDemoModeRenderer:
    renderer = ClassroomDemoRenderer(mode="DEMO")

    def test_render_empty_frame_no_crash(self):
        frame = _blank_frame()
        result = self.renderer.render(frame, [], summary=None, camera_live=True)
        assert result is not None
        assert result.shape == frame.shape

    def test_render_returns_ndarray(self):
        frame = _blank_frame()
        result = self.renderer.render(frame, [_overlay(1)], summary=_summary())
        assert isinstance(result, np.ndarray)

    def test_render_one_student(self):
        frame = _blank_frame()
        result = self.renderer.render(frame, [_overlay(1)], summary=_summary(total=1))
        # Result should not be identical to black blank (something was drawn)
        assert not np.array_equal(result, _blank_frame())

    def test_render_five_students(self):
        frame = _blank_frame()
        overlays = [_overlay(i, liveness=LivenessLabel.LIVE, name=f"Student {i}") for i in range(5)]
        result = self.renderer.render(frame, overlays, summary=_summary(total=5, live=5, verifying=0))
        assert result.shape == frame.shape

    def test_render_mixed_liveness_states(self):
        frame = _blank_frame()
        overlays = [
            _overlay(1, liveness=LivenessLabel.LIVE),
            _overlay(2, liveness=LivenessLabel.NOT_LIVE),
            _overlay(3, liveness=LivenessLabel.VERIFYING),
        ]
        result = self.renderer.render(frame, overlays, summary=_summary())
        assert result is not None

    def test_render_no_person_box_only_face_box(self):
        frame = _blank_frame()
        ov = _overlay(5, person_box=False, face_box=True)
        result = self.renderer.render(frame, [ov], summary=_summary(total=1))
        assert result is not None

    def test_render_no_boxes_at_all(self):
        frame = _blank_frame()
        ov = _overlay(6, person_box=False, face_box=False)
        result = self.renderer.render(frame, [ov])
        assert result is not None

    def test_render_camera_offline_state(self):
        frame = _blank_frame()
        result = self.renderer.render(frame, [], summary=None, camera_live=False)
        assert result is not None

    def test_render_with_attendance_label(self):
        frame = _blank_frame()
        ov = _overlay(1, att=AttendanceLabel.PRESENT)
        result = self.renderer.render(frame, [ov], summary=_summary())
        assert result is not None

    def test_render_ten_students(self):
        frame = _blank_frame()
        overlays = [_overlay(i, liveness=LivenessLabel.LIVE) for i in range(10)]
        result = self.renderer.render(frame, overlays, summary=_summary(total=10, live=10, verifying=0))
        assert result.shape == frame.shape

    def test_original_frame_not_modified(self):
        frame = _blank_frame()
        original = frame.copy()
        self.renderer.render(frame, [_overlay(1)])
        assert np.array_equal(frame, original), "render() must not modify the input frame"


# ---------------------------------------------------------------------------
# Debug Mode smoke tests
# ---------------------------------------------------------------------------

class TestDebugModeRenderer:
    renderer = ClassroomDemoRenderer(mode="DEBUG")

    def test_render_debug_mode_no_crash(self):
        frame = _blank_frame()
        overlays = [_overlay(1, debug=True)]
        result = self.renderer.render(frame, overlays, summary=_summary(total=1))
        assert result is not None

    def test_render_multiple_debug_cards(self):
        frame = _blank_frame()
        overlays = [_overlay(i, debug=True, name=f"Student {i}") for i in range(3)]
        result = self.renderer.render(frame, overlays, summary=_summary(total=3))
        assert result.shape == frame.shape

    def test_debug_mode_no_crash_when_debug_info_none(self):
        """Debug mode should degrade gracefully if DebugInfo is missing."""
        frame = _blank_frame()
        ov = _overlay(1, debug=False)  # debug_info=None
        renderer = ClassroomDemoRenderer(mode="DEBUG")
        result = renderer.render(frame, [ov])
        assert result is not None


# ---------------------------------------------------------------------------
# Mode toggle
# ---------------------------------------------------------------------------

class TestModeToggle:
    def test_toggle_demo_to_debug(self):
        r = ClassroomDemoRenderer(mode="DEMO")
        r.toggle_mode()
        assert r.mode == "DEBUG"

    def test_toggle_debug_to_demo(self):
        r = ClassroomDemoRenderer(mode="DEBUG")
        r.toggle_mode()
        assert r.mode == "DEMO"

    def test_toggle_twice_returns_to_original(self):
        r = ClassroomDemoRenderer(mode="DEMO")
        r.toggle_mode()
        r.toggle_mode()
        assert r.mode == "DEMO"

    def test_mode_toggle_does_not_crash_during_render(self):
        """Toggling mode mid-render cycle must not corrupt state."""
        r = ClassroomDemoRenderer(mode="DEMO")
        frame = _blank_frame()
        r.render(frame, [_overlay(1)])
        r.toggle_mode()
        result = r.render(frame, [_overlay(1, debug=True)])
        assert result is not None


# ---------------------------------------------------------------------------
# Taking attendance UI state
# ---------------------------------------------------------------------------

class TestAttendanceSummaryUI:
    renderer = ClassroomDemoRenderer(mode="DEMO")

    def test_taking_attendance_flag_renders_without_crash(self):
        frame = _blank_frame()
        s = _summary()
        s.taking_attendance = True
        s.attendance_elapsed_s = 5.0
        s.attendance_target_s = 15.0
        result = self.renderer.render(frame, [], summary=s)
        assert result is not None

    def test_idle_button_renders_without_crash(self):
        frame = _blank_frame()
        s = _summary()
        s.taking_attendance = False
        result = self.renderer.render(frame, [], summary=s)
        assert result is not None


# ---------------------------------------------------------------------------
# Frame size variants
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("h,w", [
    (480, 640),
    (720, 1280),
    (768, 1366),
    (1080, 1920),
])
def test_render_various_resolutions(h, w):
    renderer = ClassroomDemoRenderer(mode="DEMO")
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    overlays = [_overlay(i) for i in range(3)]
    result = renderer.render(frame, overlays, summary=_summary(total=3))
    assert result.shape == (h, w, 3)
