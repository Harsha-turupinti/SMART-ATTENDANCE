"""Unit tests for LabelPlacementEngine."""

from __future__ import annotations

import pytest

from app.core.types import TrackId
from app.visualization.layout import LabelPlacementEngine
from app.visualization.types import StudentOverlay


def _make_overlay(tid: int, px1=10, py1=10, px2=100, py2=200,
                  fx1=None, fy1=None, fx2=None, fy2=None) -> StudentOverlay:
    face = None
    if fx1 is not None:
        face = (fx1, fy1, fx2, fy2)
    return StudentOverlay(
        track_id=TrackId(tid),
        person_bbox=(px1, py1, px2, py2),
        face_bbox=face,
    )


class TestLabelPlacementEngine:
    engine = LabelPlacementEngine()
    W, H = 1280, 720
    LW, LH = 180, 56

    def test_single_student_gets_anchor(self):
        ov = _make_overlay(1, px1=100, py1=100, px2=250, py2=450)
        self.engine.assign([ov], self.W, self.H, self.LW, self.LH)
        assert ov.label_anchor is not None

    def test_anchor_within_frame(self):
        ov = _make_overlay(1, px1=10, py1=10, px2=150, py2=400)
        self.engine.assign([ov], self.W, self.H, self.LW, self.LH)
        ax, ay = ov.label_anchor
        assert 0 <= ax <= self.W - self.LW
        assert 0 <= ay <= self.H - self.LH

    def test_anchor_clamped_near_top_edge(self):
        """Student at very top — label should still be within frame."""
        ov = _make_overlay(1, px1=10, py1=0, px2=150, py2=200)
        self.engine.assign([ov], self.W, self.H, self.LW, self.LH)
        ax, ay = ov.label_anchor
        assert ay >= 0
        assert ax >= 0

    def test_anchor_clamped_near_bottom_edge(self):
        ov = _make_overlay(1, px1=10, py1=600, px2=150, py2=720)
        self.engine.assign([ov], self.W, self.H, self.LW, self.LH)
        ax, ay = ov.label_anchor
        assert ay + self.LH <= self.H + 1  # allow 1px tolerance after clamp

    def test_two_non_overlapping_students_get_separate_anchors(self):
        ov1 = _make_overlay(1, px1=10,  py1=100, px2=120, py2=400)
        ov2 = _make_overlay(2, px1=600, py1=100, px2=720, py2=400)
        self.engine.assign([ov1, ov2], self.W, self.H, self.LW, self.LH)
        assert ov1.label_anchor is not None
        assert ov2.label_anchor is not None
        assert ov1.label_anchor != ov2.label_anchor

    def test_labels_do_not_cover_other_students_faces(self):
        """Label for student 1 must not intersect the face of student 2."""
        # Student 2's face is right above student 1's box
        ov1 = _make_overlay(1, px1=10, py1=300, px2=120, py2=600)
        ov2 = _make_overlay(2, px1=10, py1=50, px2=120, py2=280,
                             fx1=20, fy1=60, fx2=100, fy2=150)
        self.engine.assign([ov1, ov2], self.W, self.H, self.LW, self.LH)
        # ov1's label should not intersect ov2's face
        if ov1.label_anchor and ov2.face_bbox:
            lax, lay = ov1.label_anchor
            lx2, ly2 = lax + self.LW, lay + self.LH
            fx1, fy1, fx2, fy2 = ov2.face_bbox
            h_overlap = lax < fx2 and lx2 > fx1
            v_overlap = lay < fy2 and ly2 > fy1
            assert not (h_overlap and v_overlap), "Label for track 1 covers face of track 2"

    def test_empty_list_does_not_crash(self):
        self.engine.assign([], self.W, self.H, self.LW, self.LH)  # Must not raise

    def test_no_person_bbox_but_face_bbox_still_gets_anchor(self):
        ov = StudentOverlay(
            track_id=TrackId(99),
            person_bbox=None,
            face_bbox=(50, 100, 130, 200),
        )
        self.engine.assign([ov], self.W, self.H, self.LW, self.LH)
        assert ov.label_anchor is not None

    def test_no_boxes_at_all_returns_none_anchor(self):
        ov = StudentOverlay(track_id=TrackId(88))
        self.engine.assign([ov], self.W, self.H, self.LW, self.LH)
        assert ov.label_anchor is None
