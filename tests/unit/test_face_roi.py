"""Unit tests for ROI extraction, coordinate mapping, and candidate selection."""

import numpy as np
import pytest

from app.core.contracts import BoundingBox, FaceDetection, Landmark
from app.face.roi import (
    clamp_bbox,
    extract_person_roi,
    landmarks_to_frame_coords,
    roi_to_frame_coords,
    select_best_face_candidate,
)


def test_clamp_bbox():
    raw = BoundingBox(x1=-20.0, y1=-10.0, x2=700.0, y2=500.0)
    clamped = clamp_bbox(raw, frame_width=640, frame_height=480)
    assert clamped.x1 == 0.0
    assert clamped.y1 == 0.0
    assert clamped.x2 <= 640.0
    assert clamped.y2 <= 480.0


def test_extract_person_roi_normal():
    # 640x480 frame
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 128
    person_box = BoundingBox(x1=200.0, y1=100.0, x2=300.0, y2=400.0)

    crop, (rx1, ry1, rx2, ry2) = extract_person_roi(
        frame,
        person_box,
        crop_ratio_y=0.65,
        pad_x=0.15,
        pad_y_top=0.10,
        pad_y_bottom=0.10,
    )
    assert crop.size > 0
    assert crop.shape[0] == (ry2 - ry1)
    assert crop.shape[1] == (rx2 - rx1)
    assert rx1 < 200  # padded horizontally
    assert rx2 > 300
    assert ry1 < 100  # padded upward


def test_extract_person_roi_boundary():
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 128
    # Person at top-left corner
    person_box = BoundingBox(x1=0.0, y1=0.0, x2=100.0, y2=200.0)
    crop, (rx1, ry1, rx2, ry2) = extract_person_roi(frame, person_box)
    assert crop.size > 0
    assert rx1 == 0
    assert ry1 == 0
    assert rx2 <= 640
    assert ry2 <= 480


def test_roi_to_frame_coords():
    # ROI origin at (100, 50)
    fx, fy = roi_to_frame_coords(20.0, 30.0, (100, 50), (480, 640))
    assert fx == 120.0
    assert fy == 80.0


def test_landmarks_to_frame_coords():
    lms = [
        Landmark(x=10.0, y=15.0, name="left_eye"),
        Landmark(x=50.0, y=15.0, name="right_eye"),
    ]
    mapped = landmarks_to_frame_coords(lms, (200, 100), (480, 640))
    assert len(mapped) == 2
    assert mapped[0].x == 210.0
    assert mapped[0].y == 115.0
    assert mapped[1].x == 250.0
    assert mapped[1].y == 115.0


def test_select_best_face_candidate_single():
    person_box = BoundingBox(x1=100.0, y1=100.0, x2=200.0, y2=300.0)
    cand = FaceDetection(
        bbox=BoundingBox(x1=120.0, y1=110.0, x2=180.0, y2=170.0),
        confidence=0.95,
    )
    best = select_best_face_candidate([cand], person_box)
    assert best == cand


def test_select_best_face_candidate_multiple():
    person_box = BoundingBox(x1=100.0, y1=100.0, x2=200.0, y2=300.0)
    # Head face (centered at top of person)
    head_face = FaceDetection(
        bbox=BoundingBox(x1=125.0, y1=110.0, x2=175.0, y2=160.0),
        confidence=0.92,
    )
    # Background or shirt face (at bottom of person)
    shirt_face = FaceDetection(
        bbox=BoundingBox(x1=130.0, y1=260.0, x2=170.0, y2=290.0),
        confidence=0.88,
    )
    best = select_best_face_candidate([head_face, shirt_face], person_box)
    assert best == head_face
