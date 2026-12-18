"""Unit tests for head pose estimation and classification."""

import numpy as np
import pytest

from app.core.contracts import Landmark
from app.core.types import PoseState
from app.face.pose import classify_pose, estimate_head_pose, is_pose_acceptable


def _make_landmarks(dx_nose=0.0, dy_eyes=0.0):
    # Base canonical frontal 2D points centered around (100, 100)
    return [
        Landmark(x=80.0, y=85.0 - dy_eyes, name="left_eye"),
        Landmark(x=120.0, y=85.0 + dy_eyes, name="right_eye"),
        Landmark(x=100.0 + dx_nose, y=105.0, name="nose"),
        Landmark(x=85.0, y=120.0, name="left_mouth"),
        Landmark(x=115.0, y=120.0, name="right_mouth"),
    ]


def test_frontal_head_pose():
    lms = _make_landmarks(dx_nose=0.0, dy_eyes=0.0)
    pitch, yaw, roll = estimate_head_pose(lms)
    assert abs(yaw) < 20.0
    assert abs(pitch) < 20.0
    assert abs(roll) < 10.0
    assert is_pose_acceptable(pitch, yaw, roll)


def test_turned_head_pose():
    # Shift nose significantly to the left -> yaw turn
    lms = _make_landmarks(dx_nose=-15.0, dy_eyes=0.0)
    pitch, yaw, roll = estimate_head_pose(lms)
    assert abs(yaw) > 20.0


def test_tilted_head_pose():
    # Tilt eye axis -> roll
    lms = _make_landmarks(dx_nose=0.0, dy_eyes=10.0)
    pitch, yaw, roll = estimate_head_pose(lms)
    assert abs(roll) > 10.0


def test_classify_pose():
    assert classify_pose(pitch=5.0, yaw=8.0, roll=2.0) == PoseState.FRONTAL
    assert classify_pose(pitch=15.0, yaw=30.0, roll=5.0) == PoseState.SLIGHT_TURN
    assert classify_pose(pitch=50.0, yaw=10.0, roll=5.0) == PoseState.PROFILE
    assert classify_pose(pitch=5.0, yaw=60.0, roll=5.0) == PoseState.PROFILE
