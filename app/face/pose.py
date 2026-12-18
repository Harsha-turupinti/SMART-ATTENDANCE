"""Head pose estimation (yaw, pitch, roll) from 5-point facial landmarks.

Uses anthropometric 3D canonical model with OpenCV solvePnP (SQPNP) and
a closed-form geometric fallback for zero-failure performance.
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from app.core.contracts import Landmark
from app.core.types import PoseState

logger = logging.getLogger("smart_attendance.face.pose")

# Standard canonical 3D facial landmarks (anthropometric proportions in mm)
# Points: [Left eye, Right eye, Nose tip, Left mouth corner, Right mouth corner]
CANONICAL_3D_POINTS = np.array(
    [
        [-38.0, -20.0, 0.0],   # Left eye (viewer's left / subject's right)
        [38.0, -20.0, 0.0],    # Right eye (viewer's right / subject's left)
        [0.0, 10.0, 25.0],     # Nose tip (protrudes forward in +Z)
        [-25.0, 35.0, 0.0],    # Left mouth corner
        [25.0, 35.0, 0.0],     # Right mouth corner
    ],
    dtype=np.float64,
)


def _landmarks_to_array(landmarks: list[Landmark] | np.ndarray) -> np.ndarray:
    """Convert landmarks to a (5, 2) float64 numpy array."""
    if isinstance(landmarks, np.ndarray):
        arr = landmarks.astype(np.float64)
        if arr.shape == (5, 2):
            return arr
        if arr.shape == (10,):
            return arr.reshape((5, 2))
        raise ValueError(f"Expected array shape (5, 2), got {arr.shape}")

    if len(landmarks) != 5:
        raise ValueError(f"Expected 5 landmarks, got {len(landmarks)}")

    return np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float64)


def estimate_pose_geometric(pts: np.ndarray) -> tuple[float, float, float]:
    """Fast closed-form geometric pose estimation from 5 landmarks.

    Args:
        pts: (5, 2) array of coordinates: [left_eye, right_eye, nose, left_mouth, right_mouth].

    Returns:
        tuple (pitch, yaw, roll) in degrees in range [-90.0, 90.0].
    """
    le, re, nose, lm, rm = pts[0], pts[1], pts[2], pts[3], pts[4]

    # 1. Roll: angle between eyes
    dx = float(re[0] - le[0])
    dy = float(re[1] - le[1])
    roll = float(np.degrees(np.arctan2(dy, dx)))

    # Rotate landmarks around eye midpoint to normalize roll
    eye_mid = (le + re) / 2.0
    angle_rad = -np.radians(roll)
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    rot_matrix = np.array([[c, -s], [s, c]], dtype=np.float64)

    rotated = (pts - eye_mid) @ rot_matrix.T
    r_le, r_re, r_nose = rotated[0], rotated[1], rotated[2]
    r_lm, r_rm = rotated[3], rotated[4]

    # 2. Yaw: horizontal deviation of nose from eye midpoint
    eye_dist = float(r_re[0] - r_le[0])
    if eye_dist > 1e-4:
        norm_offset = float(r_nose[0]) / (eye_dist / 2.0)
        norm_offset = float(np.clip(norm_offset, -0.95, 0.95))
        yaw = float(np.degrees(np.arcsin(norm_offset)) * 0.9)
    else:
        yaw = 0.0

    # 3. Pitch: vertical deviation of nose from canonical eye-mouth baseline
    mouth_y = float((r_lm[1] + r_rm[1]) / 2.0)
    vert_dist = float(mouth_y - r_le[1])
    if vert_dist > 1e-4:
        expected_nose_y = float(r_le[1] + 0.55 * vert_dist)
        norm_vert_offset = float((r_nose[1] - expected_nose_y) / vert_dist)
        norm_vert_offset = float(np.clip(norm_vert_offset * 2.0, -0.95, 0.95))
        pitch = float(np.degrees(np.arcsin(norm_vert_offset)))
    else:
        pitch = 0.0

    return (
        float(np.clip(pitch, -90.0, 90.0)),
        float(np.clip(yaw, -90.0, 90.0)),
        float(np.clip(roll, -90.0, 90.0)),
    )


def estimate_pose_pnp(
    pts: np.ndarray,
    image_shape: tuple[int, int] = (640, 640),
) -> tuple[float, float, float]:
    """Perspective-n-Point pose estimation using SQPNP.

    Args:
        pts: (5, 2) array of coordinates.
        image_shape: (height, width) for intrinsic matrix estimation.

    Returns:
        tuple (pitch, yaw, roll) in degrees.
    """
    h, w = image_shape[:2]
    focal_length = float(max(w, h))
    center = (float(w / 2.0), float(h / 2.0))
    cam_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, _ = cv2.solvePnP(
        CANONICAL_3D_POINTS,
        pts,
        cam_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_SQPNP,
    )
    if not success:
        return estimate_pose_geometric(pts)

    rmat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

    pitch = float(np.clip(angles[0], -90.0, 90.0))
    yaw = float(np.clip(angles[1], -90.0, 90.0))
    roll = float(np.clip(angles[2], -90.0, 90.0))
    return pitch, yaw, roll


def estimate_head_pose(
    landmarks: list[Landmark] | np.ndarray,
    image_shape: Optional[tuple[int, int]] = None,
    method: str = "auto",
) -> tuple[float, float, float]:
    """Estimate head pose (pitch, yaw, roll) in degrees.

    Args:
        landmarks: 5 facial landmarks or (5, 2) numpy array.
        image_shape: Optional (height, width).
        method: 'auto', 'pnp', or 'geometric'.

    Returns:
        tuple of (pitch, yaw, roll) in degrees.
    """
    pts = _landmarks_to_array(landmarks)
    shape = image_shape if image_shape is not None else (640, 640)

    # Geometric roll from eye baseline is in-plane and 100% stable
    geom_pitch, geom_yaw, geom_roll = estimate_pose_geometric(pts)

    if method == "geometric":
        return geom_pitch, geom_yaw, geom_roll

    try:
        pnp_pitch, pnp_yaw, _ = estimate_pose_pnp(pts, shape)
        return pnp_pitch, pnp_yaw, geom_roll
    except Exception as exc:
        logger.debug("PnP pose estimation failed (%s); falling back to geometric", exc)
        return geom_pitch, geom_yaw, geom_roll


def classify_pose(
    pitch: float,
    yaw: float,
    roll: float,
    max_pitch: float = 20.0,
    max_yaw: float = 25.0,
    max_roll: float = 15.0,
) -> PoseState:
    """Classify Euler angles into a qualitative PoseState.

    Args:
        pitch: Pitch angle in degrees.
        yaw: Yaw angle in degrees.
        roll: Roll angle in degrees.
        max_pitch: Acceptable absolute pitch threshold.
        max_yaw: Acceptable absolute yaw threshold.
        max_roll: Acceptable absolute roll threshold.

    Returns:
        PoseState: FRONTAL, SLIGHT_TURN, PROFILE, or UNACCEPTABLE.
    """
    abs_pitch = abs(pitch)
    abs_yaw = abs(yaw)
    abs_roll = abs(roll)

    if abs_yaw > 45.0 or abs_pitch > 45.0 or abs_roll > 35.0:
        return PoseState.PROFILE

    if abs_yaw <= max_yaw and abs_pitch <= max_pitch and abs_roll <= max_roll:
        return PoseState.FRONTAL

    if abs_yaw <= (max_yaw * 1.5) and abs_pitch <= (max_pitch * 1.5):
        return PoseState.SLIGHT_TURN

    return PoseState.UNACCEPTABLE


def is_pose_acceptable(
    pitch: float,
    yaw: float,
    roll: float,
    max_pitch: float = 20.0,
    max_yaw: float = 25.0,
    max_roll: float = 15.0,
) -> bool:
    """Convenience boolean check for acceptable frontal head pose."""
    return (
        abs(pitch) <= max_pitch
        and abs(yaw) <= max_yaw
        and abs(roll) <= max_roll
    )
