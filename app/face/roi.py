"""Region of Interest (ROI) extraction and coordinate transformations for face detection.

Face detection operates primarily on person crops (specifically the upper body / head region)
extracted from Multi-Object Tracking tracks. This module provides robust bounding box
manipulation, ROI cropping, coordinate un-mapping back to full-frame space, and
candidate selection.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from app.core.contracts import BoundingBox, FaceDetection, Landmark

logger = logging.getLogger("smart_attendance.face.roi")


def clamp_bbox(
    bbox: BoundingBox,
    frame_width: int,
    frame_height: int,
) -> BoundingBox:
    """Clamp bounding box coordinates to frame boundaries with integer coordinates."""
    x1 = max(0.0, min(float(bbox.x1), float(frame_width - 1)))
    y1 = max(0.0, min(float(bbox.y1), float(frame_height - 1)))
    x2 = max(x1 + 1.0, min(float(bbox.x2), float(frame_width)))
    y2 = max(y1 + 1.0, min(float(bbox.y2), float(frame_height)))
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)


def extract_person_roi(
    frame_bgr: np.ndarray,
    person_bbox: BoundingBox,
    crop_ratio_y: float = 0.65,
    pad_x: float = 0.15,
    pad_y_top: float = 0.10,
    pad_y_bottom: float = 0.10,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Extract upper-body / head ROI from a person detection for targeted face detection.

    Args:
        frame_bgr: Source image frame as a NumPy array (H, W, C).
        person_bbox: Bounding box of the tracked person in full-frame coordinates.
        crop_ratio_y: Fraction of person height to retain from top (0.65 = upper 65%).
        pad_x: Horizontal padding ratio applied to both sides.
        pad_y_top: Vertical upward padding ratio.
        pad_y_bottom: Vertical downward padding ratio on the cropped portion.

    Returns:
        tuple of:
            - roi_crop: Cropped BGR image slice (H_roi, W_roi, C). Empty array if invalid.
            - (rx1, ry1, rx2, ry2): Bounding box of the crop in full-frame integer coordinates.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return np.empty((0, 0, 3), dtype=np.uint8), (0, 0, 0, 0)

    h_frame, w_frame = frame_bgr.shape[:2]
    pw = max(1.0, person_bbox.width)
    ph = max(1.0, person_bbox.height)

    # Focus on head / upper torso
    target_top = person_bbox.y1 - (ph * pad_y_top)
    target_bottom = person_bbox.y1 + (ph * crop_ratio_y) + (ph * pad_y_bottom)
    target_left = person_bbox.x1 - (pw * pad_x)
    target_right = person_bbox.x2 + (pw * pad_x)

    rx1 = max(0, int(np.floor(target_left)))
    ry1 = max(0, int(np.floor(target_top)))
    rx2 = min(w_frame, int(np.ceil(target_right)))
    ry2 = min(h_frame, int(np.ceil(target_bottom)))

    if rx2 <= rx1 or ry2 <= ry1:
        return np.empty((0, 0, 3), dtype=frame_bgr.dtype), (0, 0, 0, 0)

    crop = frame_bgr[ry1:ry2, rx1:rx2].copy()
    return crop, (rx1, ry1, rx2, ry2)


def roi_to_frame_coords(
    x: float,
    y: float,
    roi_origin: tuple[int, int],
    frame_shape: tuple[int, int],
) -> tuple[float, float]:
    """Map coordinate from ROI crop space back to full-frame space."""
    rx1, ry1 = roi_origin
    h_frame, w_frame = frame_shape[:2]

    fx = max(0.0, min(float(x + rx1), float(w_frame)))
    fy = max(0.0, min(float(y + ry1), float(h_frame)))
    return fx, fy


def landmarks_to_frame_coords(
    landmarks: list[Landmark],
    roi_origin: tuple[int, int],
    frame_shape: tuple[int, int],
) -> list[Landmark]:
    """Translate 2D facial landmarks from ROI crop coordinates to full-frame coordinates."""
    if not landmarks:
        return []

    rx1, ry1 = roi_origin
    h_frame, w_frame = frame_shape[:2]

    out: list[Landmark] = []
    for lm in landmarks:
        fx = max(0.0, min(float(lm.x + rx1), float(w_frame)))
        fy = max(0.0, min(float(lm.y + ry1), float(h_frame)))
        out.append(Landmark(x=fx, y=fy, name=lm.name, score=lm.score))
    return out


def select_best_face_candidate(
    candidates: list[FaceDetection],
    person_bbox: BoundingBox,
) -> Optional[FaceDetection]:
    """Select the most representative face candidate within a person detection region.

    When multiple faces are detected inside a single person crop (e.g. background
    bystanders visible behind person shoulder, graphic t-shirts), this algorithm scores
    candidates by prioritizing:
      1. Confidence score.
      2. Centrality relative to upper center of person box (the natural head location).
      3. Plausible face-to-body area ratio.

    Args:
        candidates: List of face detections in full-frame coordinates.
        person_bbox: Tracked person bounding box in full-frame coordinates.

    Returns:
        Best FaceDetection candidate, or None if candidate list is empty.
    """
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    # Target head center is horizontally centered, ~20% down from person top
    target_x = (person_bbox.x1 + person_bbox.x2) / 2.0
    target_y = person_bbox.y1 + 0.20 * person_bbox.height
    person_dim = max(1.0, max(person_bbox.width, person_bbox.height))

    best_cand: Optional[FaceDetection] = None
    best_score = -1.0

    for cand in candidates:
        cx, cy = cand.bbox.center
        dist = np.hypot(cx - target_x, cy - target_y)
        norm_dist = dist / person_dim

        # Distance penalty: faces far from top center are penalised
        dist_factor = max(0.0, 1.0 - 0.7 * norm_dist)

        # Scale factor: face shouldn't be larger than person
        area_ratio = cand.bbox.area / max(1.0, person_bbox.area)
        size_factor = 1.0 if area_ratio <= 0.5 else max(0.1, 1.0 - (area_ratio - 0.5))

        score = float(cand.confidence) * dist_factor * size_factor
        if score > best_score:
            best_score = score
            best_cand = cand

    return best_cand
