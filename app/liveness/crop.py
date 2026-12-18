"""Face crop extraction utilities for PAD inference.

Provides standardized face crop functions that match the specific
preprocessing requirements of anti-spoofing models (e.g., 2.7× scale
expansion for MiniFASNet V2).

All functions operate on BGR numpy arrays and return BGR numpy arrays.
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from app.core.contracts import BoundingBox

logger = logging.getLogger(__name__)


def get_scaled_crop_bbox(
    frame_shape: tuple[int, int],
    face_bbox: BoundingBox,
    scale: float = 2.7,
) -> Optional[tuple[int, int, int, int]]:
    """Calculate scaled face crop coordinates with boundary shifting.

    Preserves the rectangular face aspect ratio by scaling (box_w * scale, box_h * scale).
    If boundary limits are reached, the window is shifted to retain full crop size
    rather than truncated/clamped.

    Args:
        frame_shape: (H, W) of the frame image.
        face_bbox: Face bounding box.
        scale: Expansion factor (default 2.7 for MiniFASNet V2).

    Returns:
        (x1, y1, x2, y2) pixel slice boundaries, or None if degenerate.
    """
    src_h, src_w = frame_shape[:2]
    box_w = face_bbox.width
    box_h = face_bbox.height

    if box_w <= 0 or box_h <= 0 or src_w < 4 or src_h < 4:
        return None

    # Limit scale to frame dimensions
    eff_scale = min((src_h - 1) / box_h, min((src_w - 1) / box_w, scale))
    if eff_scale <= 0:
        return None

    new_width = box_w * eff_scale
    new_height = box_h * eff_scale
    center_x = box_w / 2.0 + face_bbox.x1
    center_y = box_h / 2.0 + face_bbox.y1

    left_top_x = center_x - new_width / 2.0
    left_top_y = center_y - new_height / 2.0
    right_bottom_x = center_x + new_width / 2.0
    right_bottom_y = center_y + new_height / 2.0

    # Shift window away from boundaries to preserve aspect ratio & scale
    if left_top_x < 0:
        right_bottom_x -= left_top_x
        left_top_x = 0.0

    if left_top_y < 0:
        right_bottom_y -= left_top_y
        left_top_y = 0.0

    if right_bottom_x > src_w - 1:
        left_top_x -= (right_bottom_x - src_w + 1)
        right_bottom_x = float(src_w - 1)

    if right_bottom_y > src_h - 1:
        left_top_y -= (right_bottom_y - src_h + 1)
        right_bottom_y = float(src_h - 1)

    x1 = int(max(0, left_top_x))
    y1 = int(max(0, left_top_y))
    x2 = int(min(src_w, right_bottom_x + 1))
    y2 = int(min(src_h, right_bottom_y + 1))

    if (x2 - x1) < 4 or (y2 - y1) < 4:
        return None

    return x1, y1, x2, y2


def extract_scaled_face_crop(
    frame_image: np.ndarray,
    face_bbox: BoundingBox,
    scale: float = 2.7,
    output_size: tuple[int, int] = (80, 80),
) -> Optional[np.ndarray]:
    """Extract a scaled face crop centered on the face bounding box.

    The crop is expanded by ``scale`` factor around the face center,
    shifted away from boundaries to preserve aspect ratio, and resized to ``output_size``.

    This matches the exact preprocessing used by MiniFASNet V2.

    Args:
        frame_image: BGR image array (H, W, C).
        face_bbox: Face bounding box in frame coordinates.
        scale: Expansion factor (2.7 for MiniFASNet V2).
        output_size: Target (width, height) for the crop.

    Returns:
        Resized BGR crop of shape (output_size[1], output_size[0], 3),
        or None if the crop is degenerate.
    """
    if frame_image is None or frame_image.ndim < 2:
        return None

    coords = get_scaled_crop_bbox(frame_image.shape[:2], face_bbox, scale=scale)
    if coords is None:
        return None

    x1, y1, x2, y2 = coords
    crop = frame_image[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    # Resize to model input size
    try:
        resized = cv2.resize(crop, output_size, interpolation=cv2.INTER_LINEAR)
    except cv2.error:
        logger.warning("Failed to resize face crop for PAD inference")
        return None

    return resized


def extract_face_region(
    frame_image: np.ndarray,
    face_bbox: BoundingBox,
    padding: float = 0.1,
) -> Optional[np.ndarray]:
    """Extract a padded face region for texture analysis.

    A simpler crop than the scaled version — adds a small padding
    around the detected face bbox for texture feature extraction.

    Args:
        frame_image: BGR image array (H, W, C).
        face_bbox: Face bounding box in frame coordinates.
        padding: Fractional padding to add around the face (0.1 = 10%).

    Returns:
        BGR face region crop, or None if degenerate.
    """
    if frame_image is None or frame_image.ndim < 2:
        return None

    h, w = frame_image.shape[:2]
    fw = face_bbox.width
    fh = face_bbox.height

    if fw <= 0 or fh <= 0:
        return None

    pad_x = fw * padding
    pad_y = fh * padding

    x1 = int(max(0, face_bbox.x1 - pad_x))
    y1 = int(max(0, face_bbox.y1 - pad_y))
    x2 = int(min(w, face_bbox.x2 + pad_x))
    y2 = int(min(h, face_bbox.y2 + pad_y))

    crop_w = x2 - x1
    crop_h = y2 - y1
    if crop_w < 4 or crop_h < 4:
        return None

    crop = frame_image[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    return crop
