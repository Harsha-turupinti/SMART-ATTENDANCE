"""Face alignment and preprocessing utilities for 112x112 ArcFace feature extractors.

Implements principled 5-point facial landmark similarity transformation using canonical
ArcFace reference coordinates to produce scale-, rotation-, and translation-normalized
face crops for identity embedding models.
"""

from __future__ import annotations

import logging
from typing import Optional, Union

import cv2
import numpy as np

from app.core.contracts import BoundingBox, FaceDetection, Landmark

logger = logging.getLogger(__name__)

# Canonical ArcFace reference landmarks for 112x112 crop (Umeyama/InsightFace standard)
# Order: Left Eye, Right Eye, Nose Tip, Left Mouth Corner, Right Mouth Corner
ARCFACE_REFERENCE_5PTS = np.array(
    [
        [38.2946, 51.6963],  # left eye
        [73.5318, 51.5014],  # right eye
        [56.0252, 71.7366],  # nose
        [41.5493, 92.3655],  # left mouth
        [70.7299, 92.2041],  # right mouth
    ],
    dtype=np.float32,
)

TARGET_SIZE = (112, 112)


def landmarks_to_array(
    landmarks: Union[FaceDetection, list[Landmark], list[tuple[float, float]], np.ndarray, None]
) -> np.ndarray:
    """Convert landmark structures or FaceDetection to a (5, 2) float32 numpy array."""
    if landmarks is None:
        raise ValueError("Landmarks cannot be None")

    if isinstance(landmarks, np.ndarray):
        return landmarks.astype(np.float32)

    # If FaceDetection object passed
    if hasattr(landmarks, "landmarks"):
        face_lms = landmarks.landmarks
        if face_lms and len(face_lms) >= 5:
            landmarks = face_lms
        elif hasattr(landmarks, "bbox") and landmarks.bbox is not None:
            b = landmarks.bbox
            w, h = b.width, b.height
            return np.array([
                [b.x1 + 0.30 * w, b.y1 + 0.35 * h],  # left eye
                [b.x1 + 0.70 * w, b.y1 + 0.35 * h],  # right eye
                [b.x1 + 0.50 * w, b.y1 + 0.55 * h],  # nose
                [b.x1 + 0.35 * w, b.y1 + 0.75 * h],  # left mouth
                [b.x1 + 0.65 * w, b.y1 + 0.75 * h],  # right mouth
            ], dtype=np.float32)
        else:
            raise ValueError("FaceDetection has neither valid landmarks nor bbox")

    if not landmarks or len(landmarks) < 5:
        raise ValueError(f"Expected at least 5 facial landmarks, received {len(landmarks) if landmarks else 0}")

    pts: list[tuple[float, float]] = []
    # If Landmark objects with names exist, prioritize canonical ordering
    if hasattr(landmarks[0], "name"):
        name_map = {lm.name: (float(lm.x), float(lm.y)) for lm in landmarks if hasattr(lm, "name")}
        canonical_names = ["left_eye", "right_eye", "nose", "left_mouth", "right_mouth"]
        if all(k in name_map for k in canonical_names):
            pts = [name_map[k] for k in canonical_names]

    if not pts:
        for lm in landmarks[:5]:
            if hasattr(lm, "x") and hasattr(lm, "y"):
                pts.append((float(lm.x), float(lm.y)))
            elif isinstance(lm, (tuple, list)) and len(lm) >= 2:
                pts.append((float(lm[0]), float(lm[1])))
            else:
                raise TypeError(f"Unsupported landmark item type: {type(lm)}")

    return np.array(pts, dtype=np.float32)


def compute_similarity_transform(
    src_pts: np.ndarray,
    dst_pts: np.ndarray = ARCFACE_REFERENCE_5PTS,
) -> Optional[np.ndarray]:
    """Compute 2D similarity transform matrix (rotation, uniform scale, translation).

    Args:
        src_pts: (5, 2) source facial landmarks in image coordinates.
        dst_pts: (5, 2) target canonical landmarks (default: ARCFACE_REFERENCE_5PTS).

    Returns:
        (2, 3) affine transformation matrix M, or None if estimation failed.
    """
    if src_pts.shape != (5, 2):
        src_pts = landmarks_to_array(src_pts)

    try:
        M, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
        return M
    except Exception as exc:
        logger.debug("Failed to estimate similarity transform: %s", exc)
        return None


def align_face_crop(
    image: np.ndarray,
    landmarks: Optional[Union[FaceDetection, list[Landmark], np.ndarray]] = None,
    bbox: Optional[BoundingBox] = None,
    target_size: tuple[int, int] = TARGET_SIZE,
    crop_size: Optional[tuple[int, int]] = None,
) -> np.ndarray:
    """Align and crop face to standard ArcFace format (default 112x112).

    If valid 5-point landmarks are provided, performs 2D similarity transformation.
    If landmarks are unavailable, falls back to aspect-preserving bbox crop and resize.

    Args:
        image: Source BGR image.
        landmarks: Detected 5 facial landmarks or FaceDetection object.
        bbox: Optional bounding box fallback if landmarks are missing/invalid.
        target_size: Output (width, height), default (112, 112).
        crop_size: Optional alias for target_size.

    Returns:
        (112, 112, 3) BGR aligned face crop.
    """
    ts = crop_size if crop_size is not None else target_size
    if image is None or image.size == 0:
        return np.zeros((ts[1], ts[0], 3), dtype=np.uint8)

    # Handle FaceDetection passed as landmarks argument
    if hasattr(landmarks, "landmarks") and hasattr(landmarks, "bbox"):
        bbox = landmarks.bbox
        landmarks = landmarks.landmarks

    # 1. Attempt landmark-based alignment
    if landmarks is not None and len(landmarks) >= 5:
        try:
            src_pts = landmarks_to_array(landmarks)
            M = compute_similarity_transform(src_pts, ARCFACE_REFERENCE_5PTS)
            if M is not None:
                warped = cv2.warpAffine(
                    image,
                    M,
                    target_size,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                    flags=cv2.INTER_LINEAR,
                )
                return warped
        except Exception as exc:
            logger.debug("Landmark alignment failed, falling back to bbox crop: %s", exc)

    # 2. Fallback: Aspect-ratio-preserving square crop from bounding box
    if bbox is not None:
        h, w = image.shape[:2]
        x1 = max(0, int(bbox.x1))
        y1 = max(0, int(bbox.y1))
        x2 = min(w, int(bbox.x2))
        y2 = min(h, int(bbox.y2))
        if x2 > x1 and y2 > y1:
            crop = image[y1:y2, x1:x2]
            return cv2.resize(crop, target_size, interpolation=cv2.INTER_LINEAR)

    # 3. Last-resort resize of the whole image
    return cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)


def preprocess_for_embedding(
    aligned_bgr: np.ndarray,
) -> np.ndarray:
    """Preprocess aligned BGR crop into NCHW float32 tensor for ArcFace ONNX.

    Normalizes pixels from [0, 255] to [-1.0, 1.0]:
        img_norm = (img_rgb - 127.5) / 127.5

    Args:
        aligned_bgr: (112, 112, 3) uint8 BGR face image.

    Returns:
        (1, 3, 112, 112) float32 array in NCHW order.
    """
    # Convert BGR to RGB
    rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    # InsightFace ArcFace standard normalization
    norm = (rgb - 127.5) / 127.5
    # HWC -> CHW -> NCHW
    nchw = np.transpose(norm, (2, 0, 1))
    return np.expand_dims(nchw, axis=0)


def preprocess_batch_for_embedding(
    aligned_bgr_list: list[np.ndarray],
) -> np.ndarray:
    """Preprocess multiple aligned crops into a single (B, 3, 112, 112) tensor."""
    if not aligned_bgr_list:
        return np.zeros((0, 3, TARGET_SIZE[1], TARGET_SIZE[0]), dtype=np.float32)

    tensors = [preprocess_for_embedding(img) for img in aligned_bgr_list]
    return np.concatenate(tensors, axis=0)
