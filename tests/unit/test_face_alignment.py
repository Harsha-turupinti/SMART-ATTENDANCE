"""Unit tests for Phase 7 facial alignment and landmark preprocessing."""

from __future__ import annotations

import numpy as np
import pytest

from app.core.contracts import BoundingBox, FaceDetection, Landmark
from app.recognition.alignment import (
    ARCFACE_REFERENCE_5PTS,
    align_face_crop,
    compute_similarity_transform,
    landmarks_to_array,
    preprocess_batch_for_embedding,
    preprocess_for_embedding,
)


def _make_dummy_face(
    bbox: tuple[float, float, float, float] = (100.0, 100.0, 200.0, 200.0),
    landmarks: list[Landmark] | None = None,
) -> FaceDetection:
    if landmarks is None:
        landmarks = [
            Landmark(x=130.0, y=130.0, name="left_eye"),
            Landmark(x=170.0, y=130.0, name="right_eye"),
            Landmark(x=150.0, y=155.0, name="nose"),
            Landmark(x=135.0, y=180.0, name="left_mouth"),
            Landmark(x=165.0, y=180.0, name="right_mouth"),
        ]
    return FaceDetection(
        bbox=BoundingBox(x1=bbox[0], y1=bbox[1], x2=bbox[2], y2=bbox[3]),
        confidence=0.95,
        landmarks=landmarks,
    )


class TestFaceAlignment:
    def test_landmarks_to_array_named(self) -> None:
        """Test landmark extraction orders standard 5 facial landmarks correctly."""
        # Intentionally unordered landmarks
        unordered = [
            Landmark(x=150.0, y=155.0, name="nose"),
            Landmark(x=165.0, y=180.0, name="right_mouth"),
            Landmark(x=130.0, y=130.0, name="left_eye"),
            Landmark(x=135.0, y=180.0, name="left_mouth"),
            Landmark(x=170.0, y=130.0, name="right_eye"),
        ]
        face = _make_dummy_face(landmarks=unordered)
        pts = landmarks_to_array(face)
        assert pts is not None
        assert pts.shape == (5, 2)
        # Verify left_eye is index 0, right_eye index 1, nose index 2, mouth indices 3 & 4
        assert np.allclose(pts[0], [130.0, 130.0])
        assert np.allclose(pts[1], [170.0, 130.0])
        assert np.allclose(pts[2], [150.0, 155.0])
        assert np.allclose(pts[3], [135.0, 180.0])
        assert np.allclose(pts[4], [165.0, 180.0])

    def test_landmarks_to_array_missing_falls_back(self) -> None:
        """Missing landmarks falls back to bounding box heuristic."""
        face = FaceDetection(
            bbox=BoundingBox(x1=100.0, y1=100.0, x2=200.0, y2=200.0),
            confidence=0.9,
            landmarks=[],
        )
        pts = landmarks_to_array(face)
        assert pts is not None
        assert pts.shape == (5, 2)
        # Check that estimated points are within bbox bounds
        assert np.all(pts[:, 0] >= 100.0)
        assert np.all(pts[:, 0] <= 200.0)
        assert np.all(pts[:, 1] >= 100.0)
        assert np.all(pts[:, 1] <= 200.0)

    def test_compute_similarity_transform(self) -> None:
        """Test similarity matrix computation to 112x112 ArcFace template."""
        src_pts = np.array([
            [130.0, 130.0],
            [170.0, 130.0],
            [150.0, 155.0],
            [135.0, 180.0],
            [165.0, 180.0],
        ], dtype=np.float32)
        M = compute_similarity_transform(src_pts)
        assert M.shape == (2, 3)
        assert not np.isnan(M).any()
        assert not np.isinf(M).any()

    def test_align_face_crop(self) -> None:
        """Test 112x112 face alignment output."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[100:220, 100:220] = 128  # synthetic face square
        face = _make_dummy_face()

        aligned = align_face_crop(img, face, crop_size=(112, 112))
        assert aligned.shape == (112, 112, 3)
        assert aligned.dtype == np.uint8

    def test_preprocess_for_embedding(self) -> None:
        """Test normalization to [-1.0, 1.0] and NCHW layout."""
        crop = np.full((112, 112, 3), 127, dtype=np.uint8)
        tensor = preprocess_for_embedding(crop)
        assert tensor.shape == (1, 3, 112, 112)
        assert tensor.dtype == np.float32
        # (127 - 127.5) / 127.5 approx -0.00392
        assert np.isclose(tensor.min(), -0.00392, atol=1e-3)

        # Max / min bounds
        crop_zeros = np.zeros((112, 112, 3), dtype=np.uint8)
        tensor_zeros = preprocess_for_embedding(crop_zeros)
        assert np.isclose(tensor_zeros.min(), -1.0, atol=1e-3)

        crop_255 = np.full((112, 112, 3), 255, dtype=np.uint8)
        tensor_255 = preprocess_for_embedding(crop_255)
        assert np.isclose(tensor_255.max(), 1.0, atol=1e-3)

    def test_preprocess_batch_for_embedding(self) -> None:
        """Test batch preprocessing for dynamic batch sizes."""
        crops = [
            np.zeros((112, 112, 3), dtype=np.uint8),
            np.full((112, 112, 3), 255, dtype=np.uint8),
            np.full((112, 112, 3), 128, dtype=np.uint8),
        ]
        batch = preprocess_batch_for_embedding(crops)
        assert batch.shape == (3, 3, 112, 112)
        assert batch.dtype == np.float32
        assert np.isclose(batch[0].min(), -1.0, atol=1e-3)
        assert np.isclose(batch[1].max(), 1.0, atol=1e-3)
