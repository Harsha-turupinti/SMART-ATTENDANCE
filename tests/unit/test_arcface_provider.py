"""Unit tests for ArcFaceRecognitionProvider."""

from __future__ import annotations

import numpy as np
import pytest

from app.config.schema import RecognitionConfig
from app.core.contracts import (
    BoundingBox,
    FaceDetection,
    FaceQuality,
    Frame,
    Landmark,
)
from app.core.types import (
    FaceQualityLevel,
    RecognitionState,
    StudentId,
    TrackId,
)
from app.recognition.arcface_provider import ArcFaceRecognitionProvider
from app.recognition.store import l2_normalize


def _make_face(
    track_id: int = 1,
    cx: float = 160.0,
    cy: float = 160.0,
) -> FaceDetection:
    landmarks = [
        Landmark(x=cx - 20, y=cy - 20, name="left_eye"),
        Landmark(x=cx + 20, y=cy - 20, name="right_eye"),
        Landmark(x=cx, y=cy, name="nose"),
        Landmark(x=cx - 15, y=cy + 25, name="left_mouth"),
        Landmark(x=cx + 15, y=cy + 25, name="right_mouth"),
    ]
    return FaceDetection(
        bbox=BoundingBox(x1=cx - 50, y1=cy - 50, x2=cx + 50, y2=cy + 50),
        confidence=0.95,
        landmarks=landmarks,
        track_id=TrackId(track_id),
    )


def _make_frame() -> Frame:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Paint simple face region
    img[100:220, 100:220] = 120
    return Frame(
        image=img,
        timestamp=100.0,
        sequence_number=1,
        source_id="cam0",
    )


def _make_quality(usable: bool = True) -> FaceQuality:
    return FaceQuality(
        score=0.85 if usable else 0.20,
        level=FaceQualityLevel.GOOD if usable else FaceQualityLevel.UNUSABLE,
        sharpness=0.80 if usable else 0.10,
        brightness=0.5,
        is_usable=usable,
    )


class TestArcFaceRecognitionProvider:
    @pytest.fixture
    def provider(self) -> ArcFaceRecognitionProvider:
        cfg = RecognitionConfig(
            provider="arcface",
            model="buffalo_sc",
            similarity_threshold=0.45,
            margin_threshold=0.10,
            temporal_confirmation_count=3,
            require_liveness=False,  # test pure recognition without mock liveness
        )
        prov = ArcFaceRecognitionProvider(config=cfg)
        prov.initialize()
        yield prov
        prov.shutdown()

    def test_provider_initialization_and_metadata(self, provider: ArcFaceRecognitionProvider) -> None:
        assert provider.is_initialized is True
        assert "arcface" in provider.model_name.lower() or "buffalo" in provider.model_name.lower()
        assert provider.embedding_dim == 512

    def test_embedding_extraction_dimension_and_norm(self, provider: ArcFaceRecognitionProvider) -> None:
        crop = np.full((112, 112, 3), 128, dtype=np.uint8)
        emb = provider.extract_embedding(crop)
        assert emb.shape == (512,)
        assert np.isclose(np.linalg.norm(emb), 1.0, atol=1e-5)

    def test_quality_gating_skips_unusable_faces(self, provider: ArcFaceRecognitionProvider) -> None:
        face = _make_face()
        frame = _make_frame()
        bad_quality = _make_quality(usable=False)

        res = provider.recognize(face, frame, bad_quality)
        assert res.state == RecognitionState.INSUFFICIENT_QUALITY
        assert res.is_recognized is False
        assert res.student_id is None
        assert "Face quality" in (res.reason or "")

    def test_end_to_end_recognition_and_enrollment(self, provider: ArcFaceRecognitionProvider) -> None:
        face = _make_face(track_id=1)
        frame = _make_frame()
        good_quality = _make_quality(usable=True)

        # 1. Before enrollment -> UNKNOWN
        res_before = provider.recognize(face, frame, good_quality)
        assert res_before.state == RecognitionState.UNKNOWN
        assert res_before.is_recognized is False

        # 2. Extract embedding from current face crop and enroll as STU001
        aligned = provider._extract_aligned_crop(frame.image, face)
        student_emb = provider.extract_embedding(aligned)
        provider.enroll_student(
            student_id=StudentId("STU001"),
            name="Alice Student",
            embeddings=[student_emb],
        )

        # 3. Clear track history to reset state
        provider.expire_track(TrackId(1))

        # 4. First observation -> CANDIDATE
        res1 = provider.recognize(face, frame, good_quality)
        assert res1.state == RecognitionState.CANDIDATE
        assert res1.student_id == StudentId("STU001")
        assert res1.similarity > 0.90
        assert res1.is_recognized is False

        # 5. Second observation -> CANDIDATE
        res2 = provider.recognize(face, frame, good_quality)
        assert res2.state == RecognitionState.CANDIDATE
        assert res2.is_recognized is False

        # 6. Third observation -> IDENTIFIED (temporal consensus reached)
        res3 = provider.recognize(face, frame, good_quality)
        assert res3.state == RecognitionState.IDENTIFIED
        assert res3.student_id == StudentId("STU001")
        assert res3.is_recognized is True

    def test_batch_recognition(self, provider: ArcFaceRecognitionProvider) -> None:
        face1 = _make_face(track_id=1, cx=120.0, cy=120.0)
        face2 = _make_face(track_id=2, cx=240.0, cy=120.0)
        frame = _make_frame()
        qualities = [_make_quality(usable=True), _make_quality(usable=False)]

        results = provider.recognize_batch([face1, face2], frame, qualities)
        assert len(results) == 2
        # face 1 usable -> UNKNOWN (no enrolled student)
        assert results[0].state == RecognitionState.UNKNOWN
        # face 2 unusable -> INSUFFICIENT_QUALITY
        assert results[1].state == RecognitionState.INSUFFICIENT_QUALITY
