"""Unit tests for Phase 7 security-critical liveness gating & interaction."""

from __future__ import annotations

from datetime import datetime, timezone
import numpy as np
import pytest

from app.config.schema import RecognitionConfig
from app.core.contracts import (
    BoundingBox,
    FaceDetection,
    FaceQuality,
    Frame,
    Landmark,
    LivenessResult,
    RecognitionResult,
    TemporalLivenessObservation,
)
from app.core.types import (
    FaceQualityLevel,
    LivenessState,
    PadDecision,
    RecognitionState,
    StudentId,
    TemporalLivenessState,
    TrackId,
)
from app.recognition.arcface_provider import ArcFaceRecognitionProvider


def _make_face(track_id: int = 1) -> FaceDetection:
    cx, cy = 160.0, 160.0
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
    img[100:220, 100:220] = 150
    return Frame(image=img, timestamp=100.0, sequence_number=1, source_id="cam0")


def _make_quality() -> FaceQuality:
    return FaceQuality(
        score=0.9,
        level=FaceQualityLevel.GOOD,
        sharpness=0.90,
        brightness=0.5,
        is_usable=True,
    )


class TestRecognitionLivenessInteraction:
    @pytest.fixture
    def provider(self) -> ArcFaceRecognitionProvider:
        cfg = RecognitionConfig(
            provider="arcface",
            model="buffalo_sc",
            similarity_threshold=0.45,
            temporal_confirmation_count=1,  # immediate consensus for testing
            require_liveness=True,          # security gating enabled
        )
        prov = ArcFaceRecognitionProvider(config=cfg)
        prov.initialize()

        # Enroll student using face crop
        frame = _make_frame()
        face = _make_face()
        crop = prov._extract_aligned_crop(frame.image, face)
        emb = prov.extract_embedding(crop)
        prov.enroll_student(StudentId("ALICE"), "Alice Live", [emb])

        yield prov
        prov.shutdown()

    def test_passive_pad_spoof_blocks_recognition(self, provider: ArcFaceRecognitionProvider) -> None:
        """When passive PAD flags presentation attack, result is SPOOF_BLOCKED despite 1.0 similarity."""
        face = _make_face(track_id=1)
        frame = _make_frame()
        quality = _make_quality()

        # Attack presentation (e.g. printed paper photo)
        passive_pad_spoof = LivenessResult(
            state=LivenessState.SPOOF,
            decision=PadDecision.PRESENTATION_ATTACK,
            score=0.05,
            confidence=0.95,
            signals=[],
            attack_suspected=True,
            reason="MiniFASNet presentation attack score 0.05",
            track_id=TrackId(1),
        )

        res = provider.recognize(face, frame, quality, liveness=passive_pad_spoof)

        assert res.state == RecognitionState.SPOOF_BLOCKED
        assert res.attendance_eligible is False
        assert "Passive PAD presentation attack" in (res.reason or "")

    def test_temporal_pad_spoof_blocks_recognition(self, provider: ArcFaceRecognitionProvider) -> None:
        """When temporal PAD flags freeze/spoof, result is SPOOF_BLOCKED."""
        face = _make_face(track_id=2)
        frame = _make_frame()
        quality = _make_quality()

        # Passive PAD was bona fide, but temporal observed a static screen/photo replay
        passive_pad_live = LivenessResult(
            state=LivenessState.LIVE,
            decision=PadDecision.BONA_FIDE,
            score=0.95,
            confidence=0.95,
            signals=[],
            attack_suspected=False,
            track_id=TrackId(2),
        )
        temporal_spoof = TemporalLivenessObservation(
            track_id=TrackId(2),
            frame_id=1,
            timestamp=datetime.now(timezone.utc),
            state=TemporalLivenessState.TEMPORAL_SPOOF,
            temporal_live_score=0.10,
            temporal_spoof_score=0.90,
            reason="Static freeze frame detected",
        )

        res = provider.recognize(
            face,
            frame,
            quality,
            liveness=passive_pad_live,
            temporal_obs=temporal_spoof,
        )

        assert res.state == RecognitionState.SPOOF_BLOCKED
        assert res.attendance_eligible is False
        assert "Temporal spoof detected" in (res.reason or "")

    def test_pad_conflict_blocks_recognition(self, provider: ArcFaceRecognitionProvider) -> None:
        """PAD conflict state blocks attendance eligibility."""
        face = _make_face(track_id=3)
        frame = _make_frame()
        quality = _make_quality()

        temporal_conflict = TemporalLivenessObservation(
            track_id=TrackId(3),
            frame_id=1,
            timestamp=datetime.now(timezone.utc),
            state=TemporalLivenessState.PAD_CONFLICT,
            temporal_live_score=0.50,
            temporal_spoof_score=0.50,
            reason="Conflict between passive and temporal signals",
        )

        res = provider.recognize(
            face,
            frame,
            quality,
            temporal_obs=temporal_conflict,
        )

        assert res.state == RecognitionState.SPOOF_BLOCKED
        assert res.attendance_eligible is False

    def test_bona_fide_live_and_identified_is_attendance_eligible(self, provider: ArcFaceRecognitionProvider) -> None:
        """Bona fide live observation with IDENTIFIED state is attendance-eligible."""
        face = _make_face(track_id=4)
        frame = _make_frame()
        quality = _make_quality()

        passive_live = LivenessResult(
            state=LivenessState.LIVE,
            decision=PadDecision.BONA_FIDE,
            score=0.92,
            confidence=0.90,
            signals=[],
            attack_suspected=False,
            track_id=TrackId(4),
        )
        temporal_live = TemporalLivenessObservation(
            track_id=TrackId(4),
            frame_id=1,
            timestamp=datetime.now(timezone.utc),
            state=TemporalLivenessState.TEMPORAL_LIVE,
            temporal_live_score=0.95,
            temporal_spoof_score=0.05,
            reason="Normal facial dynamics observed",
        )

        res = provider.recognize(
            face,
            frame,
            quality,
            liveness=passive_live,
            temporal_obs=temporal_live,
        )

        assert res.state == RecognitionState.IDENTIFIED
        assert res.student_id == StudentId("ALICE")
        assert res.is_recognized is True
        assert res.attendance_eligible is True
