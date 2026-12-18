"""Unit tests for Phase 4 types and enums."""

import pytest

from app.core.types import (
    BlurState,
    ExposureState,
    FaceProcessingStatus,
    FaceQualityLevel,
    PoseState,
)


def test_face_quality_levels():
    assert FaceQualityLevel.EXCELLENT == "excellent"
    assert FaceQualityLevel.GOOD == "good"
    assert FaceQualityLevel.ACCEPTABLE == "acceptable"
    assert FaceQualityLevel.POOR == "poor"
    assert FaceQualityLevel.UNUSABLE == "unusable"

    # Backward compatibility
    assert FaceQualityLevel.HIGH == "high"


def test_face_quality_from_score():
    assert FaceQualityLevel.from_score(0.9) == FaceQualityLevel.EXCELLENT
    assert FaceQualityLevel.from_score(0.75) == FaceQualityLevel.GOOD
    assert FaceQualityLevel.from_score(0.55) == FaceQualityLevel.ACCEPTABLE
    assert FaceQualityLevel.from_score(0.35) == FaceQualityLevel.POOR
    assert FaceQualityLevel.from_score(0.15) == FaceQualityLevel.UNUSABLE


def test_blur_states():
    assert BlurState.GOOD == "good"
    assert BlurState.ACCEPTABLE == "acceptable"
    assert BlurState.BLURRY == "blurry"
    assert BlurState.SEVERELY_BLURRY == "severely_blurry"
    # Aliases
    assert BlurState.SHARP == BlurState.GOOD
    assert BlurState.MILD_BLUR == BlurState.BLURRY
    assert BlurState.SEVERE_BLUR == BlurState.SEVERELY_BLURRY


def test_exposure_states():
    assert ExposureState.ACCEPTABLE == "acceptable"
    assert ExposureState.TOO_DARK == "too_dark"
    assert ExposureState.TOO_BRIGHT == "too_bright"
    # Aliases
    assert ExposureState.WELL_EXPOSED == ExposureState.ACCEPTABLE
    assert ExposureState.UNDEREXPOSED == ExposureState.TOO_DARK
    assert ExposureState.OVEREXPOSED == ExposureState.TOO_BRIGHT


def test_pose_states():
    assert PoseState.FRONTAL == "frontal"
    assert PoseState.SLIGHTLY_ANGLED == "slightly_angled"
    assert PoseState.ANGLED == "angled"
    assert PoseState.EXTREME == "extreme"
    # Aliases
    assert PoseState.SLIGHT_TURN == PoseState.SLIGHTLY_ANGLED
    assert PoseState.PROFILE == PoseState.ANGLED
    assert PoseState.UNACCEPTABLE == PoseState.EXTREME


def test_face_processing_status():
    assert FaceProcessingStatus.FACE_DETECTED == "face_detected"
    assert FaceProcessingStatus.NO_FACE == "no_face"
    assert FaceProcessingStatus.DETECTOR_ERROR == "detector_error"
    assert FaceProcessingStatus.SKIPPED_THROTTLED == "skipped_throttled"
    # Aliases
    assert FaceProcessingStatus.SUCCESS == FaceProcessingStatus.FACE_DETECTED
    assert FaceProcessingStatus.NO_PERSONS == FaceProcessingStatus.NO_FACE
    assert FaceProcessingStatus.NO_FACES == FaceProcessingStatus.NO_FACE
