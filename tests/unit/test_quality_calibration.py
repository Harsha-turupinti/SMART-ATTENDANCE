"""Comprehensive calibration and robustness tests for FaceQualityAnalyzer.

Covers:
1. Realistic classroom webcam variations (must be accepted as ACCEPTABLE or GOOD).
2. Genuinely unusable inputs (must be rejected as UNUSABLE).
3. Soft quality degradation (mildly imperfect signals penalize score without global kill-switch).
4. Temporal smoothing & hysteresis (stability against frame jitter, immediate drop on hard failure).
5. Multi-track isolation & cache cleanup.
6. Separation of quality from PAD liveness.
"""

from datetime import datetime, timezone
import cv2
import numpy as np
import pytest

from app.config.schema import FaceQualityConfig
from app.core.contracts import BoundingBox, FaceDetection, Frame, Landmark
from app.core.types import BlurState, ExposureState, FaceQualityLevel, PoseState, TrackId
from app.face.quality import DefaultFaceQualityAnalyzer


def _build_frame_and_face(
    size_w: int = 100,
    size_h: int = 120,
    lap_var_target: float = 40.0,
    mean_lum_target: float = 50.0,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    confidence: float = 0.95,
    landmarks_override: list[Landmark] | None = None,
    track_id: int | None = 1,
) -> tuple[Frame, FaceDetection]:
    """Helper to synthesize test frames and face detections with precise metrics."""
    frame_h, frame_w = 720, 1280
    image = np.ones((frame_h, frame_w, 3), dtype=np.uint8) * 80

    # Face centered in frame to avoid artificial border clipping
    fx1 = (frame_w - size_w) // 2
    fy1 = (frame_h - size_h) // 2
    fx2, fy2 = fx1 + size_w, fy1 + size_h

    # Synthesize texture with controllable Laplacian variance and mean luminance
    np.random.seed(int(abs(lap_var_target * 10 + mean_lum_target)) % 10000 + 42)
    noise = np.random.randn(size_h, size_w).astype(np.float64)
    sigma = 3.5 if lap_var_target < 5.0 else 1.5
    blurred = cv2.GaussianBlur(noise, (0, 0), sigma)
    cur_var = cv2.Laplacian(blurred, cv2.CV_64F).var()
    scale = np.sqrt(max(0.01, lap_var_target) / max(1e-4, cur_var))
    gray_patch = mean_lum_target + (blurred - np.mean(blurred)) * scale
    gray_patch = np.clip(gray_patch, 0.0, 255.0).astype(np.uint8)
    color_patch = cv2.cvtColor(gray_patch, cv2.COLOR_GRAY2BGR)

    image[fy1:fy2, fx1:fx2] = color_patch

    # Compute landmarks mathematically consistent with yaw/pitch angles
    if landmarks_override is not None:
        landmarks = landmarks_override
    else:
        eye_y = fy1 + size_h * 0.35
        mouth_y = fy1 + size_h * 0.75
        vert_dist = mouth_y - eye_y
        eye_dist = size_w * 0.40

        # Geometric yaw: norm_offset = r_nose[0] / (eye_dist / 2)
        norm_offset = np.sin(np.radians(yaw / 0.9)) if abs(yaw) < 80.0 else np.sign(yaw) * 0.95
        dx_nose = float(norm_offset * (eye_dist / 2.0))
        nose_x = fx1 + size_w * 0.50 + dx_nose

        # Geometric pitch: norm_vert_offset = (r_nose[1] - expected_nose_y) / vert_dist
        norm_vert_offset = np.sin(np.radians(pitch)) / 2.0
        expected_nose_y = eye_y + 0.55 * vert_dist
        nose_y = expected_nose_y + norm_vert_offset * vert_dist

        landmarks = [
            Landmark(x=float(fx1 + size_w * 0.30), y=float(eye_y), name="left_eye"),
            Landmark(x=float(fx1 + size_w * 0.70), y=float(eye_y), name="right_eye"),
            Landmark(x=float(nose_x), y=float(nose_y), name="nose"),
            Landmark(x=float(fx1 + size_w * 0.35), y=float(mouth_y), name="left_mouth"),
            Landmark(x=float(fx1 + size_w * 0.65), y=float(mouth_y), name="right_mouth"),
        ]

    frame = Frame(
        image=image,
        sequence_number=1,
        timestamp=datetime.now(timezone.utc),
        source_id="classroom_webcam",
    )
    det = FaceDetection(
        bbox=BoundingBox(x1=float(fx1), y1=float(fy1), x2=float(fx2), y2=float(fy2)),
        confidence=confidence,
        landmarks=landmarks,
        track_id=TrackId(track_id) if track_id is not None else None,
    )
    return frame, det


# =============================================================================
# 1. Realistic Classroom Conditions Acceptance
# =============================================================================


class TestClassroomConditionsAcceptance:
    """Verifies that normal classroom webcam conditions are reliably accepted."""

    @pytest.fixture
    def analyzer(self):
        return DefaultFaceQualityAnalyzer()

    def test_person_facing_camera_standard_lighting(self, analyzer):
        """Condition 1: Person sitting normally, directly facing camera."""
        frame, face = _build_frame_and_face(
            size_w=100, size_h=120, lap_var_target=45.0, mean_lum_target=50.0, yaw=4.0, pitch=6.0
        )
        res = analyzer.analyze_result(face, frame)

        assert res.is_usable is True
        assert res.level in (FaceQualityLevel.GOOD, FaceQualityLevel.ACCEPTABLE, FaceQualityLevel.EXCELLENT)
        assert res.overall_score >= 0.50
        assert res.ready_for_liveness is True
        assert not any(f.startswith("TOO_") or f.startswith("SEVERE_") for f in res.flags)

    def test_person_turned_mildly_left_right(self, analyzer):
        """Condition 2: Person slightly turned left or right (yaw ~ 22°)."""
        frame, face = _build_frame_and_face(
            size_w=95, size_h=115, lap_var_target=38.0, mean_lum_target=48.0, yaw=22.0, pitch=4.0
        )
        res = analyzer.analyze_result(face, frame)

        assert res.is_usable is True
        assert res.pose_state in (PoseState.FRONTAL, PoseState.SLIGHTLY_ANGLED)
        assert res.ready_for_liveness is True

    def test_person_tilted_mildly_up_down(self, analyzer):
        """Condition 3: Person looking slightly above or below camera (pitch ~ 20°)."""
        frame, face = _build_frame_and_face(
            size_w=95, size_h=115, lap_var_target=35.0, mean_lum_target=46.0, yaw=5.0, pitch=20.0
        )
        res = analyzer.analyze_result(face, frame)

        assert res.is_usable is True
        assert res.ready_for_liveness is True

    def test_glasses_and_facial_variation(self, analyzer):
        """Condition 4: Glasses / slight facial landmark spacing variation."""
        frame, face = _build_frame_and_face(
            size_w=100, size_h=120, lap_var_target=36.0, mean_lum_target=52.0
        )
        # Shift mouth landmarks slightly
        fx1, fy1 = int(face.bbox.x1), int(face.bbox.y1)
        landmarks = [
            Landmark(x=float(fx1 + 28), y=float(fy1 + 42), name="left_eye"),
            Landmark(x=float(fx1 + 72), y=float(fy1 + 42), name="right_eye"),
            Landmark(x=float(fx1 + 50), y=float(fy1 + 68), name="nose"),
            Landmark(x=float(fx1 + 34), y=float(fy1 + 92), name="left_mouth"),
            Landmark(x=float(fx1 + 66), y=float(fy1 + 92), name="right_mouth"),
        ]
        face_var = FaceDetection(
            bbox=face.bbox,
            confidence=face.confidence,
            landmarks=landmarks,
            track_id=face.track_id,
        )
        res = analyzer.analyze_result(face_var, frame)

        assert res.is_usable is True
        assert res.occlusion_score < 0.40

    def test_moderate_room_lighting(self, analyzer):
        """Condition 5: Normal indoor ambient room lighting (luminance ~ 60)."""
        frame, face = _build_frame_and_face(
            size_w=100, size_h=120, lap_var_target=42.0, mean_lum_target=60.0
        )
        res = analyzer.analyze_result(face, frame)

        assert res.is_usable is True
        assert res.exposure_state == ExposureState.WELL_EXPOSED

    def test_slightly_dim_room(self, analyzer):
        """Condition 6: Dim classroom lighting (luminance ~ 35)."""
        frame, face = _build_frame_and_face(
            size_w=100, size_h=120, lap_var_target=32.0, mean_lum_target=35.0
        )
        res = analyzer.analyze_result(face, frame)

        assert res.is_usable is True
        assert res.ready_for_liveness is True
        assert "TOO_DARK" not in res.flags

    def test_slightly_bright_room(self, analyzer):
        """Condition 7: Well-lit / sunny classroom lighting (luminance ~ 190)."""
        frame, face = _build_frame_and_face(
            size_w=100, size_h=120, lap_var_target=45.0, mean_lum_target=190.0
        )
        res = analyzer.analyze_result(face, frame)

        assert res.is_usable is True
        assert res.ready_for_liveness is True
        assert "OVEREXPOSED" not in res.flags

    def test_normal_webcam_compression_and_mild_motion(self, analyzer):
        """Condition 8 & 9: Moderate compression / slight motion (sharpness ~ 24)."""
        frame, face = _build_frame_and_face(
            size_w=90, size_h=110, lap_var_target=24.0, mean_lum_target=45.0
        )
        res = analyzer.analyze_result(face, frame)

        assert res.is_usable is True
        assert res.level in (FaceQualityLevel.GOOD, FaceQualityLevel.ACCEPTABLE)
        assert res.ready_for_liveness is True

    def test_different_distance_from_camera(self, analyzer):
        """Condition 10: Person sitting further away from camera (face size 38x46 px)."""
        frame, face = _build_frame_and_face(
            size_w=38, size_h=46, lap_var_target=30.0, mean_lum_target=50.0
        )
        res = analyzer.analyze_result(face, frame)

        assert res.is_usable is True
        assert res.face_size == float(38 * 46)
        assert "TOO_SMALL" not in res.flags


# =============================================================================
# 2. Genuinely Unusable Inputs Rejection
# =============================================================================


class TestUnusableInputsRejection:
    """Verifies that genuinely degraded or spoof-prone inputs are properly rejected."""

    @pytest.fixture
    def analyzer(self):
        return DefaultFaceQualityAnalyzer()

    def test_degenerate_tiny_face_rejected(self, analyzer):
        """Face smaller than 24px cannot resolve facial features."""
        frame, face = _build_frame_and_face(size_w=18, size_h=20)
        res = analyzer.analyze_result(face, frame)

        assert res.is_usable is False
        assert res.level == FaceQualityLevel.UNUSABLE
        assert "TOO_SMALL" in res.flags
        assert res.ready_for_liveness is False

    def test_severe_motion_smear_rejected(self, analyzer):
        """Severe motion blur (Laplacian variance < 10)."""
        frame, face = _build_frame_and_face(lap_var_target=2.0)
        res = analyzer.analyze_result(face, frame)

        assert res.is_usable is False
        assert res.level == FaceQualityLevel.UNUSABLE
        assert "SEVERE_BLUR" in res.flags
        assert res.blur_state == BlurState.SEVERE_BLUR

    def test_near_black_underexposure_rejected(self, analyzer):
        """Nearly black image (luminance < 15)."""
        frame, face = _build_frame_and_face(mean_lum_target=8.0, lap_var_target=2.0)
        res = analyzer.analyze_result(face, frame)

        assert res.is_usable is False
        assert res.exposure_state == ExposureState.UNDEREXPOSED
        assert "TOO_DARK" in res.flags

    def test_blown_out_overexposure_rejected(self, analyzer):
        """Completely saturated white image (luminance > 245)."""
        frame, face = _build_frame_and_face(mean_lum_target=250.0, lap_var_target=2.0)
        res = analyzer.analyze_result(face, frame)

        assert res.is_usable is False
        assert res.exposure_state == ExposureState.OVEREXPOSED
        assert "OVEREXPOSED" in res.flags

    def test_extreme_profile_yaw_rejected(self, analyzer):
        """Side view / looking away (yaw ~ 65°)."""
        frame, face = _build_frame_and_face(yaw=65.0)
        res = analyzer.analyze_result(face, frame)

        assert res.is_usable is False
        assert "EXTREME_YAW" in res.flags

    def test_inverted_landmarks_rejected(self, analyzer):
        """Right eye to the left of left eye (geometrically impossible)."""
        frame, face = _build_frame_and_face()
        fx1, fy1 = int(face.bbox.x1), int(face.bbox.y1)
        # Inverted eyes: left_eye x=70, right_eye x=30
        landmarks = [
            Landmark(x=float(fx1 + 70), y=float(fy1 + 40), name="left_eye"),
            Landmark(x=float(fx1 + 30), y=float(fy1 + 40), name="right_eye"),
            Landmark(x=float(fx1 + 50), y=float(fy1 + 65), name="nose"),
            Landmark(x=float(fx1 + 35), y=float(fy1 + 90), name="left_mouth"),
            Landmark(x=float(fx1 + 65), y=float(fy1 + 90), name="right_mouth"),
        ]
        face_inv = FaceDetection(
            bbox=face.bbox,
            confidence=face.confidence,
            landmarks=landmarks,
            track_id=face.track_id,
        )
        res = analyzer.analyze_result(face_inv, frame)

        assert res.is_usable is False
        assert res.landmarks_valid is False
        assert "IMPLAUSIBLE_LANDMARKS" in res.flags

    def test_low_detector_confidence_rejected(self, analyzer):
        """Spurious noise detection with confidence < 0.30."""
        frame, face = _build_frame_and_face(confidence=0.20)
        res = analyzer.analyze_result(face, frame)

        assert res.is_usable is False
        assert "LOW_CONFIDENCE" in res.flags


# =============================================================================
# 3. Soft Degradation vs. Single-Failure Kill Switch
# =============================================================================


class TestSoftDegradationModel:
    """Verifies that a mildly imperfect signal degrades score rather than causing global failure."""

    def test_mild_blur_does_not_cause_global_failure(self):
        """A mildly blurry face (lap_var 18.0) remains usable if lighting and pose are good."""
        analyzer = DefaultFaceQualityAnalyzer()
        frame, face = _build_frame_and_face(
            size_w=100, size_h=120, lap_var_target=18.0, mean_lum_target=55.0, yaw=0.0, pitch=0.0
        )
        res = analyzer.analyze_result(face, frame)

        assert res.is_usable is True
        assert res.overall_score >= 0.35
        # Soft flag present, but not hard failure
        assert "BLURRY" in res.flags
        assert "SEVERE_BLUR" not in res.flags

    def test_slightly_dim_lighting_does_not_cause_global_failure(self):
        """A slightly dim face (luminance 30.0) remains usable if sharpness and pose are good."""
        analyzer = DefaultFaceQualityAnalyzer()
        frame, face = _build_frame_and_face(
            size_w=100, size_h=120, lap_var_target=45.0, mean_lum_target=30.0, yaw=0.0, pitch=0.0
        )
        res = analyzer.analyze_result(face, frame)

        assert res.is_usable is True
        assert "TOO_DARK" not in res.flags
        assert res.ready_for_liveness is True

    def test_moderate_yaw_does_not_cause_global_failure(self):
        """A face turned 28° remains usable if sharpness and lighting are good."""
        analyzer = DefaultFaceQualityAnalyzer()
        frame, face = _build_frame_and_face(
            size_w=100, size_h=120, lap_var_target=45.0, mean_lum_target=55.0, yaw=28.0, pitch=0.0
        )
        res = analyzer.analyze_result(face, frame)

        assert res.is_usable is True
        assert "EXTREME_YAW" not in res.flags

    def test_combined_multiple_soft_degradations_causes_rejection(self):
        """If dim AND blurry AND angled simultaneously, composite score falls below threshold."""
        analyzer = DefaultFaceQualityAnalyzer()
        frame, face = _build_frame_and_face(
            size_w=34, size_h=38, lap_var_target=11.0, mean_lum_target=25.5, yaw=42.0, pitch=35.0, confidence=0.55
        )
        res = analyzer.analyze_result(face, frame)

        # Cumulative soft penalties pull score below 0.35
        assert res.is_usable is False
        assert res.overall_score < 0.35
        assert len(res.flags) >= 2


# =============================================================================
# 4. Temporal Smoothing & Hysteresis
# =============================================================================


class TestTemporalSmoothingAndHysteresis:
    """Verifies that frame-to-frame score fluctuations are smoothed without masking true failures."""

    def test_temporal_smoothing_suppresses_single_frame_dip(self):
        analyzer = DefaultFaceQualityAnalyzer(FaceQualityConfig(temporal_smoothing=True, smoothing_alpha=0.5))

        # Frames 1-3: good quality on track 10
        for _ in range(3):
            f_good, d_good = _build_frame_and_face(
                size_w=100, size_h=120, lap_var_target=45.0, mean_lum_target=55.0, track_id=10
            )
            res = analyzer.analyze_result(d_good, f_good)
            assert res.is_usable is True

        # Frame 4: brief dip in sharpness (lap_var 14.0)
        f_dip, d_dip = _build_frame_and_face(
            size_w=100, size_h=120, lap_var_target=14.0, mean_lum_target=45.0, track_id=10
        )
        res_dip = analyzer.analyze_result(d_dip, f_dip)

        # Hysteresis keeps track usable during transient dip
        assert res_dip.is_usable is True

    def test_sudden_hard_failure_drops_immediately_without_smoothing(self):
        """Fail-closed invariant: Hard failures MUST NOT be delayed by EMA smoothing."""
        analyzer = DefaultFaceQualityAnalyzer(FaceQualityConfig(temporal_smoothing=True, smoothing_alpha=0.5))

        # Frames 1-3: good quality
        for _ in range(3):
            f_good, d_good = _build_frame_and_face(
                size_w=100, size_h=120, lap_var_target=45.0, mean_lum_target=55.0, track_id=20
            )
            res = analyzer.analyze_result(d_good, f_good)
            assert res.is_usable is True

        # Frame 4: sudden severe blur (lap_var 2.0)
        f_bad, d_bad = _build_frame_and_face(
            size_w=100, size_h=120, lap_var_target=2.0, mean_lum_target=55.0, track_id=20
        )
        res_bad = analyzer.analyze_result(d_bad, f_bad)

        # Must drop immediately on hard failure!
        assert res_bad.is_usable is False
        assert "SEVERE_BLUR" in res_bad.flags

    def test_multi_person_track_isolation(self):
        """Tracks 1 and 2 maintain completely independent quality states."""
        analyzer = DefaultFaceQualityAnalyzer()

        f_good, d_good = _build_frame_and_face(
            size_w=100, size_h=120, lap_var_target=45.0, mean_lum_target=55.0, track_id=1
        )
        f_bad, d_bad = _build_frame_and_face(
            size_w=20, size_h=22, track_id=2
        )

        res1 = analyzer.analyze_result(d_good, f_good)
        res2 = analyzer.analyze_result(d_bad, f_bad)

        assert res1.is_usable is True
        assert res2.is_usable is False
        assert "TOO_SMALL" in res2.flags
        assert "TOO_SMALL" not in res1.flags


# =============================================================================
# 5. Separation of Quality from Liveness
# =============================================================================


class TestQualityLivenessSeparation:
    """Verifies that quality assessment strictly preserves biometric safety boundaries."""

    def test_insufficient_quality_is_not_spoof(self):
        analyzer = DefaultFaceQualityAnalyzer()
        frame, face = _build_frame_and_face(size_w=16, size_h=16)
        res = analyzer.analyze_result(face, frame)

        # Insufficient quality only gates liveness, does not classify as spoof
        assert res.is_usable is False
        assert res.ready_for_liveness is False

    def test_good_quality_does_not_mean_live(self):
        analyzer = DefaultFaceQualityAnalyzer()
        frame, face = _build_frame_and_face(size_w=120, size_h=130, lap_var_target=55.0)
        res = analyzer.analyze_result(face, frame)

        # Good quality declares eligibility for PAD, NOT that it is live!
        assert res.is_usable is True
        assert res.ready_for_liveness is True
        # Verify FaceQualityResult does not have any liveness verdict attributes
        assert not hasattr(res, "is_live")
        assert not hasattr(res, "pad_decision")
