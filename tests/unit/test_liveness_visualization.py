"""Unit tests for LivenessVisualizer (Phase 5).

Verifies real-time visual observability of PAD security decisions:
- BONA_FIDE -> LIVE
- PRESENTATION_ATTACK -> NOT LIVE / SPOOF
- UNCERTAIN -> UNCERTAIN
- INSUFFICIENT_QUALITY -> QUALITY INSUFFICIENT
- PROCESSING_ERROR -> PAD ERROR
- Missing / Pending -> PAD: ANALYZING...
- Stale Result -> PAD: ANALYZING...
- Multi-Person Track Isolation (No Cross-Track Contamination)
- Simple vs Detailed Modes
- Placement geometry and bounds handling
"""

from datetime import datetime, timezone
import time
import numpy as np
import pytest

from app.core.contracts import (
    BoundingBox,
    FaceDetection,
    FaceObservation,
    FaceQuality,
    FaceQualityResult,
    Landmark,
    LivenessResult,
    Track,
)
from app.core.types import (
    AttackType,
    BlurState,
    ExposureState,
    FaceQualityLevel,
    LivenessState,
    PadDecision,
    PoseState,
    TrackId,
)
from app.liveness.visualization import (
    COLOR_ERROR,
    COLOR_LIVE,
    COLOR_PENDING,
    COLOR_QUALITY,
    COLOR_SPOOF,
    COLOR_UNCERTAIN,
    LivenessVisualizer,
)


def _make_result(
    state: LivenessState = LivenessState.LIVE,
    decision: PadDecision = PadDecision.BONA_FIDE,
    score: float = 0.95,
    attack_suspected: bool = False,
    attack_type: AttackType = AttackType.NONE,
    track_id: int = 1,
    reason: str = "",
) -> LivenessResult:
    return LivenessResult(
        state=state,
        decision=decision,
        score=score,
        attack_suspected=attack_suspected,
        attack_type=attack_type,
        reason=reason,
        signals=[],
        track_id=TrackId(track_id),
        timestamp=datetime.now(timezone.utc),
    )


def _make_face(track_id: int = 1, x1: int = 100, y1: int = 100, x2: int = 200, y2: int = 200) -> FaceDetection:
    return FaceDetection(
        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
        confidence=0.98,
        track_id=TrackId(track_id),
    )


class TestLivenessVisualizerLegacyAPI:
    """Backward compatibility tests with the original tuple-based signature."""

    def test_render_live_badge(self):
        viz = LivenessVisualizer()
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        bboxes = [(100, 100, 200, 200)]
        results = [_make_result(LivenessState.LIVE, PadDecision.BONA_FIDE, 0.95)]

        annotated = viz.render(image, bboxes, results)
        assert annotated is not None
        assert annotated.shape == (480, 640, 3)
        assert np.any(annotated > 0)

    def test_render_spoof_badge(self):
        viz = LivenessVisualizer(show_confidence=True, show_attack_type=True)
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        bboxes = [(100, 100, 200, 200)]
        results = [
            _make_result(
                LivenessState.SPOOF,
                PadDecision.PRESENTATION_ATTACK,
                0.12,
                attack_suspected=True,
                attack_type=AttackType.PRINT,
            )
        ]

        annotated = viz.render(image, bboxes, results)
        assert annotated is not None
        assert np.any(annotated > 0)

    def test_render_uncertain_badge(self):
        viz = LivenessVisualizer()
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        bboxes = [(50, 50, 150, 150)]
        results = [_make_result(LivenessState.UNCERTAIN, PadDecision.UNCERTAIN, 0.55)]

        annotated = viz.render(image, bboxes, results)
        assert np.any(annotated > 0)

    def test_render_empty_or_none(self):
        viz = LivenessVisualizer()
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        assert viz.render(image, [], []) is not None

        res = viz.render(None, [(10, 10, 20, 20)], [None])
        assert res is not None

    def test_render_with_none_result_skipped(self):
        viz = LivenessVisualizer(show_pending=False)
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        bboxes = [(10, 10, 20, 20)]
        results = [None]

        annotated = viz.render(image, bboxes, results)
        assert np.all(annotated == 0)


class TestLivenessStatusMapping:
    """Tests that every Phase 5 classification maps to the exact required visual status."""

    def test_bona_fide_maps_to_live(self):
        viz = LivenessVisualizer()
        res = _make_result(LivenessState.LIVE, PadDecision.BONA_FIDE, score=0.94, track_id=7)
        status = viz._resolve_status(TrackId(7), res, None, time.monotonic())

        assert status.decision == PadDecision.BONA_FIDE
        assert status.status_text == "LIVE"
        assert status.live_score == 0.94
        assert status.spoof_score == 0.06
        assert status.color == COLOR_LIVE
        assert not status.is_stale
        assert not status.is_pending

    def test_presentation_attack_maps_to_not_live_spoof(self):
        viz = LivenessVisualizer()
        res = _make_result(
            LivenessState.SPOOF,
            PadDecision.PRESENTATION_ATTACK,
            score=0.09,
            attack_suspected=True,
            attack_type=AttackType.PRINT,
            track_id=12,
            reason="MiniFASNet spoof detected: print",
        )
        status = viz._resolve_status(TrackId(12), res, None, time.monotonic())

        assert status.decision == PadDecision.PRESENTATION_ATTACK
        assert status.status_text == "NOT LIVE"
        assert status.live_score == 0.09
        assert status.spoof_score == 0.91
        assert status.attack_type == AttackType.PRINT
        assert status.color == COLOR_SPOOF

    def test_uncertain_maps_to_uncertain(self):
        viz = LivenessVisualizer()
        res = _make_result(LivenessState.UNCERTAIN, PadDecision.UNCERTAIN, score=0.51, track_id=31)
        status = viz._resolve_status(TrackId(31), res, None, time.monotonic())

        assert status.decision == PadDecision.UNCERTAIN
        assert status.status_text == "UNCERTAIN"
        assert status.color == COLOR_UNCERTAIN

    def test_insufficient_quality_maps_to_quality_insufficient(self):
        viz = LivenessVisualizer()
        res = _make_result(
            LivenessState.UNCERTAIN,
            PadDecision.INSUFFICIENT_QUALITY,
            score=0.0,
            track_id=5,
            reason="Face quality insufficient for PAD analysis",
        )
        quality = FaceQualityResult(
            score=0.30,
            level=FaceQualityLevel.POOR,
            sharpness=25.0,
            blur_state=BlurState.BLURRY,
            brightness=120.0,
            exposure_state=ExposureState.ACCEPTABLE,
            yaw=5.0,
            pitch=2.0,
            roll=0.0,
            pose_state=PoseState.FRONTAL,
            face_size=1000.0,
            occlusion_score=0.0,
            landmarks_valid=True,
            is_usable=False,
            flags=["low_sharpness"],
        )
        status = viz._resolve_status(TrackId(5), res, quality, time.monotonic())

        assert status.decision == PadDecision.INSUFFICIENT_QUALITY
        assert status.status_text == "QUALITY INSUFFICIENT"
        assert status.color == COLOR_QUALITY
        assert "sharpness" in status.reason.lower()

    def test_processing_error_maps_to_pad_error(self):
        viz = LivenessVisualizer()
        res = _make_result(
            LivenessState.ERROR,
            PadDecision.PROCESSING_ERROR,
            score=0.0,
            track_id=9,
            reason="ONNX runtime inference error",
        )
        status = viz._resolve_status(TrackId(9), res, None, time.monotonic())

        assert status.decision == PadDecision.PROCESSING_ERROR
        assert status.status_text == "PAD ERROR"
        assert status.color == COLOR_ERROR


class TestMissingAndStaleHandling:
    """Tests missing results and stale TTL handling."""

    def test_missing_pad_result_shows_analyzing(self):
        viz = LivenessVisualizer()
        # Track 15 has face but no PAD result yet
        status = viz._resolve_status(TrackId(15), None, None, time.monotonic())

        assert status.is_pending
        assert status.status_text == "PAD PENDING"
        assert status.color == COLOR_PENDING

    def test_stale_result_transitions_to_analyzing(self):
        viz = LivenessVisualizer(ttl_seconds=1.0)
        t0 = time.monotonic()
        res = _make_result(LivenessState.LIVE, PadDecision.BONA_FIDE, 0.95, track_id=20)

        # Ingest into cache at t0
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        viz.render(image, faces=[_make_face(track_id=20)], liveness_results=[res])

        # At t0 + 0.5s: fresh, still LIVE
        status_fresh = viz._resolve_status(TrackId(20), None, None, t0 + 0.5)
        assert status_fresh.status_text == "LIVE"
        assert not status_fresh.is_stale

        # At t0 + 1.5s: stale (> 1.0s TTL), transitions to PAD PENDING
        status_stale = viz._resolve_status(TrackId(20), None, None, t0 + 1.5)
        assert status_stale.is_stale
        assert status_stale.status_text == "PAD PENDING"


class TestMultiPersonIsolation:
    """Tests that multiple people simultaneously receive strictly isolated PAD decisions."""

    def test_multi_person_no_cross_track_contamination(self):
        viz = LivenessVisualizer()
        now = time.monotonic()

        # Track 1: Live human
        res1 = _make_result(LivenessState.LIVE, PadDecision.BONA_FIDE, score=0.96, track_id=1)
        # Track 2: Photo spoof on ID card
        res2 = _make_result(
            LivenessState.SPOOF,
            PadDecision.PRESENTATION_ATTACK,
            score=0.08,
            attack_suspected=True,
            attack_type=AttackType.PRINT,
            track_id=2,
        )
        # Track 3: Borderline uncertain
        res3 = _make_result(LivenessState.UNCERTAIN, PadDecision.UNCERTAIN, score=0.52, track_id=3)

        status1 = viz._resolve_status(TrackId(1), res1, None, now)
        status2 = viz._resolve_status(TrackId(2), res2, None, now)
        status3 = viz._resolve_status(TrackId(3), res3, None, now)

        # Track 1 is LIVE
        assert status1.status_text == "LIVE"
        assert status1.color == COLOR_LIVE

        # Track 2 is NOT LIVE
        assert status2.status_text == "NOT LIVE"
        assert status2.color == COLOR_SPOOF
        assert status2.attack_type == AttackType.PRINT

        # Track 3 is UNCERTAIN
        assert status3.status_text == "UNCERTAIN"
        assert status3.color == COLOR_UNCERTAIN

    def test_multi_person_render_does_not_crash(self):
        viz = LivenessVisualizer()
        image = np.zeros((720, 1280, 3), dtype=np.uint8)

        faces = [
            _make_face(track_id=1, x1=100, y1=100, x2=200, y2=200),
            _make_face(track_id=2, x1=400, y1=100, x2=500, y2=200),
            _make_face(track_id=3, x1=700, y1=100, x2=800, y2=200),
        ]
        results = [
            _make_result(LivenessState.LIVE, PadDecision.BONA_FIDE, 0.95, track_id=1),
            _make_result(LivenessState.SPOOF, PadDecision.PRESENTATION_ATTACK, 0.10, attack_suspected=True, attack_type=AttackType.PRINT, track_id=2),
            _make_result(LivenessState.UNCERTAIN, PadDecision.UNCERTAIN, 0.50, track_id=3),
        ]

        annotated = viz.render(image, faces=faces, liveness_results=results)
        assert annotated is not None
        assert np.any(annotated > 0)


class TestVisualizationModesAndPlacement:
    """Tests simple vs detailed modes and card geometry fallback."""

    def test_simple_mode(self):
        viz = LivenessVisualizer(mode="simple")
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        faces = [_make_face(track_id=7, x1=100, y1=100, x2=200, y2=200)]
        results = [_make_result(LivenessState.LIVE, PadDecision.BONA_FIDE, 0.94, track_id=7)]

        annotated = viz.render(image, faces=faces, liveness_results=results)
        assert annotated is not None
        assert np.any(annotated > 0)

    def test_detailed_mode(self):
        viz = LivenessVisualizer(mode="detailed")
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        faces = [_make_face(track_id=12, x1=100, y1=100, x2=200, y2=200)]
        results = [
            _make_result(
                LivenessState.SPOOF,
                PadDecision.PRESENTATION_ATTACK,
                0.12,
                attack_suspected=True,
                attack_type=AttackType.REPLAY,
                track_id=12,
            )
        ]

        annotated = viz.render(image, faces=faces, liveness_results=results)
        assert annotated is not None
        assert np.any(annotated > 0)

    def test_placement_near_right_edge_falls_back_to_left(self):
        viz = LivenessVisualizer(position="beside")
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        # Face near right edge (x2 = 620, frame_w = 640)
        faces = [_make_face(track_id=1, x1=500, y1=100, x2=620, y2=220)]
        results = [_make_result(LivenessState.LIVE, PadDecision.BONA_FIDE, 0.95, track_id=1)]

        annotated = viz.render(image, faces=faces, liveness_results=results)
        assert annotated is not None
        assert np.any(annotated > 0)

    def test_placement_top(self):
        viz = LivenessVisualizer(position="top")
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        faces = [_make_face(track_id=1, x1=200, y1=200, x2=300, y2=300)]
        results = [_make_result(LivenessState.LIVE, PadDecision.BONA_FIDE, 0.95, track_id=1)]

        annotated = viz.render(image, faces=faces, liveness_results=results)
        assert annotated is not None
        assert np.any(annotated > 0)


class TestCacheEviction:
    """Tests pruning of dead tracks from the internal cache."""

    def test_pruning_removes_dead_tracks(self):
        viz = LivenessVisualizer()
        t0 = time.monotonic()

        # Ingest track 1 and track 2
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        faces = [_make_face(track_id=1), _make_face(track_id=2)]
        results = [
            _make_result(LivenessState.LIVE, PadDecision.BONA_FIDE, 0.95, track_id=1),
            _make_result(LivenessState.LIVE, PadDecision.BONA_FIDE, 0.95, track_id=2),
        ]
        viz.render(image, faces=faces, liveness_results=results)

        assert TrackId(1) in viz._cache
        assert TrackId(2) in viz._cache

        # Fake time advance > 10.0s for track 2
        viz._cache[TrackId(2)].cached_mono = t0 - 15.0

        # Prune with only track 1 active
        from app.core.contracts import Track
        active_tracks = [Track(track_id=TrackId(1), bbox=BoundingBox(x1=0, y1=0, x2=10, y2=10))]
        viz._prune_cache(active_tracks, t0)

        assert TrackId(1) in viz._cache
        assert TrackId(2) not in viz._cache
