"""Unit tests for Liveness Stability and False-Rejection Prevention.

Validates that:
1. Genuine live persons sitting motionless do NOT flap to NOT LIVE / TEMPORAL_SPOOF.
2. Presentation attacks (print, screen, replay) are blocked fail-closed promptly.
3. Asymmetric hysteresis holds TEMPORAL_LIVE across transient motion pauses.
4. Low quality is strictly separated from spoof.
5. Cross-modal contradictions (PAD_CONFLICT) are handled as UNCERTAIN / CONFLICT, not NOT LIVE.
6. Timestamps and variable frame rates are handled robustly.
7. Track states remain strictly isolated and bounded.
"""

from datetime import datetime, timedelta, timezone
import time
import pytest

from app.config.schema import TemporalLivenessConfig
from app.core.contracts import (
    BoundingBox,
    DetectionSecurityState,
    FaceDetection,
    FaceQuality,
    Frame,
    LivenessResult,
    TemporalLivenessObservation,
    TemporalObservationEntry,
)
from app.core.types import (
    EvidenceOverallState,
    EvidenceReasonCode,
    FaceQualityLevel,
    LivenessState,
    PadDecision,
    TemporalLivenessState,
    TrackId,
    TrackStability,
    TrackState,
)
from app.evidence.gates import SafetyGates
from app.evidence.history import TrackEvidenceHistory
from app.evidence.policy import EvidenceFusionPolicy
from app.evidence.types import EvidenceSnapshot
from app.liveness.visualization import LivenessVisualizer
from app.temporal.features import compute_temporal_evidence_scores
from app.temporal.state_machine import TemporalStateMachine


def _build_window(
    count: int = 10,
    is_live: bool = True,
    is_static: bool = False,
    pad_score: float = 0.92,
    pad_decision: PadDecision = PadDecision.BONA_FIDE,
    is_usable: bool = True,
    interval_ms: float = 100.0,
    start_time: datetime | None = None,
    track_id: int = 1,
) -> list[TemporalObservationEntry]:
    """Helper to synthesize temporal observation windows with exact characteristics."""
    t0 = start_time or datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)
    entries: list[TemporalObservationEntry] = []

    for i in range(count):
        if is_static:
            cx = 100.0
            cy = 100.0
            yaw = 0.0
            pitch = 0.0
        elif is_live:
            cx = 100.0 + (i % 3) * 1.5
            cy = 100.0 + (i % 2) * 1.0
            yaw = (i % 3) * 1.0
            pitch = (i % 2) * 0.8
        else:
            cx = 100.0
            cy = 100.0
            yaw = 0.0
            pitch = 0.0

        bbox = BoundingBox(x1=cx - 25, y1=cy - 25, x2=cx + 25, y2=cy + 25)
        entries.append(
            TemporalObservationEntry(
                track_id=TrackId(track_id),
                frame_id=i,
                timestamp=t0 + timedelta(milliseconds=i * interval_ms),
                face_bbox=bbox,
                detection_confidence=0.92,
                yaw=yaw,
                pitch=pitch,
                quality_score=0.85 if is_usable else 0.20,
                quality_usable=is_usable,
                passive_pad_score=pad_score,
                passive_pad_decision=pad_decision,
                frame_interval_ms=interval_ms if i > 0 else 0.0,
            )
        )

    return entries


# ===========================================================================
# 1. Stationary Genuine Live Person Tests
# ===========================================================================

class TestStationaryLivePerson:
    """Verifies that a genuine person sitting still is never rejected as NOT LIVE."""

    def test_stationary_live_person_never_marked_spoof(self) -> None:
        """A motionless person with bona fide passive PAD (0.95) must never become TEMPORAL_SPOOF."""
        config = TemporalLivenessConfig(
            min_observations=4,
            consecutive_live_required=2,
            consecutive_spoof_required=2,
            live_score_threshold=0.65,
            spoof_score_threshold=0.40,
        )
        sm = TemporalStateMachine(config)
        t0 = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)

        # Simulate 30 consecutive frames (3.0 seconds) of sitting completely still
        for frame_idx in range(4, 30):
            current_time = t0 + timedelta(milliseconds=frame_idx * 100)
            window = _build_window(
                count=min(frame_idx, 15),
                is_live=True,
                is_static=True,  # Completely static & rigid
                pad_score=0.95,
                pad_decision=PadDecision.BONA_FIDE,
                start_time=t0 + timedelta(milliseconds=(frame_idx - min(frame_idx, 15)) * 100),
            )
            state = sm.update(window, current_time)

            # Security Invariant: MUST NEVER BE SPOOF
            assert state != TemporalLivenessState.TEMPORAL_SPOOF, (
                f"Frame {frame_idx}: Stationary live person incorrectly classified as TEMPORAL_SPOOF!"
            )
            assert sm.spoof_score < 0.40, f"Frame {frame_idx}: Spoof score {sm.spoof_score} too high!"

        # Features evaluation check
        live_s, spoof_s, unc, codes = compute_temporal_evidence_scores(window, config)
        assert "static_face_awaiting_motion" in codes
        assert "static_rigid_photo_presentation" not in codes
        assert spoof_s <= 0.35

    def test_transition_from_motion_to_still_holds_live(self) -> None:
        """After establishing TEMPORAL_LIVE, a motion pause holds LIVE via hysteresis."""
        config = TemporalLivenessConfig(
            min_observations=4,
            consecutive_live_required=2,
            live_hysteresis_decay_seconds=3.0,
        )
        sm = TemporalStateMachine(config)
        t0 = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)

        # 1. Establish TEMPORAL_LIVE with natural micro-motion
        for i in range(4, 8):
            win = _build_window(count=i, is_live=True, is_static=False, pad_score=0.90)
            now = t0 + timedelta(milliseconds=i * 100)
            state = sm.update(win, now)

        assert state == TemporalLivenessState.TEMPORAL_LIVE

        # 2. Person pauses motion completely for 10 frames (1.0s)
        for i in range(8, 18):
            win = _build_window(count=10, is_live=True, is_static=True, pad_score=0.90)
            now = t0 + timedelta(milliseconds=i * 100)
            state = sm.update(win, now)
            # Hysteresis invariant: state remains TEMPORAL_LIVE
            assert state == TemporalLivenessState.TEMPORAL_LIVE
            assert "Holding temporal live" in sm.reason

    def test_decay_to_uncertain_after_extended_stillness(self) -> None:
        """After prolonged stillness exceeding hysteresis window, decay to UNCERTAIN, never SPOOF."""
        config = TemporalLivenessConfig(
            min_observations=4,
            consecutive_live_required=2,
            live_hysteresis_decay_seconds=2.0,
        )
        sm = TemporalStateMachine(config)
        t0 = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)

        # 1. Establish TEMPORAL_LIVE
        for i in range(4, 8):
            win = _build_window(count=i, is_live=True, is_static=False, pad_score=0.90)
            sm.update(win, t0 + timedelta(milliseconds=i * 100))
        assert sm.state == TemporalLivenessState.TEMPORAL_LIVE

        # 2. Jump forward 3.5 seconds (exceeding 2.0s hysteresis) of complete stillness
        t_future = t0 + timedelta(seconds=4.5)
        win = _build_window(count=10, is_live=True, is_static=True, pad_score=0.90, start_time=t_future - timedelta(seconds=1))
        state = sm.update(win, t_future)

        # Invariant: Decays to UNCERTAIN, NEVER SPOOF
        assert state == TemporalLivenessState.UNCERTAIN
        assert state != TemporalLivenessState.TEMPORAL_SPOOF


# ===========================================================================
# 2. Presentation Attack Fail-Closed Security Tests
# ===========================================================================

class TestPresentationAttackSecurity:
    """Verifies that actual spoofs (photos, screens, replays) are strictly blocked."""

    def test_static_printed_photo_blocked_promptly(self) -> None:
        """A printed photo attack with low passive PAD score is blocked within <= 2 evaluations."""
        config = TemporalLivenessConfig(
            min_observations=4,
            consecutive_spoof_required=2,
        )
        sm = TemporalStateMachine(config)
        t0 = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)

        # Feed static printed photo: pad_score = 0.15, PadDecision.PRESENTATION_ATTACK
        win = _build_window(
            count=8,
            is_live=False,
            is_static=True,
            pad_score=0.15,
            pad_decision=PadDecision.PRESENTATION_ATTACK,
        )
        state = sm.update(win, t0)

        # Security Invariant: Verified presentation attack transitions immediately to TEMPORAL_SPOOF
        assert state == TemporalLivenessState.TEMPORAL_SPOOF
        assert sm.spoof_score >= 0.70

    def test_screen_replay_attack_blocked(self) -> None:
        """Screen replay attack is blocked fail-closed."""
        config = TemporalLivenessConfig(min_observations=4)
        sm = TemporalStateMachine(config)
        t0 = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)

        win = _build_window(
            count=6,
            is_live=False,
            is_static=False,  # Replay may have moving video
            pad_score=0.10,
            pad_decision=PadDecision.PRESENTATION_ATTACK,
        )
        state = sm.update(win, t0)
        assert state == TemporalLivenessState.TEMPORAL_SPOOF

    def test_asymmetric_spoof_promptly_revokes_live_state(self) -> None:
        """Presenting a spoof to an already LIVE track promptly revokes LIVE and blocks attendance."""
        config = TemporalLivenessConfig(
            min_observations=4,
            consecutive_live_required=2,
            consecutive_spoof_required=2,
        )
        sm = TemporalStateMachine(config)
        t0 = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)

        # 1. Establish LIVE
        for i in range(4, 7):
            win = _build_window(count=i, is_live=True, is_static=False, pad_score=0.90)
            sm.update(win, t0 + timedelta(milliseconds=i * 100))
        assert sm.state == TemporalLivenessState.TEMPORAL_LIVE

        # 2. Attacker holds up a photo (passive PAD detects spoof)
        t_attack = t0 + timedelta(seconds=2.0)
        spoof_win = _build_window(
            count=6,
            is_live=False,
            is_static=True,
            pad_score=0.10,
            pad_decision=PadDecision.PRESENTATION_ATTACK,
            start_time=t_attack,
        )
        state = sm.update(spoof_win, t_attack)

        # Security Invariant: LIVE MUST BE IMMEDIATELY REVOKED
        assert state == TemporalLivenessState.TEMPORAL_SPOOF
        assert sm.state != TemporalLivenessState.TEMPORAL_LIVE


# ===========================================================================
# 3. Quality vs Spoof Distinction Tests
# ===========================================================================

class TestQualityVsSpoofDistinction:
    """Verifies that low face quality does NOT become false presentation attacks."""

    def test_low_quality_yields_insufficient_quality_not_spoof(self) -> None:
        """Blurry, occluded, or extreme pose faces must yield INSUFFICIENT_QUALITY, never SPOOF."""
        config = TemporalLivenessConfig(min_observations=4)
        sm = TemporalStateMachine(config)
        t0 = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)

        # All observations fail quality gate (quality_usable=False)
        win = _build_window(count=8, is_live=True, is_usable=False, pad_score=0.50)
        state = sm.update(win, t0)

        assert state == TemporalLivenessState.INSUFFICIENT_QUALITY
        assert state != TemporalLivenessState.TEMPORAL_SPOOF
        assert sm.spoof_score < 0.50


# ===========================================================================
# 4. Cross-Modal Conflict & UI Visualization Tests
# ===========================================================================

class TestCrossModalConflictAndUI:
    """Verifies that PAD_CONFLICT is handled as CONFLICT/UNCERTAIN and not displayed as NOT LIVE."""

    def test_conflict_routes_to_uncertain_in_pipeline(self) -> None:
        """When passive is BONA_FIDE but temporal is PAD_CONFLICT, pipeline security state is UNCERTAIN."""
        visualizer = LivenessVisualizer()

        # Build a temporal observation with PAD_CONFLICT
        t_obs = TemporalLivenessObservation(
            source_id="cam0",
            track_id=TrackId(1),
            frame_id=10,
            timestamp=datetime.now(timezone.utc),
            state=TemporalLivenessState.PAD_CONFLICT,
            temporal_live_score=0.55,
            temporal_spoof_score=0.45,
            reason="Passive PAD bona fide conflicts with temporal static dynamics",
        )

        liv_res = LivenessResult(
            state=LivenessState.LIVE,
            decision=PadDecision.BONA_FIDE,
            score=0.92,
            confidence=0.85,
        )

        # Visualize security card via _resolve_status
        status = visualizer._resolve_status(
            track_id=TrackId(1),
            fresh_result=liv_res,
            quality=None,
            now=time.monotonic(),
            temporal_obs=t_obs,
        )

        # Invariant: Conflict must NOT be displayed as NOT LIVE
        assert status.status_text != "NOT LIVE"
        assert status.status_text in ("CONFLICT", "UNCERTAIN")
        assert status.decision != PadDecision.PRESENTATION_ATTACK

    def test_safety_gate_handles_pad_conflict_fail_closed_without_spoof_block(self) -> None:
        """Gate 2 catches PAD_CONFLICT as CONFLICT (attendance ineligible, but not SPOOF_BLOCKED)."""
        policy = EvidenceFusionPolicy()
        gates = SafetyGates(policy)
        history = TrackEvidenceHistory(track_id=TrackId(1), source_id="cam0", policy=policy)
        now = time.monotonic()

        snapshot = EvidenceSnapshot(
            monotonic_time=now,
            wall_time=datetime.now(timezone.utc),
            track_id=TrackId(1),
            frame_id=1,
            track_age_frames=10,
            track_state=TrackState.CONFIRMED,
            temporal_stability=1.0,
            quality_score=0.85,
            quality_level=FaceQualityLevel.GOOD,
            pad_state=LivenessState.LIVE,
            pad_decision=PadDecision.BONA_FIDE,
            pad_score=0.92,
            temporal_state=TemporalLivenessState.PAD_CONFLICT,
            temporal_live_score=0.55,
            temporal_spoof_score=0.45,
            similarity=0.85,
            margin=0.20,
        )

        result = gates.evaluate(snapshot, history, now_mono=now)

        # Security Invariant: Fails closed, but as CONFLICT, not SPOOF_BLOCKED
        assert result.passed is False
        assert result.overall_state == EvidenceOverallState.CONFLICT
        assert EvidenceReasonCode.CONFLICTING_EVIDENCE in result.reason_codes
        assert result.overall_state != EvidenceOverallState.SPOOF_BLOCKED


# ===========================================================================
# 5. Variable FPS and Track Lifecycle Tests
# ===========================================================================

class TestTemporalRobustness:
    """Verifies time-aware operation across frame drops and track lifecycle."""

    def test_variable_fps_and_frame_drop_handling(self) -> None:
        """Frame drops and jittered intervals (30ms to 200ms) are handled gracefully."""
        config = TemporalLivenessConfig(min_observations=4)
        sm = TemporalStateMachine(config)
        t0 = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)

        # Synthetic observations with uneven timestamps and natural micro-motion
        intervals = [33, 33, 100, 200, 33, 50, 150]
        entries: list[TemporalObservationEntry] = []
        curr_time = t0
        for i, delta in enumerate(intervals):
            curr_time += timedelta(milliseconds=delta)
            bbox = BoundingBox(x1=100 + (i % 3) * 1.5, y1=100 + (i % 2) * 1.0, x2=150, y2=150)
            entries.append(
                TemporalObservationEntry(
                    track_id=TrackId(1),
                    frame_id=i,
                    timestamp=curr_time,
                    face_bbox=bbox,
                    detection_confidence=0.90,
                    yaw=(i % 3) * 1.0,
                    pitch=(i % 2) * 0.8,
                    quality_score=0.80,
                    quality_usable=True,
                    passive_pad_score=0.88,
                    passive_pad_decision=PadDecision.BONA_FIDE,
                    frame_interval_ms=float(delta),
                )
            )

        state = sm.update(entries, curr_time)
        assert state in (TemporalLivenessState.EVALUATING, TemporalLivenessState.TEMPORAL_LIVE)
        assert state != TemporalLivenessState.TEMPORAL_SPOOF
        assert sm.uncertainty <= 0.60

    def test_track_ttl_expiration_resets_state_cleanly(self) -> None:
        """Unobserved track exceeding TTL expires back to COLLECTING cleanly."""
        config = TemporalLivenessConfig(min_observations=4, result_ttl_seconds=3.0)
        sm = TemporalStateMachine(config)
        t0 = datetime(2026, 9, 11, 10, 0, 0, tzinfo=timezone.utc)

        win = _build_window(count=6, is_live=True, start_time=t0)
        sm.update(win, t0)

        # 5 seconds later (TTL expired)
        t_expired = t0 + timedelta(seconds=5.0)
        win_empty: list[TemporalObservationEntry] = []
        state = sm.update(win_empty, t_expired)

        assert sm.state == TemporalLivenessState.PENDING
        assert sm.stability == TrackStability.RECOVERING
