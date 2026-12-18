"""Stateless feature extraction and scoring from temporal observation windows.

Extracts trajectory dynamics across bbox motion, head pose variations,
passive PAD consistency, and frame timing to distinguish genuine live human faces
from static photo presentations, replay attacks, and rigid planar spoofs.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from app.config.schema import TemporalLivenessConfig
from app.core.contracts import TemporalObservationEntry
from app.core.types import PadDecision


def extract_bbox_motion(
    window: list[TemporalObservationEntry],
    static_threshold_px: float = 0.8,
) -> tuple[float, float, bool]:
    """Extract face bounding box displacement metrics across observation window.

    Args:
        window: Consecutive temporal observations for a track.
        static_threshold_px: Mean displacement below which motion is considered static.

    Returns:
        tuple of:
            - mean displacement in pixels
            - standard deviation of displacement in pixels
            - is_static boolean flag (indicating abnormally static face presentation)
    """
    if len(window) < 2:
        return 0.0, 0.0, False

    displacements: list[float] = []
    for i in range(1, len(window)):
        disp = window[i].bbox_displacement_px
        if disp == 0.0:
            c1_x = (window[i].face_bbox.x1 + window[i].face_bbox.x2) / 2.0
            c1_y = (window[i].face_bbox.y1 + window[i].face_bbox.y2) / 2.0
            c0_x = (window[i - 1].face_bbox.x1 + window[i - 1].face_bbox.x2) / 2.0
            c0_y = (window[i - 1].face_bbox.y1 + window[i - 1].face_bbox.y2) / 2.0
            disp = float(math.sqrt((c1_x - c0_x) ** 2 + (c1_y - c0_y) ** 2))
        displacements.append(disp)

    if not displacements:
        return 0.0, 0.0, False

    mean_disp = float(np.mean(displacements))
    std_disp = float(np.std(displacements))
    is_static = bool(len(window) >= 5 and mean_disp < static_threshold_px and std_disp < 0.5)

    return mean_disp, std_disp, is_static


def extract_pose_dynamics(
    window: list[TemporalObservationEntry],
    rigid_std_threshold_deg: float = 0.20,
) -> tuple[float, float, bool]:
    """Extract head pose variability (yaw/pitch) across the observation window.

    Natural live human heads exhibit subtle involuntary micro-movements, respiration,
    and minor tremor (yaw/pitch std >= 0.3° over 2-3 seconds).
    A completely rigid presentation (yaw/pitch std < 0.2°) indicates a planar photo
    fixed in space or on a rigid mount.

    Args:
        window: Consecutive temporal observations for a track.
        rigid_std_threshold_deg: Standard deviation threshold below which pose is rigid.

    Returns:
        tuple of:
            - yaw standard deviation in degrees
            - pitch standard deviation in degrees
            - is_rigid boolean flag
    """
    if len(window) < 2:
        return 0.0, 0.0, False

    yaws = [e.yaw for e in window]
    pitches = [e.pitch for e in window]

    yaw_std = float(np.std(yaws))
    pitch_std = float(np.std(pitches))

    is_rigid = bool(len(window) >= 5 and yaw_std < rigid_std_threshold_deg and pitch_std < rigid_std_threshold_deg)
    return yaw_std, pitch_std, is_rigid


def extract_pad_score_consistency(
    window: list[TemporalObservationEntry],
    min_frames: int = 5,
    live_fraction_threshold: float = 0.60,
    spoof_fraction_threshold: float = 0.40,
) -> tuple[float, float, float, float, bool, bool]:
    """Extract statistical consistency of Phase 5 passive PAD scores across window.

    A genuine live person will show consistently high live scores (BONA_FIDE)
    across the temporal window. Conversely, a spoof (photo or screen) will show
    persistent PRESENTATION_ATTACK decisions or low PAD scores.

    Args:
        window: Consecutive temporal observations for a track.
        min_frames: Minimum PAD observations needed for consistency flags.
        live_fraction_threshold: Fraction of live decisions required for consistent live.
        spoof_fraction_threshold: Fraction of spoof decisions required for consistent spoof.

    Returns:
        tuple of:
            - mean PAD score (0.0 to 1.0)
            - std PAD score
            - fraction of frames evaluated as live
            - fraction of frames evaluated as spoof
            - is_consistent_live boolean
            - is_consistent_spoof boolean
    """
    pad_entries = [e for e in window if e.passive_pad_score is not None]

    if not pad_entries:
        return 0.0, 0.0, 0.0, 0.0, False, False

    scores = [e.passive_pad_score for e in pad_entries if e.passive_pad_score is not None]
    mean_score = float(np.mean(scores)) if scores else 0.0
    std_score = float(np.std(scores)) if scores else 0.0

    live_count = sum(
        1 for e in pad_entries
        if e.passive_pad_decision == PadDecision.BONA_FIDE or (e.passive_pad_score is not None and e.passive_pad_score >= 0.65)
    )
    spoof_count = sum(
        1 for e in pad_entries
        if e.passive_pad_decision == PadDecision.PRESENTATION_ATTACK or (e.passive_pad_score is not None and e.passive_pad_score <= 0.40)
    )

    total = len(pad_entries)
    frac_live = float(live_count / total) if total > 0 else 0.0
    frac_spoof = float(spoof_count / total) if total > 0 else 0.0

    is_consistent_live = bool(total >= min_frames and frac_live >= live_fraction_threshold)
    is_consistent_spoof = bool(total >= min_frames and frac_spoof >= spoof_fraction_threshold)

    return mean_score, std_score, frac_live, frac_spoof, is_consistent_live, is_consistent_spoof


def extract_frame_interval_stats(
    window: list[TemporalObservationEntry],
) -> tuple[float, float, float]:
    """Calculate frame interval metrics and effective observation FPS.

    Args:
        window: Consecutive temporal observations for a track.

    Returns:
        tuple of:
            - mean interval in ms
            - std of interval in ms
            - effective fps
    """
    if len(window) < 2:
        return 0.0, 0.0, 0.0

    intervals: list[float] = []
    for i in range(1, len(window)):
        interval = window[i].frame_interval_ms
        if interval == 0.0:
            t1 = window[i].timestamp
            t0 = window[i - 1].timestamp
            interval = max(0.0, (t1 - t0).total_seconds() * 1000.0)
        if interval > 0.0:
            intervals.append(interval)

    if not intervals:
        return 0.0, 0.0, 0.0

    mean_interval = float(np.mean(intervals))
    std_interval = float(np.std(intervals))
    effective_fps = float(1000.0 / mean_interval) if mean_interval > 0 else 0.0

    return mean_interval, std_interval, effective_fps


def compute_temporal_evidence_scores(
    window: list[TemporalObservationEntry],
    config: TemporalLivenessConfig,
) -> tuple[float, float, float, list[str]]:
    """Compute multi-signal temporal liveness score, spoof score, uncertainty, and reason codes.

    Aggregates:
    - Bbox motion dynamics (penalizes completely static presentations)
    - Head pose dynamics (penalizes rigid 2D planar movement)
    - Passive PAD temporal consistency (weighed strongly)
    - Sample continuity & observation density

    Args:
        window: Consecutive temporal observations for a track.
        config: Temporal configuration containing thresholds and weights.

    Returns:
        tuple of:
            - temporal_live_score [0.0, 1.0]
            - temporal_spoof_score [0.0, 1.0]
            - temporal_uncertainty [0.0, 1.0]
            - reason_codes (list of explanatory flags)
    """
    reason_codes: list[str] = []

    if len(window) < config.min_observations:
        reason_codes.append("insufficient_history")
        return 0.0, 0.0, 1.0, reason_codes

    # 1. Bbox motion
    mean_disp, std_disp, is_static = extract_bbox_motion(window)
    if is_static:
        motion_score = 0.15
        reason_codes.append("suspicious_static_face")
    elif mean_disp > 40.0:
        # Extreme displacement could indicate tracking instability or rapid camera panning
        motion_score = 0.50
        reason_codes.append("excessive_motion")
    else:
        # Natural human micro-motion in classroom: 1.0 to 15.0 px displacement
        if 1.0 <= mean_disp <= 20.0:
            motion_score = 0.85
        elif mean_disp < 1.0:
            motion_score = 0.40
        else:
            motion_score = 0.70

    # 2. Pose dynamics
    yaw_std, pitch_std, is_rigid = extract_pose_dynamics(window)
    if is_rigid:
        pose_score = 0.20
        reason_codes.append("rigid_planar_pose")
    else:
        # Natural live head variation: yaw_std > 0.4° or pitch_std > 0.4°
        total_pose_std = yaw_std + pitch_std
        if total_pose_std >= 0.8:
            pose_score = 0.90
            reason_codes.append("natural_head_dynamics")
        elif total_pose_std >= 0.3:
            pose_score = 0.75
        else:
            pose_score = 0.45

    # 3. PAD score consistency across window
    pad_mean, pad_std, frac_live, frac_spoof, is_cons_live, is_cons_spoof = extract_pad_score_consistency(
        window,
        min_frames=config.min_pad_consistent_frames,
        live_fraction_threshold=config.live_pad_fraction_threshold,
        spoof_fraction_threshold=config.spoof_pad_fraction_threshold,
    )

    pad_entries = [e for e in window if e.passive_pad_score is not None]
    if not pad_entries:
        pad_score = 0.50
        reason_codes.append("no_pad_observations")
    elif is_cons_spoof:
        pad_score = min(0.20, pad_mean)
        reason_codes.append("persistent_passive_spoof")
    elif is_cons_live:
        pad_score = max(0.80, pad_mean)
        reason_codes.append("consistent_passive_live")
    else:
        pad_score = pad_mean

    # 4. Observation count / stability factor
    obs_ratio = min(1.0, float(len(window)) / max(float(config.min_observations), 1.0))
    stability_score = 0.5 + 0.5 * obs_ratio

    # Weighted combination
    w_motion = config.weight_bbox_motion
    w_pose = config.weight_pose_dynamics
    w_pad = config.weight_pad_consistency
    w_stab = config.weight_track_stability
    w_sum = w_motion + w_pose + w_pad + w_stab
    if w_sum > 0:
        w_motion /= w_sum
        w_pose /= w_sum
        w_pad /= w_sum
        w_stab /= w_sum

    temporal_live_score = float(
        w_motion * motion_score
        + w_pose * pose_score
        + w_pad * pad_score
        + w_stab * stability_score
    )
    temporal_live_score = max(0.0, min(1.0, temporal_live_score))

    # Spoof score calculation with PAD corroboration and duration awareness
    window_duration = 0.0
    if len(window) >= 2:
        try:
            window_duration = max(0.0, (window[-1].timestamp - window[0].timestamp).total_seconds())
        except Exception:
            window_duration = 0.0

    static_timeout = getattr(config, "static_spoof_timeout_seconds", 2.5)

    if is_cons_spoof:
        temporal_spoof_score = max(0.80, 1.0 - temporal_live_score)
        reason_codes.append("consistent_pad_spoof")
    elif is_static and is_rigid:
        if is_cons_live:
            # Genuine live human sitting still (verified by Phase 5 passive PAD >= 0.70)
            # A still face with bona fide reflectance/texture is NOT a presentation attack.
            temporal_spoof_score = max(0.0, min(0.35, 1.0 - temporal_live_score))
            temporal_live_score = max(temporal_live_score, min(0.70, pad_score * 0.85 + 0.10 * stability_score))
            reason_codes.append("static_face_awaiting_motion")
        else:
            # Static rigid presentation without passive bona fide confirmation -> static photo attack
            temporal_spoof_score = max(0.75, 1.0 - temporal_live_score)
            reason_codes.append("static_rigid_photo_presentation")
    else:
        temporal_spoof_score = max(0.0, min(1.0, 1.0 - temporal_live_score))

    # Uncertainty calculation
    score_margin = abs(temporal_live_score - temporal_spoof_score)
    temporal_uncertainty = max(0.0, min(1.0, 1.0 - score_margin * obs_ratio))

    return temporal_live_score, temporal_spoof_score, temporal_uncertainty, reason_codes
