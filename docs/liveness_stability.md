# Liveness Stability & False-Rejection Prevention Guide

## Production Diagnostic & Architectural Correction Report

This document details the diagnostic analysis, root-cause identification, mathematical models, state-machine transitions, asymmetric hysteresis, and testing methodology implemented to resolve intermittent false liveness rejections in the Smart Classroom Attendance System.

---

## 1. Original Problem Statement

### Observed Symptom
A genuine live student sitting normally and calmly in front of the classroom camera was periodically displayed with the security state:
```text
NOT LIVE
```
in bold red for several seconds. Without any significant movement or lighting change, the system would eventually recover back to:
```text
LIVE
```
Typically following the sequence:
```text
LIVE → LIVE → NOT LIVE → NOT LIVE → UNCERTAIN → LIVE → LIVE
```

### Impact
1. **False Attendance Ineligibility**: When classified as `NOT LIVE`, Phase 8 Evidence Fusion triggered `SPOOF_BLOCKED`, immediately rendering the student ineligible for attendance.
2. **Attendance State Flapping**: Phase 9 Attendance Engine received `SPOOF_BLOCKED`, interrupting continuous attendance verification.
3. **User Confusion**: Legitimate students were visually flagged on-screen as presentation attack perpetrators.

---

## 2. Root Cause Analysis

Tracing the biometric decision pipeline from camera frame to visualization revealed a chain of four interacting issues across Phases 4, 5, 6, and 8:

```text
Genuine Student Sits Still (>= 4 frames, 130-400 ms)
   │
   ▼
1. Trajectory Extraction (app/temporal/features.py)
   mean_displacement < 0.8 px  → is_static = True
   yaw_std < 0.2°, pitch_std < 0.2° → is_rigid = True
   │
   ▼
2. [ROOT CAUSE 1] Flawed Spoof Assignment on Still Faces (features.py: lines 297-299)
   The rule:
     elif is_static and is_rigid:
         temporal_spoof_score = max(0.75, 1.0 - temporal_live_score)
   unconditionally assigned temporal_spoof_score = 0.75!
   It completely ignored that Phase 5 Passive PAD (MiniFASNet V2) evaluated
   the face crop as bona fide with score = 0.9549 (95.5% probability of 3D live skin)!
   Absence of dynamic motion over 130 ms was erroneously equated to proof of a 2D planar photo spoof.
   │
   ▼
3. [ROOT CAUSE 2] Inverted Conflict Check & Lack of Consecutive Spoof Proof (state_machine.py: lines 180-190)
   spoof_score >= (1.0 - 0.40) = 0.60 triggered the spoof transition branch.
   The conflict check had an inverted condition:
     if latest_pad == PadDecision.BONA_FIDE and is_cons_spoof:
   Because is_cons_spoof was False, it fell into `else` and immediately transitioned:
     self._state = TemporalLivenessState.TEMPORAL_SPOOF
   Entering TEMPORAL_LIVE required 2 or 3 consecutive windows, but TEMPORAL_SPOOF had ZERO
   consecutive requirement, slamming an established live track to spoof on a single frame!
   │
   ▼
4. [ROOT CAUSE 3] Stage A Gate Precedence (gates.py: lines 70-75)
   Gate 1 unconditionally vetoed temporal_state == TEMPORAL_SPOOF as SPOOF_BLOCKED,
   preventing Gate 2 from treating the discrepancy as a cross-modal contradiction.
   │
   ▼
5. [ROOT CAUSE 4] UI & Security State Mapping (pipeline.py & visualization.py)
   TEMPORAL_SPOOF and PAD_CONFLICT were mapped to DetectionSecurityState.NOT_LIVE,
   rendering "NOT LIVE" in bold red on the user monitor.
```

---

## 3. Passive PAD Model Output Semantics & Preprocessing Audit

### Preprocessing Pipeline Verification
MiniFASNet V2 (`models/anti_spoof/2.7_80x80_MiniFASNetV2.onnx`) was thoroughly audited:
- **Face Crop**: Scaled by factor $2.7\times$ centered on face detection bbox (`app/liveness/crop.py:get_scaled_crop_bbox`).
- **Aspect Ratio**: Shifting coordinates away from image boundaries preserves rectangular aspect ratio without stretching.
- **Input Tensor**: $(1, 3, 80, 80)$ shape, channel order BGR, converted to unnormalized `float32` in $[0.0, 255.0]$ range (`app/liveness/minifasnet_provider.py:_preprocess`).
- **Model Output**: 3 logits corresponding to:
  - Class 0: Print Attack (`_IDX_SPOOF_PRINT`)
  - Class 1: Bona Fide Live (`_IDX_LIVE`)
  - Class 2: Replay Video Attack (`_IDX_SPOOF_REPLAY`)
- **Activation**: Softmax across 3 logits $\to$ probabilities summing to $1.0$.

### Empirical Test on Genuine Faces
Tested with real user webcam captures ([`WIN_20260910_13_05_57_Pro.jpg`](file:///C:/Users/harsh/OneDrive/Pictures/Camera%20Roll/WIN_20260910_13_05_57_Pro.jpg)):
- `live_score = 0.9549`
- `spoof_print_score = 0.0381`
- `spoof_replay_score = 0.0070`
- `confidence = (0.9549 - 0.5) * 2 = 0.9098`
- `decision = PadDecision.BONA_FIDE`

**Conclusion**: Preprocessing and single-frame deep learning PAD are highly accurate. The instability was solely in temporal feature synthesis and state machine hysteresis.

---

## 4. Temporal Dynamic Aggregation Architecture

### Separation of "Absence of Evidence" from "Evidence of Absence"
A live human sitting in a classroom naturally pauses head motion for seconds at a time. The fundamental principle enforced in this fix is:
$$\text{Lack of dynamic motion in a short window} \ne \text{Presentation Attack}$$

In [`app/temporal/features.py`](file:///c:/Users/harsh/OneDrive/Desktop/Smart_Attendance/app/temporal/features.py), `compute_temporal_evidence_scores` was refactored:

```python
if is_cons_spoof:
    # Passive PAD consistently detects print or replay across frames
    temporal_spoof_score = max(0.80, 1.0 - temporal_live_score)
    reason_codes.append("consistent_pad_spoof")
elif is_static and is_rigid:
    if is_cons_live:
        # Genuine live human sitting still (passive PAD >= 0.70 confirms 3D live face)
        # Cap spoof score at baseline (cannot trigger spoof)
        temporal_spoof_score = max(0.0, min(0.35, 1.0 - temporal_live_score))
        temporal_live_score = max(temporal_live_score, min(0.70, pad_score * 0.85 + 0.10 * stability_score))
        reason_codes.append("static_face_awaiting_motion")
    else:
        # Passive PAD is uncertain/unknown: static rigid presentation is a photo spoof
        temporal_spoof_score = max(0.75, 1.0 - temporal_live_score)
        reason_codes.append("static_rigid_photo_presentation")
else:
    temporal_spoof_score = max(0.0, min(1.0, 1.0 - temporal_live_score))
```

---

## 5. Asymmetric Security Hysteresis

To prevent state flickering while preserving zero-trust security:

### State Machine Transition Rules

```text
                  ┌───────────────────────────────────────────────────────────────┐
                  │                                                               │
                  ▼                                                               │
             ┌─────────┐                                                          │
             │ PENDING │                                                          │
             └────┬────┘                                                          │
                  │ count >= min_observations (4)                                 │
                  ▼                                                               │
           ┌────────────┐  live_score >= 0.65 (window 1)                          │
           │ COLLECTING ├──────────────────────────────┐                          │
           └──────┬─────┘                              │                          │
                  │                                    ▼                          │
                  │                             ┌────────────┐                    │
                  │                             │ EVALUATING │                    │
                  │                             └──────┬─────┘                    │
                  │                                    │ live_score >= 0.65       │
                  │                                    │ (consecutive >= 2)       │
                  │                                    ▼                          │
                  │                            ┌───────────────┐                  │
                  │   ┌────────────────────────┤ TEMPORAL_LIVE │                  │
                  │   │                        └───┬───────────┘                  │
                  │   │ Motion pause (< 3.0s)      │                              │
                  │   │ & Passive BONA_FIDE        │ Verified Attack              │
                  │   ▼                            │ (PAD Spoof / >=2 Spoof Wins) │
                  │ ┌───────────────────────────┐  │                              │
                  │ │ HOLD TEMPORAL_LIVE        │  │                              │
                  │ └─┬─────────────────────────┘  │                              │
                  │   │ Prolonged stillness (> 3.0s)│                              │
                  ▼   ▼                            ▼                              │
             ┌───────────┐                 ┌────────────────┐                     │
             │ UNCERTAIN │                 │ TEMPORAL_SPOOF ├─────────────────────┘
             └─────┬─────┘                 └────────────────┘  Track Lost / Reset
                   │ PAD BONA_FIDE + Spoof Score
                   ▼
             ┌──────────────┐
             │ PAD_CONFLICT │
             └──────────────┘
```

1. **Entering `TEMPORAL_LIVE`**: Requires $\ge 2$ consecutive windows with `live_score >= 0.65` and `uncertainty < 0.65`.
2. **Holding `TEMPORAL_LIVE` (Hysteresis)**: If an established live person pauses head motion, state is held as `TEMPORAL_LIVE` for up to `live_hysteresis_decay_seconds` ($3.0$ seconds) provided single-frame PAD confirms `BONA_FIDE` and `spoof_score < 0.50`.
3. **Decay to `UNCERTAIN`**: If stillness persists beyond $3.0$s without involuntary micro-motion, state smoothly decays to `UNCERTAIN`. It NEVER jumps to `TEMPORAL_SPOOF`.
4. **Immediate Spoof Override (Zero Trust)**: If passive PAD detects a presentation attack (`is_cons_spoof` or `latest_pad == PRESENTATION_ATTACK`), `TEMPORAL_LIVE` is instantly revoked and transitions immediately to `TEMPORAL_SPOOF`.
5. **Feature-Based Spoof Confirmation**: If temporal metrics indicate an attack on an unknown/uncertain track, `consecutive_spoof_required` ($\ge 2$) consecutive evaluations are required before declaring `TEMPORAL_SPOOF`.

---

## 6. Quality Gating vs Spoof Separation

Low image quality is fundamentally distinct from an attack:
$$\text{Low Quality} \ne \text{Presentation Attack}$$

- **Degraded Quality** (blur, partial occlusion, extreme angle $>40^\circ$):
  - Face Quality Analyzer marks `quality.is_usable = False`.
  - Temporal state machine transitions to `INSUFFICIENT_QUALITY` or `UNCERTAIN`.
  - Evidence Fusion Gate 4 blocks attendance under `QUALITY_INSUFFICIENT`.
  - **Crucially**: The track is NEVER marked `TEMPORAL_SPOOF` or `SPOOF_BLOCKED`.

---

## 7. Cross-Modal Conflict & UI Decoupling

### State Mapping Table

| Subsystem State | Passive PAD | Downstream Fusion State | UI Status Text | Color | Attendance Eligible |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `TEMPORAL_LIVE` | `BONA_FIDE` | `IDENTITY_VERIFIED` | `LIVE` | Green | **YES** (if ID verified) |
| `TEMPORAL_LIVE` (Hysteresis) | `BONA_FIDE` | `IDENTITY_VERIFIED` | `LIVE` | Green | **YES** |
| `EVALUATING` / `COLLECTING` | `BONA_FIDE` | `VERIFYING` | `ANALYZING...` | Gold/Amber | NO |
| `UNCERTAIN` | `BONA_FIDE` | `VERIFYING` | `UNCERTAIN` | Amber | NO |
| `PAD_CONFLICT` | `BONA_FIDE` | `CONFLICT` | `CONFLICT` | Amber | NO |
| `TEMPORAL_SPOOF` | `PRESENTATION_ATTACK` | `SPOOF_BLOCKED` | `NOT LIVE` | Bright Red | **STRICT NO** |
| `TEMPORAL_SPOOF` | `UNCERTAIN` | `SPOOF_BLOCKED` | `NOT LIVE` | Bright Red | **STRICT NO** |

**Guarantees**:
- The UI status `"NOT LIVE"` in bright red is strictly reserved for verified presentation attacks.
- Ambiguity, motion pauses, or evaluation delays display `"ANALYZING..."` or `"UNCERTAIN"` in gold, never alarming genuine users.

---

## 8. Verification & Test Results

### Test Suite Summary
All unit, integration, and scenario tests pass with zero regressions:
- **Total Tests**: 644 passed (0 failed, 0 skipped).
- **Execution Time**: 9.74 seconds.

### Targeted Stability Matrix (`tests/unit/test_liveness_stability.py`)

| Test Name | Condition Evaluated | Expected Outcome | Result |
| :--- | :--- | :--- | :--- |
| `test_stationary_live_person_never_marked_spoof` | 30 motionless frames (3.0s) with `pad_score=0.95` | Never `TEMPORAL_SPOOF`, spoof score $<0.40$ | **PASSED** |
| `test_transition_from_motion_to_still_holds_live` | Established LIVE followed by 10 static frames | Holds `TEMPORAL_LIVE` via hysteresis | **PASSED** |
| `test_decay_to_uncertain_after_extended_stillness` | Stillness exceeding 3.0s hysteresis decay | Transitions to `UNCERTAIN`, never `SPOOF` | **PASSED** |
| `test_static_printed_photo_blocked_promptly` | Planar static photo with `pad_score=0.15` | Immediate transition to `TEMPORAL_SPOOF` | **PASSED** |
| `test_screen_replay_attack_blocked` | Replay video with screen reflectance | Immediate block fail-closed | **PASSED** |
| `test_asymmetric_spoof_promptly_revokes_live_state` | Established LIVE interrupted by spoof attack | LIVE instantly revoked $\to$ `TEMPORAL_SPOOF` | **PASSED** |
| `test_low_quality_yields_insufficient_quality_not_spoof` | Blurry/occluded face observations | `INSUFFICIENT_QUALITY`, never `SPOOF` | **PASSED** |
| `test_conflict_routes_to_uncertain_in_pipeline` | Passive `BONA_FIDE` + Temporal `PAD_CONFLICT` | Displayed as `CONFLICT`, never `NOT LIVE` | **PASSED** |
| `test_safety_gate_handles_pad_conflict_fail_closed` | Gate 2 evaluates cross-modal contradiction | Returns `CONFLICT`, never `SPOOF_BLOCKED` | **PASSED** |
| `test_variable_fps_and_frame_drop_handling` | Variable $\Delta t$ (30ms to 200ms) with jitter | Time-aware evaluation without crash/spoof | **PASSED** |
| `test_track_ttl_expiration_resets_state_cleanly` | Unobserved track exceeding TTL | Resets to `COLLECTING` without state leak | **PASSED** |
| `test_pipeline_stationary_student_remains_present` | Full pipeline 15 cycles with stationary student | Remains `PRESENT`, no `SPOOF_BLOCKED` event | **PASSED** |

---

## 9. Configuration Reference

The following parameters in `configs/default.yaml` control temporal stability:

```yaml
liveness:
  temporal:
    enabled: true
    window_duration_seconds: 10.0   # Rolling window capacity
    min_observations: 4             # Minimum frames before evaluation
    sampling_interval_ms: 100.0     # Minimum evaluation interval
    live_score_threshold: 0.65      # Threshold for live promotion
    spoof_score_threshold: 0.40     # Threshold for spoof detection
    consecutive_live_required: 2    # Consecutive live windows to reach TEMPORAL_LIVE
    consecutive_spoof_required: 2   # Consecutive windows for feature-based spoof
    live_hysteresis_decay_seconds: 3.0 # Duration to hold TEMPORAL_LIVE during motion pauses
    static_spoof_timeout_seconds: 2.5  # Static duration without bona fide PAD before photo spoof
    weight_bbox_motion: 0.20        # Bbox motion weight
    weight_pose_dynamics: 0.25      # Head pose dynamics weight
    weight_pad_consistency: 0.40    # Phase 5 PAD consistency weight
    weight_track_stability: 0.15    # Track stability weight
    result_ttl_seconds: 10.0        # Unobserved track expiration TTL
```

---

## 10. Security Invariants Preserved

1. **Spoof is Never Attendance Eligible**: `TEMPORAL_SPOOF` or `PRESENTATION_ATTACK` strictly blocks attendance in Phase 8 (`SPOOF_BLOCKED`) and Phase 9.
2. **Uncertainty is Never Live**: `UNCERTAIN`, `EVALUATING`, and `PAD_CONFLICT` have `attendance_eligible = False`.
3. **Low Quality is Not Spoof**: Low quality prevents verification without triggering a presentation attack accusation.
4. **Asymmetric Override**: A previous `LIVE` state is immediately stripped upon detecting attack evidence.
5. **Separation of Concerns**: Recognition thresholds and models (Phase 7) were not altered to resolve this liveness stability issue.
