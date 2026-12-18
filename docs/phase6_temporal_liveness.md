# Phase 6: Temporal Liveness & Spatiotemporal Presentation Attack Detection (PAD)

## 1. Overview & Architecture

Phase 6 implements a production-grade multi-signal **Spatiotemporal Presentation Attack Detection (Temporal PAD)** engine. It operates alongside Phase 5 Passive PAD, adhering strictly to the biometric security axiom:

$$\text{DETECTED} \neq \text{TRACKED} \neq \text{LIVE} \neq \text{ATTENDANCE}$$

A single-frame passive classification cannot guarantee biometric authenticity. A static photograph, phone replay, or screen can momentarily present features resembling a genuine face crop. Phase 6 analyzes trajectories over rolling temporal observation windows across four independent spatiotemporal signal dimensions:

1. **Bounding Box Motion Dynamics**: Centroid displacement, velocity variance, area delta, jitter vs. rigid movement.
2. **3D Pose Dynamics**: Yaw, pitch, and roll angular velocities and standard deviations, differentiating natural 3D head movement from rigid 2D planar movement.
3. **Passive PAD Score Temporal Consistency**: Statistical distribution (mean, variance, skewness) of Phase 5 liveness scores over the observation window.
4. **Frame Interval & Sampling Dynamics**: Inter-frame time deltas ($\Delta t$), sampling regularity, effective FPS, and detector stability.

```
                    ┌─────────────────────────────────────────────────────────┐
                    │                      Frame Stream                       │
                    └───────────────────────────┬─────────────────────────────┘
                                                │
                                                ▼
                                    ┌───────────────────────┐
                                    │ Person / Face Tracker │
                                    │ (ByteTrack / BoTSORT) │
                                    └───────────┬───────────┘
                                                │ (track_id, bbox, landmarks)
                                                ▼
                     ┌─────────────────────────────────────────────────────┐
                     │            Phase 5: Passive PAD Evaluation          │
                     │         (MiniFASNetV2 / Multi-Scale Texture)        │
                     └──────────────────────────┬──────────────────────────┘
                                                │ (pad_score, decision)
                                                ▼
                     ┌─────────────────────────────────────────────────────┐
                     │          Phase 6: Temporal Liveness Provider        │
                     │                                                     │
                     │  ┌───────────────────┐     ┌──────────────────────┐ │
                     │  │  Temporal Buffer  │────▶│ Multi-Signal Feature │ │
                     │  │ (Per-Track Window)│     │      Extraction      │ │
                     │  └───────────────────┘     └──────────┬───────────┘ │
                     │                                       │             │
                     │                            ┌──────────▼───────────┐ │
                     │                            │   Hysteresis State   │ │
                     │                            │       Machine        │ │
                     │                            └──────────┬───────────┘ │
                     └───────────────────────────────────────┼─────────────┘
                                                             │
                                                             ▼
                                     ┌───────────────────────────────┐
                                     │    Fail-Closed Fusion Gate    │
                                     │  (DetectionSecurityStatus)    │
                                     └───────────────┬───────────────┘
                                                     │
                            ┌────────────────────────┴────────────────────────┐
                            ▼                                                 ▼
                 ┌────────────────────┐                            ┌────────────────────┐
                 │ LivenessVisualizer │                            │  Evidence Engine   │
                 │   (Status Cards)   │                            │ (Attendance Gating)│
                 └────────────────────┘                            └────────────────────┘
```

---

## 2. Threat Model & Spoof Mitigations

| Spoof Attack Type | Physical Artifacts & Behavioral Indicators | Temporal Countermeasure |
| :--- | :--- | :--- |
| **Printed Photograph (Static)** | Absolute zero pose variance ($\sigma_{\text{yaw}} \approx 0, \sigma_{\text{pitch}} \approx 0$), static bbox area. | Penalized by rigid pose dynamics check; flagged as `TEMPORAL_SPOOF` with reason `"Excessively rigid pose"`. |
| **Moving Photograph / Print on Stick** | Bounding box moves across camera plane, but yaw/pitch relative to camera do not exhibit natural independent micro-movements. | 2D planar motion without natural 3D angular shifts flagged as inconsistent motion dynamics. |
| **Electronic Screen Replay (Phone/Tablet)** | Frame rate artifacts, planar reflection, static boundary or uniform texture repetition over frames. | Passive score consistency failure combined with rigid pose detection. |
| **Passive Model Score Fluctuation** | Model confidence oscillation around 0.5 boundary due to camera noise or lighting jitter. | Temporal smoothing and requirement of $N$ consecutive evaluations above $0.65$ hysteresis threshold before transition to `TEMPORAL_LIVE`. |

---

## 3. Signal Extraction & Feature Computation

### 3.1 Bounding Box Motion Trajectory
Given bounding box sequence $\{B_t = (x_1, y_1, x_2, y_2)\}_{t=1}^N$ with centroids $C_t = \left(\frac{x_1 + x_2}{2}, \frac{y_1 + y_2}{2}\right)$:
* Centroid displacement: $\Delta d_t = \|C_t - C_{t-1}\|_2$
* Mean motion: $\bar{d} = \frac{1}{N-1}\sum_{t=2}^N \Delta d_t$
* Motion variance: $\sigma_d^2 = \frac{1}{N-1}\sum_{t=2}^N (\Delta d_t - \bar{d})^2$
* Area relative change: $\delta A_t = \frac{|A_t - A_{t-1}|}{A_{t-1}}$

### 3.2 3D Pose Dynamics
Given estimated head poses $\{(y_t, p_t, r_t)\}_{t=1}^N$ (yaw, pitch, roll in degrees):
* Standard deviation: $\sigma_{\text{yaw}}, \sigma_{\text{pitch}}, \sigma_{\text{roll}}$
* Angular velocity: $\omega_t = \frac{\sqrt{(y_t - y_{t-1})^2 + (p_t - p_{t-1})^2}}{\Delta t}$
* Natural human range: Genuine faces exhibit involuntary micro-tremors and natural breathing saccades ($0.5^\circ \le \sigma_{\text{yaw}} \le 25^\circ$). Excessively rigid faces ($\sigma_{\text{yaw}} < 0.2^\circ$) indicate fixed photographs.

### 3.3 Passive PAD Consistency
Given Phase 5 model scores $\{S_t\}_{t=1}^N \in [0, 1]$:
* Mean passive score: $\bar{S} = \frac{1}{N}\sum_{t=1}^N S_t$
* Variance: $\sigma_S^2 = \frac{1}{N}\sum_{t=1}^N (S_t - \bar{S})^2$
* Consistent Live Flag: $\bar{S} \ge \tau_{\text{live}} \land \forall t: S_t \ge 0.50$
* Consistent Spoof Flag: $\bar{S} \le \tau_{\text{spoof}} \land \forall t: S_t < 0.50$

---

## 4. Hysteresis State Machine

To prevent rapid oscillation around decision thresholds, Phase 6 incorporates a formal finite state machine with directional hysteresis:

```mermaid
stateDiagram-v2
    [*] --> PENDING
    PENDING --> COLLECTING: First observation added
    COLLECTING --> INSUFFICIENT_HISTORY: Window duration or count < min_observations
    COLLECTING --> EVALUATING: count >= min_observations & duration >= min_duration
    EVALUATING --> TEMPORAL_LIVE: score >= 0.65 for N consecutive evaluations
    EVALUATING --> TEMPORAL_SPOOF: score <= 0.35 OR rigid pose spoof condition
    EVALUATING --> PAD_CONFLICT: Passive PAD = BONA_FIDE but Temporal = SPOOF (or vice-versa)
    EVALUATING --> UNCERTAIN: 0.35 < score < 0.65
    TEMPORAL_LIVE --> EVALUATING: score drops below 0.50
    TEMPORAL_LIVE --> PENDING: Track expired (TTL) or marked UNSTABLE
    TEMPORAL_SPOOF --> PENDING: Track expired (TTL)
    UNCERTAIN --> EVALUATING: New observations arrive
```

### Security Invariants
1. **Strict Fail-Closed Fusion**:
   * If Phase 5 decision is `PRESENTATION_ATTACK` $\implies$ Overall status is `NOT_LIVE` regardless of temporal history.
   * If Phase 6 temporal state is `TEMPORAL_SPOOF` $\implies$ Overall status is `NOT_LIVE` (overrides single-frame `BONA_FIDE`).
   * A face is marked `LIVE` **if and only if** Phase 5 is `BONA_FIDE` **AND** Phase 6 is `TEMPORAL_LIVE`.
   * While collecting or pending, the security state remains `PAD_PENDING` (never defaulting to `LIVE`).
2. **Quality Gating**:
   * Frames with `FaceQuality.is_usable == False` are logged but cannot advance the live state counter.
3. **Multi-Track Isolation**:
   * Deques and state machines are keyed strictly by `TrackId`. No cross-track leakage or shared temporal state.

---

## 5. Configuration Reference

```yaml
liveness:
  temporal:
    enabled: true
    window_duration_seconds: 3.0     # Rolling observation buffer duration
    min_observations: 10             # Minimum samples required before evaluation
    max_observations: 60             # Hard cap on buffer size per track
    sampling_interval_ms: 100.0      # Target sampling cadence
    consecutive_live_required: 3     # Evaluations required to confirm TEMPORAL_LIVE
    consecutive_spoof_required: 2    # Evaluations required to confirm TEMPORAL_SPOOF
    hysteresis_live_threshold: 0.65  # Upper threshold for live transition
    hysteresis_spoof_threshold: 0.35 # Lower threshold for spoof transition
    weights:
      motion: 0.25                   # Centroid movement weight
      pose: 0.35                     # 3D angular dynamics weight
      pad_consistency: 0.40          # Phase 5 score trajectory weight
```

---

## 6. Real-Time Visualization

The `LivenessVisualizer` renders an augmented diagnostic card on the video stream:

```
┌──────────────────────────────┐
│ ID: 1       LIVE             │  <- DetectionSecurityStatus (LIVE / NOT_LIVE / PAD_PENDING)
│ Live: 0.88  Spoof: 0.12     │  <- Calibrated Phase 5 PAD scores
│ Temp: TEMPORAL_LIVE (0.85)   │  <- Phase 6 Temporal State & Score
│ Obs: 15 / 3.0s (10.2 fps)    │  <- Temporal buffer health & effective cadence
│ Motion: 3.2px  Pose: 1.8°    │  <- Trajectory dynamics indicators
└──────────────────────────────┘
```
