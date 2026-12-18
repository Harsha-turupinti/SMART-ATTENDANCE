# Phase 8 — Production-Grade Evidence Fusion Engine

## 1. Executive Summary

Phase 8 implements the **Two-Stage Evidence Fusion Engine** for the Smart Classroom Attendance System. This security-sensitive decision layer fuses independent multi-modal observations—Face Recognition (Phase 7), Passive Presentation Attack Detection (Phase 5), Temporal Liveness Dynamics (Phase 6), Face Quality (Phase 4), and Multi-Object Tracking (Phase 2)—into an authoritative, immutable evidence decision (`Evidence` / `EvidenceFusionResult`).

The core architecture follows a **fail-closed, zero-trust** design:
1. **Stage A — Hard Decision Safety Gates**: Non-negotiable security filters that immediately reject or veto decisions upon presentation attacks, cross-modal contradictions, staleness, unusable quality, or look-alike ambiguity before any score aggregation occurs.
2. **Stage B — Bounded Temporal Evidence Aggregation**: Consensus voting, non-linear geometric confidence calculation, independence-aware temporal downsampling, and asymmetric hysteresis across rolling observation windows.

```
Incoming Stream (Track, Face, Quality, PAD, Temporal, Recognition)
                          │
                          ▼
            ┌───────────────────────────┐
            │  Stage A: Safety Gates    │
            │  - Gate 1: Spoof Veto     │
            │  - Gate 2: Contradiction  │
            │  - Gate 3: Staleness/TTL  │
            │  - Gate 4: Quality Floor  │
            │  - Gate 5: Ambiguity Guard│
            │  - Gate 6: Unknown Guard  │
            └─────────────┬─────────────┘
                          │ Passed?
              ┌───────────┴───────────┐
           NO │                       │ YES
              ▼                       ▼
   ┌────────────────────┐   ┌──────────────────────────┐
   │ Fail-Closed Result │   │  Stage B: Aggregator     │
   │ attendance_eligible│   │  - Independence Sampling │
   │ = False            │   │  - Temporal Consensus    │
   │ (SPOOF / CONFLICT /│   │  - Geometric Confidence  │
   │  AMBIGUOUS / etc.) │   │  - Asymmetric Hysteresis │
   └────────────────────┘   └─────────────┬────────────┘
                                          │
                                          ▼
                               ┌──────────────────────┐
                               │ Final Evidence Result│
                               │ overall_state        │
                               │ attendance_eligible  │
                               └──────────────────────┘
```

---

## 2. Core Security Invariants

The Evidence Fusion Engine guarantees six formal security invariants:

| Invariant | Description | Enforcement Point |
|---|---|---|
| **Zero-Trust Presentation Attack Veto** | Any passive PAD or temporal spoof detection forces `overall_state = SPOOF_BLOCKED`, `attendance_eligible = False`, overriding 100% recognition similarity. | Stage A Gate 1 |
| **Cross-Modal Contradiction Fail-Closed** | Direct conflict (e.g., passive PAD bona fide vs. temporal spoof, or `PAD_CONFLICT`) immediately blocks eligibility with `overall_state = CONFLICT`. | Stage A Gate 2 |
| **Look-Alike / Ambiguity Separation** | Margin between top candidate and second candidate below threshold forces `overall_state = AMBIGUOUS`, `attendance_eligible = False`. | Stage A Gate 5 |
| **Single-Frame Insufficiency** | A single frame observation CANNOT confirm attendance eligibility. At least `min_observations` (default: 3) independent observations are required. | Stage B Aggregation |
| **Temporal Independence Monotonicity** | Video frames arriving within `min_observation_interval_seconds` (0.10s) update the latest observation rather than inflating independent observation count. | `TrackEvidenceHistory.add_snapshot` |
| **Geometric Confidence Collapse** | Multi-modal confidence is calculated via the geometric mean: $\sqrt[4]{S_{\text{sim}} \times S_{\text{liv}} \times S_{\text{qua}} \times S_{\text{con}}}$. If any critical dimension collapses toward 0, overall score collapses toward 0. | Stage B Confidence Model |

---

## 3. Decision States and Reason Codes

### Overall Decision States (`EvidenceOverallState`)

- `IDENTITY_VERIFIED`: Positively identified student + bona fide liveness + sufficient independent observations (`attendance_eligible = True`).
- `VERIFYING`: Candidate accumulating temporal consensus observations (`attendance_eligible = False`).
- `SPOOF_BLOCKED`: Single-frame presentation attack or temporal dynamics spoof vetoed (`attendance_eligible = False`).
- `CONFLICT`: Unreconciled contradictory evidence between modalities (`attendance_eligible = False`).
- `AMBIGUOUS`: Separation margin below threshold (look-alike guard triggered) (`attendance_eligible = False`).
- `UNKNOWN`: Live human detected whose face is not in the enrollment gallery (`attendance_eligible = False`).
- `INSUFFICIENT_EVIDENCE`: Frame count, quality, or staleness TTL threshold not met (`attendance_eligible = False`).
- `ERROR`: Exception or internal subsystem failure (`attendance_eligible = False`).

### Structured Reason Codes (`EvidenceReasonCode`)

Every decision includes machine-readable explanation codes, including:
- `EVIDENCE_VERIFIED`: Full multi-modal consensus achieved.
- `PAD_SPOOF_DETECTED`: Passive PAD detected paper print, screen replay, or 3D mask.
- `TEMPORAL_SPOOF_DETECTED`: Head motion, texture fluctuation, or landmark stability indicated an attack.
- `CONFLICTING_EVIDENCE`: Inconsistent signals across temporal or spatial modalities.
- `IDENTITY_AMBIGUOUS`: Look-alike or twin ambiguity detected.
- `IDENTITY_MARGIN_TOO_SMALL`: Gallery top-1 vs top-2 cosine distance difference below threshold.
- `IDENTITY_SWITCH_DETECTED`: Sudden change in candidate identity without consecutive contradiction confirmation.
- `QUALITY_INSUFFICIENT`: Blur, occlusion, extreme angle, or low resolution.
- `EVIDENCE_TOO_SPARSE`: Below rolling observation threshold.
- `STALE_RECOGNITION` / `STALE_LIVENESS`: Observation age exceeds staleness TTL.

---

## 4. Asymmetric Hysteresis Model

In real classroom video, student faces experience benign transient disturbances (a momentary blink, quick head turn, or motion blur):

- **Benign Degradation Hold**: Once a track achieves `IDENTITY_VERIFIED`, transient quality drops or temporary `COLLECTING` states preserve `IDENTITY_VERIFIED` for up to `identity_hysteresis_seconds` (3.0s), preventing UI flickering and state thrashing.
- **Immediate Spoof Revocation**: If an active spoof attack is detected during hysteresis, the hold is **bypassed immediately**, instantly revoking verification and transitioning to `SPOOF_BLOCKED`.
- **Identity Switch Protection**: If an incoming face on a verified track matches a different student ID, the switch is blocked until `contradiction_threshold` (3) consecutive mismatch frames confirm an intentional handover or re-tracking.

---

## 5. Configuration Reference

Configured under the `evidence:` key in `configs/default.yaml`:

```yaml
evidence:
  provider: "two_stage"

  # Modality requirements
  require_identity: true
  require_passive_pad: true
  require_temporal_liveness: true
  require_quality: true
  require_liveness: true

  # Safety gate policies (Stage A)
  reject_on_passive_spoof: true
  reject_on_temporal_spoof: true
  reject_on_identity_ambiguity: true
  reject_on_missing_critical_evidence: true

  # Thresholds
  min_observations: 3
  min_identity_observations: 3
  min_liveness_observations: 3
  confidence_threshold: 0.70
  identity_consistency_threshold: 0.75
  min_quality_score: 0.45

  # Temporal windows and staleness
  temporal_window_seconds: 10.0
  stale_evidence_ttl_seconds: 5.0
  min_observation_interval_seconds: 0.10
  max_observations_per_track: 60

  # Hysteresis & Identity switching
  identity_hysteresis_seconds: 3.0
  allow_reidentification_after_seconds: 5.0
  contradiction_threshold: 3

  # Version metadata
  policy_version: "1.0.0"
  fusion_version: "1.0.0"
```

---

## 6. Performance Benchmarks

Measured via `scripts/benchmark_evidence.py` on an Intel Core i5 processor:

| Component | Benchmark Metric | Result | Target SLA | Status |
|---|---|---|---|---|
| **Stage A Safety Gates** | Mean Evaluation Latency | **3.04 µs** (± 1.05 µs) | < 100 µs | **PASS** |
| **Stage A Safety Gates** | P95 Latency | **4.40 µs** | < 250 µs | **PASS** |
| **End-to-End Engine** | Per-Track Latency (1 Track) | **39.68 µs** | < 1,000 µs (1.0 ms) | **PASS** |
| **End-to-End Engine** | Per-Track Latency (10 Tracks) | **40.06 µs** | < 1,000 µs (1.0 ms) | **PASS** |
| **End-to-End Engine** | Per-Track Latency (30 Tracks) | **36.01 µs** | < 1,000 µs (1.0 ms) | **PASS** |
| **Frame Overhead** | 30 Concurrent Active Tracks | **1.08 ms** | < 10.0 ms | **PASS** |

The fusion layer executes in approximately **36–40 microseconds per person**, adding virtually zero computational overhead to the vision pipeline while maintaining complete security governance.

---

## 7. Automated Test Coverage

The test suite includes 31 dedicated tests for Phase 8 in addition to the 567 regression tests (total **598 tests passed**):

- `tests/unit/test_evidence_safety_gates.py`: Gate 1 Spoof Veto, Gate 2 Contradiction, Gate 3 Staleness TTL, Gate 4 Quality Floor, Gate 5 Ambiguity Guard, Gate 6 Unknown Rejection.
- `tests/unit/test_evidence_temporal_history.py`: Bounded buffer limits, independence downsampling, window eviction, identity voting distribution, switch blocking, dead-track pruning.
- `tests/unit/test_evidence_invariants.py`: Zero-trust spoof veto invariant, look-alike ambiguity invariant, single-frame insufficiency invariant, burst protection monotonicity, zero-input fail-closed.
- `tests/unit/test_evidence_engine.py`: Progression to verified, asymmetric hysteresis on benign drops, instantaneous revocation on spoof, sub-millisecond execution latency.
- `tests/unit/test_evidence_visualization.py`: HUD badge and metric pill rendering across all 8 evidence states.
- `tests/integration/test_evidence_pipeline.py`: Full multi-cycle pipeline runs with `TwoStageEvidenceFusionEngine` active.
