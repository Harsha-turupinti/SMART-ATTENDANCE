# Phase 9 — Production-Grade Attendance Engine

## 1. Executive Summary

Phase 9 implements the **Production Attendance Engine** for the Smart Classroom Attendance System. Building on the biometric trust guarantees established in Phase 8 (Evidence Fusion), Phase 9 serves as the **stateful temporal policy layer** responsible for all real-time classroom attendance decisions.

A fundamental architectural principle governs Phase 9:
> **RECOGNIZED != ATTENDANCE**  
> Face detection, tracking, liveness verification, and identity recognition are necessary biometric inputs, but they **never directly mark attendance**. Attendance is an authoritative business decision governed by temporal policy, state machines, session boundaries, and fail-closed security controls.

```
┌────────────────────────────────────────────────────────────────────────┐
│ Phase 8: Evidence Fusion (Biometric Trust)                              │
│ Produces authoritative Evidence (attendance_eligible, overall_state)   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Phase 9: Production Attendance Engine (Policy & State)                 │
│                                                                        │
│   ┌───────────────────────────┐    ┌─────────────────────────────────┐ │
│   │ Student State Machine     │    │ AttendanceSession Container     │ │
│   │ - CANDIDATE -> VERIFYING  │    │ - Student-Centric Storage       │ │
│   │ - PRESENT                 │    │ - Duplicate Prevention          │ │
│   │ - TEMPORARILY_UNOBSERVED  │    │ - Track Re-identification       │ │
│   │ - LEFT                    │    │ - One-Click / Continuous Mode   │ │
│   └─────────────┬─────────────┘    └────────────────┬────────────────┘ │
│                 └───────────────────┬───────────────┘                  │
│                                     ▼                                  │
│                 ┌───────────────────────────────────────┐              │
│                 │ Canonical StudentSessionRecord        │              │
│                 │ Invariant: 1 Session + 1 Student      │              │
│                 │          = 1 Attendance Record        │              │
│                 └───────────────────┬───────────────────┘              │
└─────────────────────────────────────┼──────────────────────────────────┘
                                      ▼
                   ┌──────────────────────────────────────┐
                   │ AttendanceEvent & SessionSummary     │
                   │ Real-Time HUD Pills & Audit Trail    │
                   └──────────────────────────────────────┘
```

---

## 2. Core Architectural & Security Invariants

Phase 9 establishes and strictly enforces six core invariants:

| Invariant | Description | Enforcement Point |
|---|---|---|
| **`RECOGNIZED != ATTENDANCE`** | High biometric recognition similarity alone cannot mark a student `PRESENT`. Decisions require upstream Phase 8 certification (`attendance_eligible == True` and `IDENTITY_VERIFIED`). | `StudentAttendanceStateMachine.evaluate_evidence` |
| **Fail-Closed Presentation Attack Veto** | Any spoof detection (`SPOOF_BLOCKED`) immediately vetoes student state to `SPOOF_BLOCKED` and `REVIEW_REQUIRED`, overriding prior candidate or verifying progression without delay. | Security Gate 1 |
| **Look-Alike & Ambiguity Veto** | Ambiguous candidate detections (`AMBIGUOUS`) fail closed to prevent accidental attendance assignment between identical twins or look-alikes. | Security Gate 2 |
| **Visitor / Unknown Person Veto** | Unregistered faces or missing `student_id` are isolated to `UNKNOWN` state and cannot gain attendance. | Security Gate 3 |
| **Student-Centric Duplicate Prevention** | Visual `TrackId` is transient, but `StudentId` is canonical. Regardless of camera occlusions or re-identification track swaps, `1 Student + 1 Session = 1 Canonical Record`. | `AttendanceSession._student_records` & `record.associate_track` |
| **Evidence Staleness Floor** | Evidence timestamped older than `max_evidence_age_seconds` (default 5.0s) is discarded without triggering state changes. | `AttendancePolicy.is_evidence_stale` |

---

## 3. Deterministic State Machines

Phase 9 employs two deterministic finite state machines (FSM):

### 3.1 Student Attendance State Machine (`StudentAttendanceState`)

Manages individual student state progression throughout an attendance session:

```
                  [ SESSION_NOT_STARTED ]
                             │
                  [ STUDENT_OBSERVED ]
                             │
                             ▼
                     [ CANDIDATE ]
                             │ (valid obs >= 2)
                             ▼
                     [ VERIFYING ]
                             │ (obs >= min_obs & duration >= min_duration)
                             ▼
                      [ PRESENT ] ◄────────────────┐
                       │       ▲                   │
    (absence > grace)  │       │ (student returns) │ (late return)
                       ▼       │                   │
            [ TEMPORARILY_UNOBSERVED ]             │
                       │                           │
  (absence > timeout)  │                           │
                       ▼                           │
                    [ LEFT ] ──────────────────────┘
```

#### Security Veto Sink States
- `SPOOF_BLOCKED`: Triggered immediately if a presentation attack is detected.
- `AMBIGUOUS`: Triggered if gallery distance margin is too narrow.
- `UNKNOWN`: Assigned to non-enrolled visitors.
- `INSUFFICIENT_EVIDENCE`: Assigned if face quality or observation duration is below policy standards.
- `FINALIZED`: Terminal state reached when session closes.

### 3.2 Session Lifecycle State Machine (`AttendanceSessionState`)

Enforces valid transitions for attendance session containers:
- `IDLE` $\rightarrow$ `ACTIVE`
- `ACTIVE` $\rightleftharpoons$ `PAUSED`
- `ACTIVE` / `PAUSED` $\rightarrow$ `FINALIZING` $\rightarrow$ `FINALIZED`
- `FINALIZED` $\rightarrow$ `IDLE` (Reset)

---

## 4. Operational Modes

### 4.1 Mode A: One-Click (Quick) Attendance
Designed for rapid role-call at the beginning of class:
- **Observation Window**: Evaluates attendance over a fixed duration (default: 15 seconds).
- **Auto-Finalization**: Automatically finalizes when the window elapses (`is_one_click_expired`), locking attendance decisions.
- **Reporting**: Immediately emits an immutable `AttendanceSessionSummary` containing present, absent, and unobserved students.

### 4.2 Mode B: Continuous Automated Attendance
Designed for continuous, unobtrusive monitoring throughout an entire class period:
- **Late Arrivals**: Students arriving after session initialization are recognized, verified, and tagged with `LATE_ARRIVAL_RECORDED`.
- **Temporary Absence Grace**: Students momentarily occluded, standing, or turning away are protected from premature absence marks via `temporary_unobserved_grace_seconds` (default: 30s).
- **Confirmed Departures**: If a student is absent beyond `departure_timeout_seconds` (default: 120s), state transitions to `LEFT` (`AttendanceStatus.ABSENT`).
- **Return from Absence**: Students re-entering classroom transition smoothly back to `PRESENT`.

---

## 5. Asymmetric Temporal Dynamics & Hysteresis

Real classroom settings exhibit unpredictable movement, fleeting occlusions, and brief face turns. Phase 9 implements **asymmetric hysteresis** to eliminate state flapping:

1. **State Persistence**: Once a student achieves `PRESENT`, a single frame with poor lighting, blur, or temporary loss will **never** cause the student to drop to absent.
2. **Grace Window (`temporary_unobserved_grace_seconds = 30.0s`)**: State transitions to `TEMPORARILY_UNOBSERVED`, but attendance status remains `PRESENT`.
3. **Confirmed Departure (`departure_timeout_seconds = 120.0s`)**: Only after continuous absence exceeding 2 minutes is the student marked `LEFT`.
4. **Immediate Attack Revocation**: Presentation attack detections bypass all grace periods, triggering instantaneous transition to `SPOOF_BLOCKED`.

---

## 6. Pipeline Integration

Phase 9 integrates directly into `Pipeline.process_frame()`:
- **Step 5**: Phase 8 `TwoStageEvidenceFusionEngine.evaluate(...)` computes authoritative `Evidence`.
- **Step 6**: Phase 9 `ProductionAttendanceEngine.process_evidence(evidence)` processes biometric evidence, emitting `AttendanceEvent` on state changes.
- **Step 6.1**: Phase 9 `ProductionAttendanceEngine.tick(timestamp)` evaluates absence grace periods, departure timeouts, and one-click expirations.
- **Step 7**: `AttendanceVisualizer` renders color-coded HUD pills over face tracks (Green for PRESENT, Amber for UNOBSERVED, Red for SPOOF BLOCKED, Cyan for VERIFYING).

---

## 7. Configuration Reference (`AttendanceConfig`)

```yaml
attendance:
  provider: "production"
  mode: "continuous"            # quick | continuous | one_click
  policy_version: "1.0.0"
  engine_version: "1.0.0"

  quick:
    observation_window_seconds: 15.0
    auto_finalize: true

  continuous:
    check_interval_seconds: 30
    late_arrival_enabled: true
    departure_detection_enabled: true
    temporary_unobserved_grace_seconds: 30.0
    departure_timeout_seconds: 120.0
    re_verification_interval_seconds: 300

  verification:
    min_valid_observations: 3
    min_evidence_duration_seconds: 1.0
    min_identity_consistency: 0.75
    min_evidence_score: 0.70
    max_evidence_age_seconds: 5.0

  security:
    require_bona_fide: true
    require_temporal_live: true
    reject_on_spoof: true
    reject_on_ambiguity: true
    fail_closed: true
```

---

## 8. Benchmark & Performance Validation

Benchmarked on standard hardware using `scripts/benchmark_attendance.py`:

| Students | Evaluations | Mean Latency | Median Latency | P95 Latency | P99 Latency | Lifecycle Tick P99 | Throughput |
|---|---|---|---|---|---|---|---|
| **1 student** | 200 | **2.88 µs** | 2.90 µs | 3.30 µs | **4.10 µs** | 2.10 µs | 347,463 ops/sec |
| **10 students** | 2,000 | **3.36 µs** | 3.30 µs | 4.20 µs | **8.20 µs** | 13.60 µs | 297,305 ops/sec |
| **30 students** | 6,000 | **3.10 µs** | 3.10 µs | 4.20 µs | **6.50 µs** | 25.30 µs | 322,940 ops/sec |
| **50 students** | 10,000 | **3.14 µs** | 3.10 µs | 4.50 µs | **7.20 µs** | 32.40 µs | 318,530 ops/sec |

### Key Performance Findings:
- **Decision Latency**: Mean decision latency is **~3.1 µs**, with P99 latency at **7.20 µs** under maximum load (50 simultaneous students).
- **Latency Budget**: Outperforms the 0.5 ms (500 µs) real-time budget by **> 70x**.
- **Lifecycle Tick Overhead**: Evaluating absence timeouts across 50 students completes in **32.4 µs**.
- **Throughput**: Capable of processing over **318,000 attendance decisions per second**.
