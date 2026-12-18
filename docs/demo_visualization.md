# Demo Visualization — Architecture & Reference

Smart Attendance System — Classroom Demo UI Documentation

---

## Overview

The `app/visualization/` package provides a polished, professor-ready classroom
camera interface on top of the existing Phases 0–9 AI pipeline.  It introduces
**two visualization modes** — Demo and Debug — that share the same underlying
AI results without duplicating any decision logic.

---

## Architecture

```
Pipeline.run_cycle()
        │
        ▼
  PipelineResult
  ┌─────────────────────────────────────┐
  │ tracks, faces, qualities            │
  │ security_statuses (already resolved)│
  │ liveness_results, temporal_obs      │
  │ recognition_results, evidences      │
  │ attendance_events                   │
  └─────────────────────────────────────┘
        │
        ▼
  PipelineResultAdapter.build_overlays()
        │  (ONLY AI→UI translation layer)
        ▼
  list[StudentOverlay] + ClassSummary
        │
        ▼
  LabelPlacementEngine.assign()
        │  (collision-aware positioning)
        ▼
  ClassroomDemoRenderer.render()
        │  (pure drawing — no AI logic)
        ├── draw_header()
        ├── person boxes + face boxes
        ├── student label cards (Demo)
        │   or debug panels (Debug)
        └── draw_summary()
```

The **adapter is the single gate**. All other rendering code is AI-agnostic.

---

## Demo Mode

Optimized for presenting to a professor in 3–5 seconds.

### Per-student overlay
```
┌────────────────────────┐
│ ● LIVE                 │  ← liveness status (colored dot)
│                        │
│     [ face box ]       │  ← inner face bounding box
│                        │
└────────────────────────┘
  Harsha Vardhan          ← student name (or "Unknown")
  ✓ PRESENT               ← attendance label (or "VERIFYING")
```

### Visual states

| State | Display | Color |
|---|---|---|
| Live face confirmed | `● LIVE` | Green |
| Spoof / not live | `● NOT LIVE` | Red |
| Awaiting PAD result | `◐ VERIFYING` | Amber |
| Identified student | Student name | White |
| Unknown person | `Unknown` | Gray |
| Attendance confirmed | `✓ PRESENT` | Green |
| Not yet in session | `VERIFYING` | Amber |
| Spoof blocked | `ATTENDANCE BLOCKED` | Red |
| Left classroom | `LEFT CLASS` | Gray |

### Liveness mapping (from `DetectionSecurityState`)

| `security_state` | Demo label |
|---|---|
| `LIVE` | `● LIVE` |
| `NOT_LIVE` | `● NOT LIVE` |
| `PAD_PENDING` | `◐ VERIFYING` |
| `UNCERTAIN` | `◐ VERIFYING` |
| `QUALITY_INSUFFICIENT` | `◐ VERIFYING` |
| `PAD_ERROR` | `◐ VERIFYING` |
| `NO_FACE` | *(no liveness label)* |

> [!IMPORTANT]
> The UI **never** converts `UNCERTAIN` or `QUALITY_INSUFFICIENT` to `NOT LIVE`.
> Those states map to `VERIFYING` — faithfully representing the underlying system.
> Only `NOT_LIVE` (confirmed spoof) triggers the `● NOT LIVE` label.

---

## Debug Mode

Exposes all AI sub-system states for development and troubleshooting.

Per-track debug panel shows (when available):
- Track ID, state, age, hits
- Face quality level, score, face size, blur state, exposure state
- Yaw / pitch
- Passive PAD: decision, live score, spoof score
- Temporal PAD: state, live/spoof scores, observation count, window duration
- Recognition: state, student ID, similarity, margin
- Evidence: overall state, attendance eligibility
- Security state, student attendance state

> [!NOTE]
> Debug Mode **never modifies AI decisions**. Changing mode does not affect
> liveness thresholds, recognition, evidence fusion, or attendance.

---

## Camera Rendering

- Source frame is **copied** before drawing — the original `Frame.image` is never modified.
- Camera aspect ratio is always preserved (cv2.imshow scales without stretching).
- The rendering pipeline does not introduce any queue — it processes the latest
  `PipelineResult` immediately.
- `ClassroomDemoRenderer.render()` returns the annotated BGR ndarray.
  The caller (`main.py`) passes it directly to `cv2.imshow()`.

---

## Overlay System

### Person boxes
Thin border with corner accent marks. Border color mirrors liveness state:
- Green → LIVE
- Red → NOT LIVE
- Amber → VERIFYING / PENDING
- Gray → No face detected

### Face boxes
Smaller inner box. Color matches person box liveness color.

### Label cards
Semi-transparent dark background card with liveness-colored border.
Placement controlled by `LabelPlacementEngine`.

---

## Student Label Placement

`LabelPlacementEngine` assigns non-overlapping label anchor positions.

**Algorithm:**
1. Try placing label **above** the person bounding box.
2. If that overlaps another student's face box → try **below**.
3. If still collides → try **left**.
4. If still collides → try **right**.
5. All positions are clamped to frame bounds.
6. If all positions collide, fall back to above (clamped) — labels are never suppressed.

**Collision checks:**
- Against all previously placed label rects (to prevent label-label overlap).
- Against all face bounding rects except the student's own face (to avoid covering faces).

---

## Liveness Visualization

The UI consumes `result.security_statuses` — a list of `DetectionSecurityStatus`
objects computed by `Pipeline._compute_security_status()`. This function already
integrates passive PAD (MiniFASNet) + temporal liveness into a single
`DetectionSecurityState` per track. The UI reads this state directly.

### Anti-flapping guarantee

Because liveness state is sourced from `DetectionSecurityState` (not raw PAD scores),
the temporal hysteresis built into the temporal liveness engine is automatically
preserved. The UI does not see raw scores per frame — it sees the state machine
output, which changes only when the underlying system's accumulated evidence crosses
a threshold.

---

## Attendance Visualization

Attendance labels are sourced from `attendance_engine.get_all_records()` keyed by
student ID (from `RecognitionResult.student_id`). The UI never independently
determines whether a student is present.

---

## One-Click Attendance

When the user presses `A`:
1. `attendance_engine.start_session()` is called → fresh session starts.
2. A `taking_attendance=True` flag is set with the current timestamp.
3. Each rendered frame, the elapsed time is computed and shown as a progress bar.
4. When `elapsed >= observation_seconds` (from config), the flag clears.
5. The attendance engine itself collects evidence during this window.

The UI **does not determine when attendance is complete** — it only shows progress.

---

## Continuous Mode

When `attendance.mode = continuous` (from config), the session remains active
indefinitely. The summary bar shows `Mode: CONTINUOUS`. Student states update
as they appear, disappear, and are re-verified by the pipeline.

---

## Multi-Student Behavior

- Each `PersonTrack` produces exactly one `StudentOverlay`.
- `StudentOverlay` objects are fully independent: Track A's liveness never writes to Track B's overlay.
- Identity association follows `track_id → student_id` from `RecognitionResult`.
- Attendance association follows `student_id → StudentAttendanceState` from session records.

---

## Error States

| Condition | Header | Label area |
|---|---|---|
| Camera disconnected | `CAMERA OFFLINE` (red dot) | Normal |
| No AI result for track | — | `◐ VERIFYING` shown |
| No recognition match | — | `Unknown` shown |
| No attendance session | — | No attendance label |

---

## Performance Considerations

- `render()` copies the frame once at the start — no additional copies per overlay.
- Label card backgrounds use `cv2.addWeighted` on a sub-image slice (avoids full frame overlay copies).
- `LabelPlacementEngine` uses O(n²) intersection checks — acceptable for ≤ 50 students.
- `PipelineResultAdapter` builds index dicts by `track_id` once per frame (O(n)).
- No per-frame object allocation for fonts or colors — constants are module-level.

---

## Controls

| Key | Action |
|---|---|
| `D` | Toggle Demo / Debug mode |
| `A` | Take Attendance (one-click) |
| `Q` / `ESC` | Quit |

---

## Running

```bash
# Demo Mode (default)
python main.py --preview

# Start directly in Debug Mode
python main.py --preview --debug-mode
```

---

## Architecture Boundaries

```
AI Pipeline (Phases 0–9)
        ↓  PipelineResult
PipelineResultAdapter     ← ONLY translation boundary
        ↓  list[StudentOverlay], ClassSummary
ClassroomDemoRenderer     ← Pure drawing
```

The visualization module can be replaced (web dashboard, mobile, etc.) by
implementing a new consumer of `PipelineResultAdapter.build_overlays()` without
touching any AI subsystem.
