# ADR-003: Multi-Object Person Tracker Selection & Architecture

## Status
Accepted

## Context
Phase 3 of the Smart Attendance System introduces multi-object person tracking to maintain persistent `TrackId` identities across video frames for all people detected by Phase 2's YOLO detector.

Tracking is critical because:
1. Face detection, recognition, and liveness should not run unconstrained on every frame for every pixel; instead, they are scheduled per tracked person.
2. Temporal consistency (liveness analysis, cumulative observation fusion) requires linking observations over multiple frames.
3. In a classroom environment, the camera is stationary (fixed mount), and students sit at desks, occasionally move, or suffer brief partial occlusions from chairs, monitors, or walking individuals.

We evaluated several state-of-the-art MOT algorithms:
- **ByteTrack**: High+low confidence two-stage association with Kalman filter. Zero appearance features, high frame rate (~2–5ms CPU), excellent recovery of partially occluded boxes.
- **BoT-SORT**: Adds camera Global Motion Compensation (GMC) and optional appearance feature embeddings (ReID) to Kalman tracking.
- **OC-SORT / Deep OC-SORT**: Uses observation-centric momentum and visual appearance; higher computational complexity.

## Decisions

### 1. Primary Algorithm: Native ByteTrack
We selected ByteTrack as the default tracker (`tracking.provider: "bytetrack"`).
- **Classroom applicability**: Fixed cameras render GMC unnecessary.
- **Low-confidence association**: Desks and chairs frequently cause temporary occlusion, dropping detection confidence into the 0.1–0.5 range. ByteTrack's two-stage association recovers these detections without creating new tracks.
- **Zero extra heavy dependencies**: Pure Python + NumPy + SciPy linear sum assignment (Hungarian algorithm). No external heavy tracking packages.
- **Independence from YOLO**: Tracking consumes `PersonDetection` objects from Phase 2; we do NOT invoke `ultralytics.model.track()`, preserving modular decoupling.

### 2. Alternative Algorithm: BoT-SORT
We implemented `BoTSortTracker` (`tracking.provider: "botsort"`) adhering to the identical `Tracker` ABC. GMC and ReID features are disabled by default for fixed classroom cameras but can be configured if needed.

### 3. TrackId Scoping & Type Safety
- `TrackId` is strongly typed via `NewType("TrackId", int)` and is ephemeral.
- `TrackId != StudentId`: Vision tracking IDs are strictly separated from enrolled student identities.
- Track IDs are scoped per camera `source_id` and per session.

### 4. 4-State Track Lifecycle
Tracks follow a 4-state lifecycle:
- `TENTATIVE`: Newly detected person, must achieve `min_hits` before confirmation.
- `CONFIRMED`: Active, confirmed person track.
- `LOST`: Track without detection in the current frame, coasting on Kalman filter predictions up to `max_lost_frames`.
- `REMOVED`: Expired past `max_lost_frames`, purged from tracker memory.

### 5. Decoupled Asynchronous Thread Model
Tracking runs in its own background thread (`TrackerWorker`), consuming from `LatestDetectionBuffer` (Phase 2) and publishing to `LatestTrackingBuffer`. Frame dropping occurs atomically when tracking latency exceeds detection rate, maintaining real-time latency.

## Consequences
- Ultra-low latency tracking (~2–4ms per frame on CPU).
- Resilient to brief occlusions in seated classroom scenes.
- Clean contract boundary for Phase 4 (Face Detection) to consume `PersonTrack` objects.
