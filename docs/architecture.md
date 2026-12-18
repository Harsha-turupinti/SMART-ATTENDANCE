# Architecture Overview

For the complete master architecture, technology decisions, phase roadmap, ADRs,
and detailed subsystem designs, see the implementation plan artifact.

## Quick Reference

### Provider Interfaces → `app/core/interfaces.py`

| Interface | Purpose | Phase |
|-----------|---------|-------|
| `CameraProvider` | Camera abstraction (USB/IP/RTSP) | 1 |
| `PersonDetector` | Detect persons in frames | 2 |
| `Tracker` | Multi-person tracking | 3 |
| `FaceDetector` | Detect faces in person regions | 4 |
| `FaceQualityAnalyzer` | Assess face quality | 4 |
| `LivenessSignalProvider` | Single liveness signal | 5-7 |
| `LivenessProvider` | Aggregated liveness decision | 5-7 |
| `RecognitionProvider` | Face recognition | 8 |
| `EvidenceEngine` | Fuse evidence sources | 9 |
| `AttendanceEngine` | Make attendance decisions | 10 |
| `VisualizationProvider` | Display / overlay | 1+ |

### Data Contracts → `app/core/contracts.py`

| Contract | Flow Position |
|----------|---------------|
| `Frame` | Camera output |
| `PersonDetection` | Detector output |
| `Track` | Tracker output |
| `FaceDetection` | Face detector output |
| `FaceQuality` | Quality analyzer output |
| `LivenessSignal` | Single liveness signal |
| `LivenessResult` | Aggregated liveness |
| `RecognitionResult` | Recognition output |
| `Evidence` | Fused evidence |
| `AttendanceEvent` | Final attendance decision |

### State Machine → `app/core/state.py`

17 states, from `NEW` through `ATTENDANCE_MARKED`, with explicit transition table.

### Configuration → `app/config/schema.py`

Pydantic-validated YAML configuration with environment overlays.

### Provider Registry → `app/factory/registry.py`

Generic `(category, name) → class` mapping. Adding a new provider =
register class + update config. Zero pipeline changes.

---

## Phase 1: High-Performance Camera Engine

```
Camera Device (Webcam / File / RTSP)
         ↓
  AsyncCaptureWorker (Dedicated capture thread)
         ↓
  LatestFrameBuffer (Size 1, atomic overwrite)
         ↓
  Downstream Consumer (Pipeline / Preview)
```

### Key Architectural Characteristics
1. **Zero Latency Accumulation**: Because computer vision pipelines may run at variable inference speeds (10–30 FPS), a standard unbounded FIFO queue accumulates stale frames, causing the display or AI to lag seconds behind reality. The `LatestFrameBuffer` holds strictly 1 frame. If processing takes 100ms, intervening frames are overwritten and recorded as `dropped_frames`. Latency from physical capture to processing is strictly bounded (<30ms).
2. **Hardware Independence**: Downstream components consume strongly-typed `Frame(image, timestamp, sequence_number, source_id, ...)`. Swapping from laptop webcam to an enterprise classroom RTSP stream requires only updating `configs/default.yaml` (`camera.provider: "rtsp"`).
3. **Multi-Camera Readiness**: Every `Frame` carries a `source_id`, allowing future multi-camera orchestration without modifying data contracts.
4. **Camera Lifecycle Management**: Managed via `CameraHealthTracker` with formal states:
   `INITIALIZING` → `CONNECTING` → `CONNECTED` → `STREAMING` → `DISCONNECTED` → `RECONNECTING` → `FAILED` → `STOPPED`.

---

## Phase 2: Real-Time Multi-Person Detection Engine

```
LatestFrameBuffer (Phase 1)
         ↓
  DetectionWorker (Dedicated inference thread)
         ↓
  YoloPersonDetector (YOLOv8n / YOLO11n)
         ↓
  LatestDetectionBuffer (Size 1, atomic overwrite)
         ↓
  Downstream Consumer (Phase 3 Tracker)
```

### Key Architectural Characteristics
1. **Asynchronous Non-Blocking Detection**: `DetectionWorker` daemon thread decouples inference from capture.
2. **Strict Phase Boundary**: Produces pure detections (`PersonDetection` with `bbox`, `confidence`, `class_id=0`) — no tracking IDs or persistent state.
3. **DetectionResult Lineage**: Carries `frame_id`, `timestamp`, `source_id` from originating `Frame`.
4. **Coordinate Safety**: Clamps coordinates to frame bounds and skips degenerate boxes.

---

## Phase 3: Multi-Object Person Tracking Engine

```
LatestDetectionBuffer (Phase 2)
         ↓
  TrackerWorker (Dedicated tracking thread)
         ↓
  ByteTrackTracker / BoTSortTracker
         ↓
  LatestTrackingBuffer (Size 1, atomic overwrite)
         ↓
  Downstream Consumer (Phase 4 Face Detection)
```

### Key Architectural Characteristics
1. **Two-Stage Association**: ByteTrack matching: high-confidence detections first, then low-confidence detections with remaining tracks to recover partially occluded individuals without ID switching.
2. **8-State Kalman Filter**: Continuous bounding box trajectory modeling `[cx, cy, a, h, vx, vy, va, vh]^T`.
3. **4-State Track Lifecycle**: `TENTATIVE` → `CONFIRMED` → `LOST` → `REMOVED`.
4. **Strong Typing & Decoupling**: `TrackId != StudentId` strictly enforced. Tracking IDs are vision-system ephemeral tokens scoped to camera source and session.
5. **Real-Time Buffer & Worker**: `LatestTrackingBuffer` (size 1) ensures real-time latency across asynchronous pipelines.

---

## Phase 4: Production-Grade Face Detection & Quality Engine

```
LatestTrackingBuffer (Phase 3) + LatestFrameBuffer (Phase 1)
         ↓
  FaceProcessingScheduler (Adaptive cadence: 2 frames vs 15 frames)
         ↓
  ROI Extraction & Un-mapping (Upper 65% crop with padding)
         ↓
  ScrfdFaceDetector (InsightFace ONNX) / YunetFaceDetector (OpenCV FaceDetectorYN)
         ↓
  5-Point Landmark Localization (eyes, nose, mouth)
         ↓
  Head Pose Estimator (SQPNP solvePnP + in-plane geometric roll)
         ↓
  DefaultFaceQualityAnalyzer (7 dimensions + hard gating)
         ↓
  TrackFaceCache (Bounded cache: top 15 usable observations/track)
         ↓
  LatestFaceBuffer (Size 1, atomic overwrite)
         ↓
  Downstream Consumers (Phase 5 Liveness / Phase 6 Recognition)
```

### Key Architectural Characteristics
1. **Targeted ROI Detection with Full-Frame Fallback**: Instead of scanning entire 1080p frames, detection is targeted at upper-body crops of tracked individuals, reducing search area by 85–90% and inherently linking faces to `TrackId`.
2. **Dual Model Strategy & Licensing Compliance**: Primary SCRFD (`buffalo_sc` ONNX) provides superior sensitivity on small/distant faces (non-commercial research weights). Permissive YuNet (`cv2.FaceDetectorYN`) provides zero-dependency Apache 2.0 commercial readiness.
3. **Robust 5-Point Head Pose Estimation**: In-plane roll is derived from the eye baseline ($\arctan2(\Delta y, \Delta x)$) for 100% stability; pitch and yaw are solved via SQPNP against an anthropometric 3D canonical face model.
4. **7-Dimension Quality Assessment with Hard Gating**: Assesses size, Laplacian sharpness, YUV illumination/symmetry, Euler pose angles, occlusion heuristics, landmark plausibility, and confidence. Rejects unusable faces (`is_usable=False`) to protect downstream recognition models.
5. **Adaptive Cadence Scheduling**: Bounded `TrackFaceCache` stores top 15 observations per track; `FaceProcessingScheduler` throttles confirmed tracks with sufficient usable evidence to preserve CPU/GPU headroom in 30+ student classrooms.
