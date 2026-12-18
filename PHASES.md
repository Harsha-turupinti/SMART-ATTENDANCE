# Smart Attendance System — Master Phase Documentation

This document provides a comprehensive, production-grade roadmap and specification for every phase of the **Smart Attendance System** (Phases 0 through 12).

---

## Roadmap Overview

```
Phase 0 ──▶ Phase 1 ──▶ Phase 2 ──▶ Phase 3 ──▶ Phase 4
Foundations  Camera       Person       Tracking     Face Detect
             Engine       Detect                    & Quality
                                                        │
                                                        ▼
Phase 8 ◀── Phase 7 ◀── Phase 6 ◀── Phase 5 ◀───────────┘
Face         Active       Temporal     Passive
Recognition  Challenge    PAD          PAD
     │
     ▼
Phase 9 ──▶ Phase 10 ──▶ Phase 11 ──▶ Phase 12
Evidence     Attendance   Security &   Optimization
Fusion       Engine       Hardening    & Multi-Camera
```

| Phase | Subsystem | Status | Key Technologies | Primary Deliverable |
|:---:|---|:---:|---|---|
| **0** | **Master Architecture & Foundation** | ✅ **COMPLETED** | Python 3.11+, Pydantic V2, PyYAML, pytest | Core interfaces, typed contracts, config manager, state machine, pipeline skeleton |
| **1** | **High-Performance Camera Engine** | ✅ **COMPLETED** | OpenCV, Threading, Condition Locks | Async capture, `LatestFrameBuffer` (size 1), webcam/file/RTSP providers, HUD preview, benchmarks |
| **2** | **Person Detection** | ✅ **COMPLETED** | Ultralytics YOLOv8n, Threading | `DetectionResult` contract, `YoloPersonDetector`, `DetectionWorker` (daemon thread), `LatestDetectionBuffer` (size 1), 95 tests |
| **3** | **Multi-Person Tracking** | ✅ **COMPLETED** | ByteTrack, Kalman Filtering, IoU Association | Persistent `track_id` assignment, occlusion handling, trajectory history |
| **4** | **Face Detection & Quality Assessment** | ✅ **COMPLETED** | SCRFD (InsightFace ONNX), Laplacian Sharpness | Face bounding boxes, 5-point landmarks, pose (yaw/pitch/roll), quality gating |
| **5** | **Passive Liveness / PAD** | ✅ **COMPLETED** | MiniFASNet V2, Texture Moiré Analysis | Single-frame print and screen replay attack detection |
| **6** | **Temporal Liveness Analysis** | ⏳ PLANNED | Optical Flow, Landmark Stability, Head Pose | Multi-frame temporal anti-spoofing, video replay detection, static photo rejection |
| **7** | **Active Challenge Liveness** | ⏳ PLANNED | Action / Pose Estimation | Interactive challenge-response (head turn, nod, smile) for ambiguous cases |
| **8** | **Face Recognition & Gallery Search** | ⏳ PLANNED | ArcFace (InsightFace buffalo_l), Cosine Similarity | 512-d embeddings, student gallery search, top-1 similarity, margin validation |
| **9** | **Multi-Signal Evidence Fusion** | ⏳ PLANNED | Weighted Evidential Reasoning | Fuses identity, liveness, quality, and tracking into unified `Evidence` contract |
| **10** | **Attendance Decision Engine** | ⏳ PLANNED | Event-Driven State Machine | Quick and Continuous attendance modes, session summaries, anomaly detection |
| **11** | **Security Hardening & Evaluation** | ⏳ PLANNED | ISO/IEC 30107 PAD Testing, APCER / BPCER | Attack dataset benchmarks, security threshold calibration, audit logging |
| **12** | **Production Optimization & Deployment** | ⏳ PLANNED | TensorRT, INT8 Quantization, Multi-Camera RTSP | GPU throughput acceleration, containerization, enterprise classroom scaling |

---

## Detailed Phase Specifications

---

### Phase 0: Master Architecture & Foundation
* **Status**: ✅ **COMPLETED**
* **Primary Goal**: Establish the architectural framework, design principles, provider abstraction patterns, typed data contracts, configuration validation, logging, and pipeline skeleton.
* **Key Architecture & Technology**:
  - **Provider Pattern**: Every subsystem defined as an abstract interface (`CameraProvider`, `PersonDetector`, `Tracker`, `FaceDetector`, etc.) in `app/core/interfaces.py`.
  - **Data Contracts**: Strongly-typed immutable Pydantic V2 models (`Frame`, `PersonDetection`, `Track`, `FaceDetection`, `Evidence`, `AttendanceEvent`, etc.) in `app/core/contracts.py`.
  - **Separation of Domains**: Vision `TrackId` strictly separated from Student `StudentId`.
  - **Person State Machine**: 17 explicit states in `app/core/state.py` preventing illegal state transitions.
  - **Configuration**: Pydantic-validated YAML system with environment overlays (`AppConfig`).
  - **Provider Registry**: Generic `(category, name) → class` factory mapping in `app/factory/registry.py`.
* **Tests**: 116 unit and integration tests passing.
* **Artifacts Created**:
  - `app/core/`, `app/config/`, `app/factory/`, `app/monitoring/`, `app/pipeline/`, `mocks/`

---

### Phase 1: High-Performance Camera Engine
* **Status**: ✅ **COMPLETED**
* **Primary Goal**: Build a production-grade, low-latency, hardware-independent camera engine that decouples continuous high-speed image acquisition from downstream AI inference.
* **Key Architecture & Technology**:
  - **Dedicated Capture Thread (`AsyncCaptureWorker`)**: Continuously acquires frames at hardware rate without being blocked by future AI models.
  - **Latest-Frame Buffer (`LatestFrameBuffer`)**: Bounded single-slot buffer (capacity 1). Automatically overwrites stale unconsumed frames. Guarantees **zero latency accumulation** (< 30ms latency even under slow processing).
  - **Hardware Independence**: Downstream components consume generic `Frame` models with `source_id`. Supports switching from USB webcam to classroom IP camera (RTSP) purely via YAML config without modifying AI code.
  - **Providers**:
    - `WebcamCameraProvider`: OpenCV VideoCapture with DirectShow/MSMF/V4L2 backend selection and driver queue minimization (`CAP_PROP_BUFFERSIZE = 1`).
    - `VideoFileCameraProvider`: Video replay with real-time frame pacing, looping, and synthetic test video generation for reproducible testing.
    - `RTSPCameraProvider`: Architectural extension point for classroom IP/CCTV cameras with TCP transport and reconnection policies.
  - **Camera Health State Machine**: `INITIALIZING` → `CONNECTING` → `CONNECTED` → `STREAMING` → `DISCONNECTED` → `RECONNECTING` → `FAILED` → `STOPPED`.
  - **Metrics & HUD Preview**: Real-time tracking of Capture FPS, Consumer FPS, Display FPS, Frame Age, Dropped Frames, Interval Jitter. Modular preview window with semi-transparent HUD overlay.
  - **Benchmark CLI**: `scripts/benchmark_camera.py` for automated performance verification.
* **Tests**: 147 total unit and integration tests passing (31 new Phase 1 tests).

---

### Phase 2: Person Detection
* **Status**: ✅ **COMPLETED**
* **Primary Goal**: Real-time person detection in camera frames using a dedicated background thread, producing typed `DetectionResult` contracts for Phase 3 (ByteTrack tracker).
* **Model Selection — YOLOv8n (Ultralytics)**:
  - Evaluated candidates: YOLOv8n/s, YOLO11n/s, YOLOv5n, RT-DETR, MobileNet-SSD.
  - **Selected YOLOv8n** for best accuracy/latency tradeoff on CPU inference (~20ms, 6.2MB).
  - Any Ultralytics YOLO model is a one-line config swap: `detection.model: "yolov8s.pt"`.
  - ONNX/TensorRT export path ready for Phase 12 GPU optimization.
* **Key Architecture & Technology**:
  - **Threading**: `DetectionWorker` runs in a dedicated daemon thread. Camera thread is **never blocked by inference**.
  - **Buffer**: `LatestDetectionBuffer` (size 1) mirrors Phase 1's `LatestFrameBuffer` pattern — frames are **dropped, not queued**, when detector is slower than camera.
  - **Contract**: `DetectionResult(frame_id, timestamp, source_id, detections, inference_ms, frame_width, frame_height, model_name)` — metadata propagated exactly from input `Frame` so Phase 3 can correlate without holding image references.
  - **Strict Phase Boundary**: No tracking IDs. No persistent state. Each `PersonDetection` contains only `bbox`, `confidence`, and `class_id=0`.
  - **Class Filtering**: Double-filtered for COCO class 0 (person) only, with coordinate clamping to frame bounds and degenerate-box rejection.
  - **Warmup**: Configurable `warmup_frames` dummy inferences on `initialize()` to trigger JIT compilation before live use.
* **Input / Output**:
  - *Input*: `Frame` (from `LatestFrameBuffer`, Phase 1)
  - *Output*: `DetectionResult` → `LatestDetectionBuffer` → Phase 3 Tracker
* **Configuration** (`DetectionConfig`):
  - `model: "yolov8n.pt"` (any Ultralytics model)
  - `confidence_threshold: 0.5`, `iou_threshold: 0.45`
  - `input_size: 640`, `max_detections: 100`, `warmup_frames: 2`
  - `device: "auto"` (CPU fallback; CUDA if available)
* **New Files**:
  - `app/detection/__init__.py` — Package init + provider registration
  - `app/detection/yolo_detector.py` — `YoloPersonDetector(PersonDetector)`
  - `app/detection/worker.py` — `DetectionWorker` (daemon thread)
  - `app/detection/buffer.py` — `LatestDetectionBuffer`
  - `app/detection/metrics.py` — `DetectionMetricsTracker` + `DetectionMetrics`
  - `app/core/contracts.py` — Added `DetectionResult`
* **Tests**: **95 new tests** — all passing (147 Phase 0/1 + 95 Phase 2 = **242 total**).
  - `tests/unit/test_detection_result.py` — Contract + BoundingBox + PersonDetection
  - `tests/unit/test_detection_config.py` — Config schema validation
  - `tests/unit/test_yolo_detector.py` — YOLO lifecycle, parsing, clamping, class filtering (mocked ultralytics)
  - `tests/unit/test_detection_buffer.py` — Thread safety, overwrite, close/wake
  - `tests/unit/test_detection_worker.py` — Lifecycle, exception handling, frame processing
  - `tests/integration/test_detection_engine.py` — End-to-end pipeline, metadata propagation, non-blocking camera

---


### Phase 3: Multi-Person Tracking
* **Status**: ✅ COMPLETED
* **Primary Goal**: Associate person detections across successive frames and assign persistent, unique vision `TrackId`s.
* **Key Architecture & Technology**:
  - **Algorithm**: ByteTrack (native pure Python + scipy Hungarian algorithm) as default, BoT-SORT as configurable alternative.
  - **Core Mechanism**: Two-stage association matching high-confidence detections first, then low-confidence detections against remaining tracks to recover partially occluded individuals.
  - **State Estimation**: 8-dimensional Kalman filter (`KalmanBoxTracker`) modeling `[cx, cy, a, h, vx, vy, va, vh]^T` with height-adaptive process/measurement covariance.
  - **Track Lifecycle**: 4 distinct states:
    - `TENTATIVE`: Initial detection, unconfirmed until `min_hits` consecutive frames.
    - `CONFIRMED`: Active, reliable person track.
    - `LOST`: Coasts on Kalman predictions for up to `max_lost_frames` when occluded or missed.
    - `REMOVED`: Expired past `max_lost_frames`, purged from tracker state.
  - **Threading & Buffer**: Dedicated `TrackerWorker` daemon thread consuming `LatestDetectionBuffer` and publishing to `LatestTrackingBuffer` (single-slot, non-blocking real-time buffer).
  - **Lineage & Metadata**: Output `TrackingResult` preserves `frame_id`, `timestamp`, and `source_id` from originating `DetectionResult` and `Frame`.
  - **Strict Type Safety**: `TrackId` (`NewType("TrackId", int)`) is purely a vision trajectory identifier, strictly decoupled from `StudentId`.
  - **Visualization**: `TrackingVisualizer` providing state-colored bounding boxes, Track ID labels, observation flags (`DET` vs `PRED`), and tracking HUD.
* **Input / Output**:
  - *Input*: `list[PersonDetection]` from `LatestDetectionBuffer` + originating `Frame`
  - *Output*: `TrackingResult` → `LatestTrackingBuffer` (size 1) → Phase 4 Face Detection
* **Configuration** (`TrackingConfig`):
  - `provider: "bytetrack"` (or `"botsort"`)
  - `high_thresh: 0.5`, `low_thresh: 0.1`, `new_track_thresh: 0.6`
  - `iou_threshold: 0.3`, `second_iou_threshold: 0.5`
  - `min_hits: 3`, `max_lost_frames: 30`, `max_tracks: 200`, `history_size: 30`
  - `gmc_enabled: false`, `reid_enabled: false`
* **New Files**:
  - `app/tracking/__init__.py` — Package init + provider registration
  - `app/tracking/kalman.py` — `KalmanBoxTracker` (8-state formulation)
  - `app/tracking/track.py` — `TrackInternal` mutable lifecycle state
  - `app/tracking/matching.py` — Vectorized IoU + Hungarian linear assignment
  - `app/tracking/bytetrack.py` — `ByteTrackTracker(Tracker)`
  - `app/tracking/botsort.py` — `BoTSortTracker(Tracker)`
  - `app/tracking/buffer.py` — `LatestTrackingBuffer`
  - `app/tracking/worker.py` — `TrackerWorker` (daemon thread)
  - `app/tracking/metrics.py` — `TrackingMetricsTracker` + `TrackingMetrics`
  - `app/tracking/visualization.py` — `TrackingVisualizer`
  - `docs/adr/ADR-003-tracker-selection.md` — Architectural decision record
* **Tests**:
  - `tests/unit/test_tracking_types.py` — `TrackState`, `ObservationType` enums
  - `tests/unit/test_tracking_config.py` — `TrackingConfig` validation, aliases
  - `tests/unit/test_person_track.py` — `PersonTrack`, `TrackingResult`, `TrackObservation` contracts
  - `tests/unit/test_kalman.py` — Kalman filter predict, update, velocity, numerical stability
  - `tests/unit/test_track_internal.py` — Lifecycle transitions, history bounds, recovery
  - `tests/unit/test_matching.py` — Pairwise IoU batching and Hungarian matching
  - `tests/unit/test_bytetrack.py` — ByteTrack two-stage association, occlusion recovery
  - `tests/unit/test_botsort.py` — BoT-SORT alternative provider
  - `tests/unit/test_tracking_buffer.py` — Single-slot buffer, thread safety, close/wake
  - `tests/unit/test_tracking_worker.py` — Background thread lifecycle and pipeline
  - `tests/unit/test_tracking_metrics.py` — Metrics tracking, throughput, latency
  - `tests/integration/test_tracking_engine.py` — Frame → DetectionWorker → TrackerWorker pipeline
  - `tests/integration/test_tracker_scenarios.py` — Classroom scenarios: multi-student desks, occlusion recovery, room exits

---

### Phase 4: Face Detection & Quality Assessment
* **Status**: ✅ COMPLETED
* **Primary Goal**: Detect faces within tracked person crops (ROI tracking) and evaluate 7-dimensional face suitability before invoking expensive recognition and liveness models.
* **Key Architecture & Technology**:
  - **Dual Detector Architecture**:
    - Primary: **SCRFD** (`buffalo_sc` / `det_500m.onnx` via InsightFace ONNX Runtime) for state-of-the-art small face localization.
    - Permissive: **YuNet** (`cv2.FaceDetectorYN`) for Apache 2.0 zero-dependency commercial deployments.
  - **ROI Extraction & Coordinate Un-mapping**:
    - Evaluates upper 65% of tracked person bounding boxes with horizontal and vertical padding.
    - Coordinate translation (`roi_to_frame_coords` and `landmarks_to_frame_coords`) maps bounding boxes and 5 landmarks back to full-frame space with boundary clamping.
    - Centroid and scale-aware candidate selection (`select_best_face_candidate`) eliminates background faces and shirt graphics.
  - **5-Point Landmark Localization**:
    - Localizes `left_eye`, `right_eye`, `nose`, `left_mouth`, and `right_mouth`.
  - **Head Pose Estimation**:
    - Evaluates pitch, yaw, and roll in degrees.
    - In-plane roll computed geometrically from eye baseline for 100% numerical stability.
    - Yaw and pitch solved via OpenCV SQPNP (`cv2.solvePnP`) using canonical anthropometric 3D face model with closed-form geometric fallback.
    - Classifies pose into `PoseState` (`FRONTAL`, `SLIGHTLY_ANGLED`, `ANGLED`, `EXTREME`).
  - **7-Dimension Face Quality Assessment**:
    - Evaluates: (1) Face Size / Resolution, (2) Laplacian Variance Sharpness, (3) YUV Luminance & Lateral Exposure Symmetry, (4) Head Pose Euler Angles, (5) Occlusion Heuristics, (6) Landmark Plausibility, (7) Detector Confidence.
    - Hard gating: Blurry, dark, overexposed, extreme-angled, or tiny (<48px) faces are flagged `is_usable=False`.
  - **Adaptive Cadence Scheduling & Bounded Cache**:
    - `TrackFaceCache` maintains top 15 usable observations per track.
    - `FaceProcessingScheduler` adaptively throttles established tracks with >= 5 usable observations to a periodic maintenance cadence (15 frames) while evaluating new tracks frequently (2 frames).
  - **Thread-Safe Decoupled Buffer & Worker**:
    - `FaceWorker` daemon consumes from `LatestTrackingBuffer` and `LatestFrameBuffer`, publishing typed `FaceAnalysisResult` to single-slot `LatestFaceBuffer`.
  - **Strict Scoping Principle**:
    - `TrackId != StudentId`: Vision tracking IDs remain completely decoupled from student records. No face recognition, embeddings, or attendance marking in Phase 4.
* **Deliverables**:
  - `app/face/roi.py` — ROI extraction, coordinate translation, candidate selection
  - `app/face/pose.py` — 5-point head pose estimation (solvePnP SQPNP + geometric)
  - `app/face/quality.py` — `DefaultFaceQualityAnalyzer` (7 dimensions, hard gating)
  - `app/face/scrfd_detector.py` — `ScrfdFaceDetector` ONNX backend
  - `app/face/yunet_detector.py` — `YunetFaceDetector` OpenCV backend
  - `app/face/scheduler.py` — `FaceProcessingScheduler` and `TrackFaceCache`
  - `app/face/buffer.py` — `LatestFaceBuffer` single-slot thread-safe buffer
  - `app/face/worker.py` — `FaceWorker` background daemon
  - `app/face/metrics.py` — `FaceMetricsTracker` real-time metrics accumulator
  - `app/face/visualization.py` — `FaceVisualizer` (boxes, landmarks, quality badges)
  - `docs/adr/ADR-004-face-detection-quality.md` — Architectural Decision Record
  - `tests/unit/test_face_types.py` — Type and enum tests
  - `tests/unit/test_face_contracts.py` — Data contract tests
  - `tests/unit/test_face_roi.py` — ROI and coordinate tests
  - `tests/unit/test_face_pose.py` — Head pose tests
  - `tests/unit/test_face_quality.py` — 7D quality analyzer tests
  - `tests/unit/test_face_scheduler.py` — Adaptive scheduling and cache tests
  - `tests/unit/test_face_buffer.py` — Buffer thread-safety and drop tests
  - `tests/unit/test_face_detector.py` — SCRFD and YuNet detector adapter tests
  - `tests/unit/test_face_metrics.py` — Metrics tracking tests
  - `tests/unit/test_face_worker.py` — Background worker execution tests
  - `tests/integration/test_face_engine.py` — End-to-end pipeline and stream tests

---

### Phase 5: Passive Liveness / Presentation Attack Detection (PAD)
* **Status**: ✅ **COMPLETED**
* **Primary Goal**: Detect physical presentation attacks (printed photos, phone/tablet screens, cut paper masks) on single static face crops with security-critical fail-closed guarantees.
* **Key Architecture & Technology**:
  - **Dual-Signal Fusion Architecture**:
    - **Signal A (Deep Learning PAD — MiniFASNet V2)**: Depthwise-separable CNN with Fourier Transform auxiliary loss, trained specifically for print and screen replay attacks. Consumes 2.7× scaled face crops (80×80 BGR) capturing essential peripheral spoof cues (screen bezels, paper borders, reflections). Produces 3-class softmax probabilities: `spoof_print`, `live`, `spoof_replay`.
    - **Signal B (Texture & Frequency PAD — Classical CV)**: Fast, zero-weight classical computer vision baseline combining:
      - **LBP (Local Binary Patterns)**: 8-neighbor uniform texture descriptor detecting printed halftone patterns and screen rasterization.
      - **FFT High-Frequency Ratio**: 2D Fast Fourier Transform with high-pass radius cutoff detecting high-frequency moiré patterns and screen refresh artifacts.
      - **Color Space Distribution**: YCrCb chroma standard deviation detecting synthetic gamut clipping common in digital displays.
  - **Fail-Closed Fusion & Security Invariants**:
    - **Hard Spoof Override**: If ANY provider detects an attack (`PadDecision.PRESENTATION_ATTACK` with score < threshold), the aggregated outcome is forced to `PRESENTATION_ATTACK` regardless of the other provider's confidence.
    - **Disagreement Guard**: If providers disagree (one LIVE, one SPOOF), aggregated decision degrades to `PRESENTATION_ATTACK` (never LIVE).
    - **Quality Pre-Gate**: Rejects un-usable face crops (`FaceQuality.is_usable is False`) with `PadDecision.INSUFFICIENT_QUALITY` before model inference.
    - **Error Fail-Closed**: Missing models, uninitialized weights, or inference exceptions fail closed to `PadDecision.UNCERTAIN` or `PROCESSING_ERROR` with score 0.0, never LIVE.
  - **PadDecision Semantic Mapping**:
    - `BONA_FIDE` → `LivenessState.LIVE`
    - `PRESENTATION_ATTACK` → `LivenessState.SPOOF`
    - `UNCERTAIN` → `LivenessState.UNCERTAIN`
    - `INSUFFICIENT_QUALITY` → `LivenessState.UNCERTAIN`
    - `PROCESSING_ERROR` → `LivenessState.ERROR`
  - **Visualization & Metrics**:
    - `LivenessVisualizer`: Real-time semi-transparent HUD badges (LIVE, SPOOF, UNCERTAIN) with confidence and attack type annotations.
    - `LivenessMetricsTracker`: Thread-safe running metrics (decision counts, attack rates, inference latency percentiles, error rates).
* **Deliverables**:
  - `app/liveness/__init__.py` — Package init and factory provider registration (`passive_pad`, `minifasnet`, `texture`)
  - `app/liveness/crop.py` — `extract_scaled_face_crop` (2.7× context) and `extract_face_region`
  - `app/liveness/minifasnet_provider.py` — `MiniFASNetPadProvider` ONNX inference engine
  - `app/liveness/texture_provider.py` — `TexturePadProvider` (LBP, FFT, Color analysis)
  - `app/liveness/aggregator.py` — `PassivePadAggregator` dual-signal fail-closed fusion
  - `app/liveness/metrics.py` — `LivenessMetricsTracker` and `LivenessMetrics`
  - `app/liveness/visualization.py` — `LivenessVisualizer` HUD overlay
  - `models/anti_spoof/README.md` — MiniFASNet V2 model provenance and instructions
  - `scripts/download_pad_model.py` — Automated ONNX model download utility
  - `docs/adr/ADR-005-passive-liveness-pad.md` — Architectural Decision Record
* **Tests**:
  - `tests/unit/test_pad_types.py` — Enum values, state mappings
  - `tests/unit/test_pad_crop.py` — Scaled cropping, bounds clamping, degenerate box handling
  - `tests/unit/test_minifasnet_provider.py` — Model lifecycle, fail-closed guards, softmax logic
  - `tests/unit/test_texture_provider.py` — LBP, FFT, color heuristics, provider lifecycle
  - `tests/unit/test_pad_aggregator.py` — Dual-signal fusion, security overrides, quality gating
  - `tests/unit/test_liveness_metrics.py` — Metrics tracking, attack counting, latency tracking
  - `tests/unit/test_liveness_visualization.py` — HUD rendering, badge formatting, edge cases
  - `tests/integration/test_pad_pipeline.py` — End-to-end Frame → Track → Face → PAD pipeline integration
* **Test Suite Status**: **420 total tests passing** across entire repository.

---

### Phase 6: Temporal Liveness Analysis
* **Status**: ⏳ PLANNED
* **Primary Goal**: Accumulate liveness evidence across consecutive frames to defeat sophisticated static photos, cut-out masks, and looping videos.
* **Key Architecture & Technology**:
  - **Micro-Motion Analysis**: Dense optical flow on facial regions measuring natural involuntary micro-movements.
  - **Landmark Dynamics**: 5-point landmark jitter and eye aspect ratio (EAR) analysis over time.
  - **Head Pose Dynamics**: Natural 3D head rotation consistency versus flat 2D plane motion.
  - **Contract**: Accepts temporal history buffer of face observations, produces aggregated `LivenessResult`.
  - **Fail-Safe Principle**: If temporal signals are contradictory or static, outcome degrades to `LivenessState.UNCERTAIN` or `SPOOF`, never `LIVE`.
  - **Integration Point**: Implements `TemporalPadProvider` and `LivenessEvidenceAggregator` in `app/liveness/temporal/`.

---

### Phase 7: Active Challenge-Response Liveness (Optional)
* **Status**: ⏳ PLANNED
* **Primary Goal**: Interactive challenge-response verification for high-security checkpoints or ambiguous passive liveness cases.
* **Key Architecture & Technology**:
  - **Challenge Generator**: Generates randomized instructions (e.g., "Turn head left", "Blink twice", "Tilt head up").
  - **Response Validator**: Monitors head pose and landmark sequences to verify prompt compliance within a strict timeout (e.g., 3.0s).
  - **Replay Resistance**: Random challenge sequencing makes pre-recorded video replays ineffective.
  - **Integration Point**: Implements `ActiveChallengeProvider` in `app/liveness/active/`.

---

### Phase 8: Face Recognition & Gallery Search
* **Status**: ⏳ PLANNED
* **Primary Goal**: Extract discriminative 512-dimensional face embeddings and match verified live faces against enrolled student identities.
* **Key Architecture & Technology**:
  - **Recognition Model**: ArcFace (ResNet50 / InsightFace `buffalo_l` ONNX).
  - **Gallery Storage**: Fast normalized cosine similarity search over enrolled student embeddings.
  - **Matching Criteria**:
    - Top-1 cosine similarity must exceed `similarity_threshold` (e.g. ≥ 0.45).
    - Top-1 to Top-2 difference must exceed `margin_threshold` (e.g. ≥ 0.10) to reject ambiguous identities.
  - **Contract**: Produces `RecognitionResult(student_id, similarity, margin, is_recognized)`.
  - **Security Constraint**: Recognition matches identity only; it never grants attendance without valid liveness evidence.
  - **Integration Point**: Implements `RecognitionProvider` in `app/recognition/`.

---

### Phase 9: Multi-Signal Evidence Fusion
* **Status**: ⏳ PLANNED
* **Primary Goal**: Combine independent evidence streams (identity match, passive liveness, temporal consistency, face quality, track stability) into a unified attendance evidence score.
* **Key Architecture & Technology**:
  - **Evidence Fusion Engine**: Weighted evidential reasoning combining:
    - Identity confidence score
    - Aggregated liveness score
    - Quality score
    - Track age and stability
    - Multi-frame observation count
  - **Decision Rules**:
    - A high recognition score alone **CANNOT** mark attendance if liveness is below threshold.
    - If spoof indicators are detected, evidence automatically flags `SPOOF_SUSPECTED`.
    - Produces `Evidence(overall_score, is_sufficient, reason)`.
  - **Integration Point**: Implements `EvidenceEngine` in `app/evidence/`.

---

### Phase 10: Attendance Decision Engine
* **Status**: ⏳ PLANNED
* **Primary Goal**: Translate fused evidence into final, auditable attendance records.
* **Key Architecture & Technology**:
  - **Operating Modes**:
    - **Quick Attendance Mode**: Fast session verification (e.g. 15–30 seconds at the start of class); marks student `PRESENT` once evidence confidence threshold is satisfied.
    - **Continuous Attendance Mode**: Monitors presence throughout the entire class session; detects late arrivals, departures, and seat changes.
  - **Contract**: Produces immutable `AttendanceEvent(student_id, status: AttendanceStatus, evidence, timestamp)`.
  - **Output Options**: JSON session reports, CSV export, web hook notifications.
  - **Integration Point**: Implements `AttendanceEngine` in `app/attendance/`.

---

### Phase 11: Security Hardening & Evaluation
* **Status**: ⏳ PLANNED
* **Primary Goal**: Systematically evaluate the complete system against standardized presentation attack datasets (print, replay, 3D mask) and harden vulnerabilities.
* **Key Architecture & Technology**:
  - **Metrics Standard**: ISO/IEC 30107-3 compliant metrics:
    - **APCER** (Attack Presentation Classification Error Rate — false acceptance of spoofs)
    - **BPCER** (Bona Fide Presentation Classification Error Rate — false rejection of live students)
    - **ACER** (Average Classification Error Rate)
  - **Adversarial Hardening**: Defenses against camera tampering, digital stream injection, and optical adversarial patches.
  - **Audit Logging**: Cryptographically verifiable attendance decision trails.

---

### Phase 12: Production Optimization & Multi-Camera Scaling
* **Status**: ⏳ PLANNED
* **Primary Goal**: Maximize GPU throughput, minimize latency, and scale to multiple concurrent classroom cameras.
* **Key Architecture & Technology**:
  - **Inference Optimization**: TensorRT compilation, FP16/INT8 post-training quantization, and ONNX Runtime session pooling.
  - **Multi-Camera Orchestration**: Multi-threaded camera manager ingesting multiple RTSP classroom streams (`classroom_front`, `classroom_rear`), aggregating student tracking across camera views.
  - **Containerization**: Docker and docker-compose deployment manifests with NVIDIA Container Toolkit support.

---

## Architectural Rules Across All Phases

1. **Provider Independence**: Downstream components never directly instantiate models or third-party libraries; they access them exclusively via `app.core.interfaces`.
2. **Typed Data Contracts**: All data transfer between components uses frozen Pydantic V2 models.
3. **Real-Time Freshness**: Processing pipelines never buffer frames in unbounded queues; camera capture continuously feeds the `LatestFrameBuffer`.
4. **Fail-Safe Security**: When uncertainty arises, the system transitions to `UNKNOWN` or `REVIEW_REQUIRED`. It **never defaults to PRESENT**.
5. **Separation of Concerns**: Computer vision track IDs (`TrackId`) and enrolled student IDs (`StudentId`) are distinct domains linked only by the `EvidenceEngine`.
