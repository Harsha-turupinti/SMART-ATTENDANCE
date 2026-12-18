# Smart Attendance System

**A production-oriented, anti-spoofing AI classroom attendance engine built in Python with modular real-time computer vision, spatiotemporal liveness verification, open-set face recognition, and fail-closed evidential attendance decisions.**

---

## Core Architectural & Security Axioms

Classroom biometric attendance requires strict separation between visual perception and authoritative attendance state:

```text
DETECTED ≠ TRACKED ≠ LIVE ≠ RECOGNIZED ≠ ATTENDANCE
                   TRACK_ID ≠ STUDENT_ID
```

* **Zero-Trust, Fail-Closed Security**: High facial similarity never grants attendance on its own. Every identity match is gated by face quality, passive presentation attack detection (PAD), spatiotemporal liveness, and ambiguity checks. Presentation attacks (`SPOOF_BLOCKED`) override any prior similarity score.
* **Domain Separation**: Vision tracking tokens (`TrackId`, ephemeral per camera session) are strictly decoupled from institutional student identities (`StudentId`). One student produces at most one canonical attendance record per session regardless of occlusions or track re-assignment.
* **Bounded Latest-Frame Architecture**: Single-slot overwrite buffers (`maxsize=1`) between camera capture, detection, tracking, and face processing prevent unbounded FIFO queues and eliminate latency accumulation.
* **Provider Abstraction & Typed Contracts**: All subsystems implement abstract interfaces (`app/core/interfaces.py`), exchange immutable Pydantic V2 contracts (`app/core/contracts.py`), and are wired through a generic provider registry (`app/factory/registry.py`).

---

## End-to-End Pipeline Architecture

```text
CameraProvider (Webcam / Video File / RTSP IP Camera)
    │  [AsyncCaptureWorker → LatestFrameBuffer (size=1)]
    ▼
PersonDetector (YOLOv8n PyTorch / ONNX)
    │  [DetectionWorker → LatestDetectionBuffer (size=1)]
    ▼
Tracker (ByteTrack / BoT-SORT, 8-state Kalman filter)
    │  [Persistent TrackId + Trajectory → LatestTrackingBuffer]
    ▼
FaceDetector + Quality (SCRFD / YuNet + 5-pt Pose & 7-dim Quality Gate)
    │  [FaceProcessingScheduler + Upper-Body ROI + TrackFaceCache]
    ▼
┌─────────────────────────────────┬──────────────────────────────────┐
│ Phase 5: Passive PAD            │ Phase 6: Temporal Liveness       │
│ MiniFASNet V2 ONNX +            │ Rolling track window: motion,    │
│ LBP / FFT Texture Analysis      │ 3D pose dynamics & PAD stability │
└────────────────┬────────────────┴─────────────────┬────────────────┘
                 └────────────────┬─────────────────┘
                                  ▼
Face Recognition (ArcFace 512-D + BLAS Cosine Gallery Search + Margin Gate)
                                  │
                                  ▼
Two-Stage Evidence Fusion (Stage A: 6 Fail-Closed Gates → Stage B: Consensus)
                                  │
                                  ▼
Production Attendance Engine (One-Click & Continuous State Machine)
                                  │
                                  ▼
Classroom Visualization (Demo / Debug UI + Collision-Aware Label Layout)
```

---

## Implemented Subsystems

| Stage / Phase | Subsystem | Key Implementations | Module |
|:---:|---|---|---|
| **0** | **Foundation & Contracts** | Provider interfaces, Pydantic V2 contracts, 17-state lifecycle, YAML config overlays, registry | `app/core/`, `app/config/`, `app/factory/`, `app/monitoring/` |
| **1** | **Camera Engine & RTSP** | Async capture worker, `LatestFrameBuffer`, Webcam, File, & hardened RTSP provider (TCP, timeouts, env credentials, URL password redaction) | `app/camera/` |
| **2** | **Person Detection** | `YoloPersonDetector` (Ultralytics), `OnnxYoloPersonDetector` fallback, `DetectionWorker`, coordinate clamping | `app/detection/` |
| **3** | **Multi-Object Tracking** | `ByteTrackTracker` (two-stage high/low IoU), `BoTSortTracker`, 8-state Kalman filter, `TENTATIVE → CONFIRMED → LOST → REMOVED` | `app/tracking/` |
| **4** | **Face Detection & Quality** | `ScrfdFaceDetector` (InsightFace ONNX), `YunetFaceDetector`, adaptive scheduler, SQPNP + eye-baseline head pose, 7-dimension quality gate | `app/face/` |
| **5** | **Passive Liveness (PAD)** | `MiniFASNetPadProvider` ONNX, `TexturePadProvider` (LBP + FFT moiré), `PassivePadAggregator` | `app/liveness/` |
| **6** | **Temporal Liveness** | `TemporalLivenessProvider`, rolling observation buffer, bbox motion + 3D pose dynamics + PAD consistency, hysteresis FSM | `app/temporal/` |
| **7** | **Face Recognition** | 5-point canonical affine alignment (`112x112`), `ArcFaceRecognitionProvider`, vectorized BLAS cosine search, open-set margin rejection, `TrackIdentityTracker` | `app/recognition/` |
| **8** | **Evidence Fusion** | `TwoStageEvidenceFusionEngine`: Stage A fail-closed safety gates (spoof, conflict, staleness, quality, ambiguity, unknown) + Stage B temporal consensus & geometric confidence | `app/evidence/` |
| **9** | **Attendance Engine** | `ProductionAttendanceEngine`, `StudentAttendanceStateMachine`, `AttendanceSession`, One-Click & Continuous modes, grace/departure hysteresis | `app/attendance/` |
| **UI** | **Classroom Visualization** | `PipelineResultAdapter`, `LabelPlacementEngine`, `ClassroomDemoRenderer` (Demo & Debug modes, `[D]` toggle, `[A]` attendance trigger) | `app/visualization/` |

> **Roadmap Remaining**: Active Challenge-Response liveness (`liveness.active_challenge` config stub present), formal ISO/IEC 30107 APCER/BPCER benchmark suite, and TensorRT / multi-camera deployment optimization. See [PHASES.md](PHASES.md) for the full technical roadmap.

---

## Project Structure

```text
Smart_Attendance/
├── app/
│   ├── attendance/         # Student & session FSM, policy, duplicate prevention, HUD pills
│   ├── camera/             # Webcam, VideoFile, RTSP providers, worker, LatestFrameBuffer, health, HUD
│   ├── config/             # Pydantic config schemas & YAML overlay manager
│   ├── core/               # Abstract provider interfaces, Pydantic data contracts, exceptions, states
│   ├── detection/          # YOLOv8 PyTorch & ONNX person detectors, DetectionWorker, buffer
│   ├── evidence/           # Two-stage fail-closed evidence fusion gates & temporal aggregator
│   ├── face/               # SCRFD & YuNet detectors, ROI mapping, 3D pose, quality gate, scheduler
│   ├── factory/            # Generic (category, name) provider registry
│   ├── liveness/           # MiniFASNet V2 ONNX, LBP/FFT texture PAD, multi-signal aggregator
│   ├── monitoring/         # Structured logging & pipeline latency metrics
│   ├── pipeline/           # End-to-end Pipeline orchestrator & PipelineResult
│   ├── recognition/        # 5-point alignment, ArcFace embeddings, IdentityStore, cosine matcher
│   ├── temporal/           # Spatiotemporal buffer, motion/pose/PAD feature extraction, hysteresis FSM
│   ├── tracking/           # ByteTrack, BoT-SORT, Kalman filter, matching, TrackerWorker
│   ├── utils/              # Time & synchronization utilities
│   └── visualization/      # Classroom Demo/Debug renderer, collision-aware label layout, summary bar
├── configs/
│   ├── default.yaml        # Full production-style baseline configuration
│   └── development.yaml    # Local development overrides (DEBUG logging, 640x480, CPU)
├── scripts/
│   ├── enroll_student.py           # Enroll/list/delete students via image files or live webcam
│   ├── download_pad_model.py       # Download MiniFASNet V2 ONNX weights into models/anti_spoof/
│   ├── test_recognition_on_image.py# Verify Stage 4+5+7 recognition & PAD on a single photo
│   ├── evaluate_pad.py             # Controlled PAD evaluation across genuine/print/screen/replay
│   ├── benchmark_camera.py         # Capture FPS, consumer rate, frame age & drop metrics
│   ├── benchmark_recognition.py    # Alignment, ArcFace batch inference & gallery cosine benchmarks
│   ├── benchmark_evidence.py       # Evidence fusion gate & track scaling benchmarks
│   └── benchmark_attendance.py     # Attendance decision latency & throughput under 1–50 tracks
├── docs/                   # Subsystem specs, ADRs, demo UI reference, classroom camera setup guide
├── mocks/                  # Deterministic mock providers for unit & integration testing
├── tests/
│   ├── unit/               # Unit tests across all modules (contracts, gates, FSMs, detectors, RTSP)
│   └── integration/        # End-to-end multi-stage pipeline & scenario tests
├── data/                   # Identity gallery JSON & test media
├── models/                 # Downloaded local AI model weights
├── main.py                 # Application entry point & CLI
├── pyproject.toml          # Project metadata & pytest configuration
└── requirements.txt        # Python dependencies
```

---

## Installation & Setup

### Prerequisites
* Python **3.11+** (tested on Python 3.11–3.14)
* `pip`

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Anti-Spoofing Model Weights (Phase 5)
YOLO (`yolov8n.pt`) and InsightFace SCRFD/ArcFace (`buffalo_sc`) weights download automatically on first run. To download the MiniFASNet V2 ONNX passive PAD weights into `models/anti_spoof/`:
```bash
python scripts/download_pad_model.py
```

### 3. Enroll Students into the Identity Gallery
Enrolled embeddings are stored in `data/identities.json` (configurable via `recognition.gallery_path`):
```bash
# Enroll from an image file or folder of images
python scripts/enroll_student.py --id STU001 --name "Alice" --image path/to/photo.jpg
python scripts/enroll_student.py --id STU002 --name "Bob" --image-dir path/to/photos/

# Enroll live from webcam
python scripts/enroll_student.py --id STU003 --name "Charlie" --webcam

# Manage gallery
python scripts/enroll_student.py --list
python scripts/enroll_student.py --delete STU001
```

---

## Running the Application

### Classroom Demo UI (Live AI Pipeline)
```bash
# Default webcam with full Phases 0–9 pipeline + Classroom Demo UI
python main.py --preview

# Start directly in Debug Mode (raw quality, PAD, temporal & cosine metrics per track)
python main.py --preview --debug-mode

# Run with local development config overrides
python main.py --preview --environment development
```

**Interactive Window Controls** *(click inside the preview window first)*:
* `D` — Toggle between **Demo Mode** (clean student status cards) and **Debug Mode** (detailed per-track diagnostics)
* `A` — Start a **One-Click Attendance** collection window
* `Q` or `ESC` — Shut down pipeline and close cleanly

### Connecting a Classroom IP Camera (RTSP)
Credentials can be passed via environment variables so passwords are never written to YAML files or logs (all URLs are automatically redacted to `rtsp://user:***@host...` in logs and errors):

```powershell
# PowerShell example
$env:RTSP_URL = "rtsp://192.168.1.100:554/Streaming/Channels/102"
$env:RTSP_USERNAME = "attendance_viewer"
$env:RTSP_PASSWORD = "your_readonly_password"

python main.py --preview --camera-provider rtsp
```

Or pass an authorized stream URL directly via CLI:
```bash
python main.py --preview --camera-provider rtsp --rtsp "rtsp://viewer:pass@192.168.1.100:554/Streaming/Channels/102"
```

See [docs/CLASSROOM_CAMERA_SETUP_GUIDE.md](docs/CLASSROOM_CAMERA_SETUP_GUIDE.md) for vendor RTSP URL formats, network testing, troubleshooting, and security guidelines.

### Other Run Modes
```bash
# Camera-only HUD preview (bypass AI models to verify capture FPS & frame age)
python main.py --preview-camera

# Headless cycle execution (e.g., 10 cycles) with custom config
python main.py --config configs/default.yaml --cycles 10
```

---

## Utility & Benchmark Scripts

| Script | Purpose | Example Command |
|---|---|---|
| `scripts/test_recognition_on_image.py` | Run face detection, quality, PAD & recognition on a static image | `python scripts/test_recognition_on_image.py --image photo.jpg --show` |
| `scripts/evaluate_pad.py` | Evaluate passive PAD across genuine, print, phone & video replay scenarios | `python scripts/evaluate_pad.py --mode live --condition all --duration 5` |
| `scripts/benchmark_camera.py` | Measure camera capture FPS, latency, frame age & drops | `python scripts/benchmark_camera.py --provider file --duration 5` |
| `scripts/benchmark_recognition.py` | Benchmark 5-pt alignment, ArcFace ONNX batching & BLAS matching | `python scripts/benchmark_recognition.py` |
| `scripts/benchmark_evidence.py` | Benchmark Stage A safety gates & Stage B scaling (1–30 tracks) | `python scripts/benchmark_evidence.py` |
| `scripts/benchmark_attendance.py` | Benchmark `ProductionAttendanceEngine` latency (1–50 students) | `python scripts/benchmark_attendance.py` |

---

## Configuration

Configuration is managed via `configs/default.yaml` with environment overlays (`configs/development.yaml`) validated strictly at startup by Pydantic (`app/config/schema.py`). Key sections include:

* `camera`: `provider` (`webcam` | `rtsp` | `file` | `mock`), `resolution`, `fps`, `rtsp_transport` (`tcp` | `udp`), timeouts, reconnect backoff.
* `detection` & `tracking`: YOLO model, confidence/IoU thresholds, ByteTrack/BoT-SORT thresholds, `min_hits`, `max_lost_frames`.
* `face`: SCRFD/YuNet selection, ROI crop padding, `schedule_interval_frames`, quality thresholds (sharpness, yaw/pitch/roll, luminance, size).
* `liveness`: MiniFASNet V2 thresholds, LBP/FFT texture parameters, temporal observation window, motion/pose/PAD weights, hysteresis & TTL.
* `recognition`, `evidence`, `attendance`: Open-set similarity & margin thresholds, Stage A fail-closed gates, observation minimums, `quick` vs `continuous` attendance policy, and HUD `visualization` flags.

---

## Running Tests

The repository includes comprehensive unit and integration test suites (`tests/unit/` and `tests/integration/`) using deterministic mocks for offline verification:

```bash
# Run the full test suite
python -m pytest tests/ -v

# Run a specific subsystem's tests (e.g., RTSP camera, evidence fusion, attendance)
python -m pytest tests/unit/test_rtsp_camera.py tests/unit/test_evidence_engine.py tests/unit/test_attendance_engine.py -v
```

---

## Documentation

* [docs/architecture.md](docs/architecture.md) — Core abstractions, pipeline boundaries & data contracts
* [PHASES.md](PHASES.md) — Master project roadmap & phase specifications
* [docs/CLASSROOM_CAMERA_SETUP_GUIDE.md](docs/CLASSROOM_CAMERA_SETUP_GUIDE.md) — Classroom RTSP camera setup, networking & troubleshooting
* [docs/demo_visualization.md](docs/demo_visualization.md) — Classroom Demo/Debug UI architecture & HUD specification
* [docs/phase6_temporal_liveness.md](docs/phase6_temporal_liveness.md) — Spatiotemporal anti-spoofing & hysteresis state machine
* [docs/liveness_stability.md](docs/liveness_stability.md) — Liveness stability calibration & diagnostics
* [docs/phase7_face_recognition.md](docs/phase7_face_recognition.md) — Canonical alignment, ArcFace embeddings & open-set matching
* [docs/phase8_evidence_fusion.md](docs/phase8_evidence_fusion.md) — Two-stage fail-closed gates & evidential aggregation
* [docs/phase9_attendance_engine.md](docs/phase9_attendance_engine.md) — Stateful attendance policy engine & modes
* **Architecture Decision Records**: [Tracker Selection](docs/adr/ADR-003-tracker-selection.md) | [Face Detection & Quality](docs/adr/ADR-004-face-detection-quality.md) | [Passive Liveness PAD](docs/adr/ADR-005-passive-liveness-pad.md)

---

## License & Model Notice

Proprietary (`pyproject.toml`). Third-party AI components retain their respective upstream licenses—note that InsightFace `buffalo_sc` weights carry non-commercial research restrictions, while OpenCV `YuNet` (`face.detector.provider: "yunet"`) and Ultralytics ONNX alternatives are supported via the modular provider architecture.
