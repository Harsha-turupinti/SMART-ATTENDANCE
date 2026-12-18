# Smart Attendance System

**AI-powered classroom attendance engine with robust anti-spoofing.**

> 🚀 **Phase 1 Complete — High-Performance Camera Engine**: Production-ready, low-latency, hardware-independent camera subsystem with asynchronous capture, single-slot latest-frame buffering, real-time HUD preview, health monitoring, and benchmarks.

## Architecture

The system is designed as a **modular, provider-based pipeline** where every subsystem is an independent, replaceable component communicating via typed Pydantic contracts:

```
CameraProvider (Webcam / File / RTSP / IP Camera)
    ↓
AsyncCaptureWorker (Dedicated background capture thread)
    ↓
LatestFrameBuffer (Size 1, atomic overwrite — ZERO latency accumulation)
    ↓
Processing Pipeline
    ↓
PersonDetector → Tracker → FaceDetector → FaceQuality
                                                ↓
                    AttendanceEngine ← EvidenceEngine
                                            ↑         ↑
                                    LivenessProvider  RecognitionProvider
```

### Key Design Principles

- **Hardware Independence**: The AI pipeline only consumes abstract `Frame` objects with `source_id`. Swapping from a laptop webcam to a classroom IP camera (RTSP) requires **zero pipeline changes** — only a YAML config edit.
- **Async Capture & Anti-Latency Buffer**: The camera captures continuously in a dedicated thread at hardware FPS. The downstream consumer always receives the freshest frame from a bounded buffer of size 1. Stale frames are overwritten rather than queued indefinitely, ensuring processing delays never accumulate.
- **Provider Pattern**: Every subsystem is behind an abstract interface. Swap YOLO → future detector, ByteTrack → BoT-SORT, ArcFace → any model — zero pipeline changes.
- **Data Contracts**: All inter-component data uses strongly-typed Pydantic models. No raw dicts.
- **Multi-Camera Readiness**: Every `Frame` carries `source_id` (e.g. `classroom_camera_front`), ready for multi-camera classroom deployments.
- **State Machine**: Formal lifecycle management for both tracked persons and camera devices.

## Project Structure

```
smart-attendance/
├── app/
│   ├── camera/         # Phase 1: Providers (Webcam, File, RTSP), buffer, worker, health, metrics, HUD
│   ├── core/           # Interfaces, contracts, types, state machine, exceptions
│   ├── config/         # YAML config loading + Pydantic validation
│   ├── pipeline/       # Processing pipeline skeleton
│   ├── factory/        # Provider registry & factories
│   ├── monitoring/     # Structured logging & metrics
│   └── utils/          # Time utilities
├── mocks/              # Mock provider implementations for testing
├── configs/            # YAML configuration files (default.yaml, development.yaml)
├── scripts/            # Performance benchmarking & utility scripts
├── tests/              # Unit + integration test suites (147 passing tests)
├── models/             # AI model weights (future phases)
├── data/               # Data files and synthetic test videos
├── logs/               # Runtime logs
├── docs/               # Architecture & design documentation
├── main.py             # Application entry point
└── requirements.txt    # Python dependencies
```

## Quick Start

### Prerequisites

- Python 3.11+
- pip

### Installation

```bash
# Clone and install dependencies
cd smart-attendance
pip install -r requirements.txt
```

### Run Live Camera Preview (Phase 1)

```bash
# Launch live webcam preview with HUD metrics overlay (Press 'Q' or ESC to quit)
python main.py --preview

# Launch with classroom IP camera via RTSP
python main.py --preview --camera-provider rtsp --rtsp "rtsp://viewer:pass@192.168.1.100:554/Streaming/Channels/102"

# Launch preview with development config
python main.py --preview --environment development

See [Classroom Camera Setup Guide](docs/CLASSROOM_CAMERA_SETUP_GUIDE.md) for complete IP camera integration steps.
```

### Run Benchmark Utility

```bash
# Benchmark webcam capture performance & latency
python scripts/benchmark_camera.py --provider webcam --duration 5

# Benchmark synthetic video file pipeline (no physical camera required)
python scripts/benchmark_camera.py --provider file --duration 5
```

### Run Pipeline Demo

```bash
# Run with default config
python main.py

# Run with custom number of cycles
python main.py --cycles 10
```

### Run Tests

```bash
# Run all tests (147 unit and integration tests)
python -m pytest tests/ -v
```

## Configuration

Configuration uses YAML files with Pydantic validation:

- `configs/default.yaml` — base defaults for all subsystems
- `configs/development.yaml` — development overrides (lower resolution, CPU, debug logging)


Invalid configuration fails loudly at startup with clear error messages.

## Phase Roadmap

For detailed technical specifications, contracts, and technology matrices of each phase, see [PHASES.md](file:///c:/Users/harsh/OneDrive/Desktop/Smart_Attendance/PHASES.md).

| Phase | Component | Status | Deliverables |
|:---:|---|:---:|---|
| **0** | **Architecture + Foundation** | ✅ **Complete** | Core interfaces, contracts, config schema, state machine, pipeline skeleton |
| **1** | **Camera Engine** | ✅ **Complete** | Low-latency async capture, `LatestFrameBuffer`, Webcam/File/RTSP, HUD preview, benchmarks |
| **2** | **Person Detection (YOLO)** | ⏳ Planned | YOLO11s person detection, ONNX Runtime, bounding box filtering |
| **3** | **Multi-Person Tracking (ByteTrack)** | ⏳ Planned | ByteTrack persistent `track_id` assignment, trajectory continuity |
| **4** | **Face Detection (SCRFD) + Quality** | ⏳ Planned | SCRFD 5-point landmarks, pose estimation, face quality gating |
| **5** | **Passive Liveness / PAD** | ⏳ Planned | MiniFASNet V2, FFT texture/moiré presentation attack detection |
| **6** | **Temporal Liveness** | ⏳ Planned | Optical flow micro-motion, landmark dynamic stability over time |
| **7** | **Active Challenge-Response** | ⏳ Planned | Interactive pose/blink challenge-response validation |
| **8** | **Face Recognition (ArcFace)** | ⏳ Planned | ArcFace 512-d embeddings, student gallery cosine matching |
| **9** | **Evidence Fusion** | ⏳ Planned | Multi-signal weighted evidential reasoning engine |
| **10** | **Attendance Engine** | ⏳ Planned | Quick & Continuous attendance session lifecycle management |
| **11** | **Security Evaluation** | ⏳ Planned | ISO/IEC 30107 PAD benchmark, APCER/BPCER error rate analysis |
| **12** | **Optimization / Deployment** | ⏳ Planned | TensorRT acceleration, INT8 quantization, multi-camera RTSP orchestration |

## Technology Decisions


| Subsystem | Selected | Rationale |
|-----------|----------|-----------|
| Person Detection | YOLO11s → YOLO26 | Best stability-ecosystem balance; NMS-free upgrade path |
| Tracking | ByteTrack | Fastest; sufficient for static classroom camera |
| Face Detection | SCRFD | Near-RetinaFace accuracy at much better speed; small-face capable |
| Face Recognition | ArcFace (InsightFace buffalo_l) | Industry-standard 99.86% accuracy; shared ecosystem with SCRFD |
| Liveness | Multi-signal custom engine | No single model covers all attacks; extensible evidence aggregation |
| Inference | ONNX Runtime | Portable; GPU + CPU support; TensorRT upgrade path |

## License

Proprietary. See architecture documentation for third-party license considerations (Ultralytics AGPL-3.0, InsightFace non-commercial models).
