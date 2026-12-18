# Phase 5 Walkthrough: Production-Grade Passive Liveness / Presentation Attack Detection (PAD)

**Status**: ✅ Completed & Verified  
**Date**: 2026-09-05  
**Version**: 0.5.0  

---

## 1. Executive Summary

Phase 5 introduces a **security-critical Presentation Attack Detection (PAD)** engine to the Smart Attendance System AI Engine, paired with a **real-time visual observability layer**. Situated directly between Phase 4 (Face Detection & Quality) and future Phase 6/8 (Temporal Liveness & Recognition), Phase 5 determines whether a detected face presented to the camera is a **bona fide living person** or a **physical spoofing attack**.

### Primary Threat Models Addressed
1. **Printed Photo Attacks**: High-resolution photo prints, cut-out eye/mouth paper masks, framed prints, ID cards.
2. **Screen Replay Attacks**: Mobile phones, tablets, laptops, and external LCD/OLED monitors displaying recorded faces or static pictures.

---

## 2. Architecture & Pipeline Flow

```
                      Tracked Person Bounding Box (Phase 3)
                                      │
                                      ▼
                      Face Detection & 7D Quality (Phase 4)
                                      │
                         [Face Quality Pre-Gate]
                       is_usable == True & frontal?
                                      │
                     ┌────────────────┴────────────────┐
                    Yes                               No
                     │                                 │
                     │                                 ▼
                     │                   [INSUFFICIENT_QUALITY]
                     │                     (state = UNCERTAIN)
                     │
         ┌───────────┴───────────┐
         ▼                       ▼
┌──────────────────┐  ┌──────────────────────┐
│  Deep-Learning   │  │ Classical Texture CV │
│  MiniFASNet V2   │  │ Multi-Domain Feature │
│                  │  │                      │
│ • 2.7× Context   │  │ • Uniform LBP        │
│   Scaled Crop    │  │ • 2D FFT Moiré Ratio │
│ • 80×80 BGR      │  │ • YCrCb Chroma Std   │
│ • 3-Class Softmax│  │                      │
└────────┬─────────┘  └──────────┬───────────┘
         │                       │
         └───────────┬───────────┘
                     ▼
          [PassivePadAggregator]
          Security Invariants:
          1. Hard Spoof Override (ANY spoof -> SPOOF)
          2. Disagreement Guard (Conflict -> SPOOF)
          3. Fail-Closed Fallback (Error/Missing -> UNCERTAIN)
                     │
                     ▼
              [LivenessResult]
       (PadDecision -> LivenessState)
                     │
                     ▼
         [Real-Time Visual Observability]
         Per-Track Status Cards Beside Faces
```

---

## 3. Subsystem Components & Implementation Details

### 3.1. Types & Data Contracts (`app/core/contracts.py` & `app/core/types.py`)

- **`PadDecision`**: PAD-specific semantic classification:
  - `BONA_FIDE`: Confirmed authentic live face ($\rightarrow$ `LivenessState.LIVE`).
  - `PRESENTATION_ATTACK`: Physical spoof detected ($\rightarrow$ `LivenessState.SPOOF`).
  - `UNCERTAIN`: Inconclusive or borderline evidence ($\rightarrow$ `LivenessState.UNCERTAIN`).
  - `INSUFFICIENT_QUALITY`: Face too blurry, dark, small, or angled ($\rightarrow$ `LivenessState.UNCERTAIN`).
  - `PROCESSING_ERROR`: Model inference exception ($\rightarrow$ `LivenessState.ERROR`).
- **`LivenessResult`**: Includes typed `decision: Optional[PadDecision] = None` alongside `state`, `score`, `attack_type`, `attack_suspected`, `reason`, `track_id`, and `timestamp`.
- **`SignalName`**: Added `PASSIVE_PAD`, `DEEP_LEARNING_PAD`, `TEXTURE`, `SCREEN_ARTIFACT`.
- **`AttackType`**: `NONE`, `PRINT`, `REPLAY`, `MASK_3D`, `DEEPFAKE`, `PARTIAL`, `UNKNOWN_ATTACK`.

---

### 3.2. Contextual Face Cropping (`app/liveness/crop.py`)

Standard tight facial bounding boxes omit the surrounding physical context where attack artifacts manifest. `extract_scaled_face_crop`:
- Expands the bounding box by **2.7×** around the centroid.
- Clamps coordinates to image boundaries with zero distortion.
- Provides edge replication fallback for boundary edge-cases.
- Captures critical spoof signatures: **phone bezels, paper borders, fingers holding media, glare reflections**.

---

### 3.3. Signal 1: MiniFASNet V2 ONNX Provider (`app/liveness/minifasnet_provider.py`)

- **Model Architecture**: Depthwise-separable convolution network trained with Fourier Transform auxiliary loss for cross-domain generalization.
- **Input**: $80 \times 80 \times 3$ BGR normalized image.
- **Output**: 3-class softmax probabilities:
  $$\text{softmax}([z_0, z_1, z_2]) = [P(\text{print}), P(\text{live}), P(\text{replay})]$$
- **Classification Rules**:
  - $P(\text{live}) \ge 0.60 \implies \text{BONA\_FIDE}$
  - $P(\text{live}) < 0.45 \implies \text{PRESENTATION\_ATTACK}$ (with specific attack label: `PRINT` vs `REPLAY`)
  - $0.45 \le P(\text{live}) < 0.60 \implies \text{UNCERTAIN}$
- **Fail-Closed Guarantee**: If the ONNX model is missing or uninitialized, inference returns `PadDecision.UNCERTAIN` with score `0.0` (never `LIVE`).

---

### 3.4. Signal 2: Classical Texture & Frequency PAD (`app/liveness/texture_provider.py`)

Fast, zero-weight computer vision algorithms operating in three distinct domains:
1. **Local Binary Patterns (LBP)**: 8-neighbor circular uniform texture analysis measuring micro-texture uniformity and variance. Detects printing halftone dithering, ink absorption patterns, and screen raster lines.
2. **2D FFT High-Frequency Energy Ratio**: 2D Discrete Fourier Transform measuring the ratio of high-frequency power outside a radial threshold to total power. Detects high-frequency moiré interference fringes caused by screen pixel grids.
3. **YCrCb Color Gamut Distribution**: Measures chromatic standard deviation in YCrCb color space. Displays and paper prints exhibit narrower, compressed color distributions compared to natural skin.

---

### 3.5. Dual-Signal Fusion Engine (`app/liveness/aggregator.py`)

The `PassivePadAggregator` coordinates all passive PAD signals under strict security rules:
- **Quality Pre-Gating**: Crops flagged `is_usable=False` by Phase 4 immediately yield `PadDecision.INSUFFICIENT_QUALITY` without executing inference.
- **Hard Spoof Override**: If ANY provider detects an attack (`PRESENTATION_ATTACK`), the aggregated outcome is forced to `PRESENTATION_ATTACK` regardless of other providers.
- **Disagreement Guard**: Conflicting signals (one LIVE, one SPOOF) degrade to `PRESENTATION_ATTACK` (never LIVE).
- **Graceful Single-Provider Degradation**: When deep learning weights are absent, texture analysis operates autonomously without system failure.

---

### 3.6. Real-Time Visual Observability Layer (`app/liveness/visualization.py`)

A dedicated per-track HUD visual overlay displaying the system's security decisions:
- **Exact Status Mapping**:
  - `BONA_FIDE` $\implies$ `LIVE` (Green `(0, 200, 0)`)
  - `PRESENTATION_ATTACK` $\implies$ `NOT LIVE / SPOOF` (Bold Red `(0, 0, 230)`) with red corner brackets on face
  - `UNCERTAIN` $\implies$ `UNCERTAIN` (Gold/Yellow `(0, 215, 255)`)
  - `INSUFFICIENT_QUALITY` $\implies$ `QUALITY INSUFFICIENT` (Orange `(0, 140, 255)`)
  - `PROCESSING_ERROR` $\implies$ `PAD ERROR` (Crimson `(180, 0, 180)`)
  - Pending / In-progress $\implies$ `PAD: ANALYZING...` (Slate `(180, 180, 180)`)
  - Stale (> TTL) $\implies$ `PAD: ANALYZING...` (Muted Gray `(120, 120, 120)`)
- **Non-Obscuring Geometry**:
  - Placed beside the face bounding box (`x2 + 8`, aligned with `y1`), falling back to left side or above if near screen borders.
  - The face itself is never obscured.
- **Multi-Person Track Isolation**:
  - Primary key is strictly `track_id`. Each tracked person displays exclusively their own PAD result with zero cross-track contamination.
- **Information Levels**:
  - `simple`: Compact `ID: {id} | LIVE` or `ID: {id} | NOT LIVE / SPOOF`.
  - `detailed`: Full card with Track ID, Status, Live/Spoof scores, Attack Type, and Quality state.

---

## 4. Verification & Testing

### 4.1. Automated Test Suite (434 / 434 Passing)

All **434 automated tests** pass with **0 regressions** in **10.56 seconds**:

| Test Component | Tests | Status |
|---|:---:|:---:|
| Visual Observability (`tests/unit/test_liveness_visualization.py`) | 19 | ✅ Pass |
| PAD Types & Decisions (`tests/unit/test_pad_types.py`) | 8 | ✅ Pass |
| 2.7× Context Scaled Crop (`tests/unit/test_pad_crop.py`) | 12 | ✅ Pass |
| MiniFASNet V2 Inference (`tests/unit/test_minifasnet_provider.py`) | 14 | ✅ Pass |
| Texture & Frequency PAD (`tests/unit/test_texture_provider.py`) | 15 | ✅ Pass |
| Dual-Signal Aggregator (`tests/unit/test_pad_aggregator.py`) | 12 | ✅ Pass |
| Liveness Metrics Tracker (`tests/unit/test_liveness_metrics.py`) | 10 | ✅ Pass |
| PAD Pipeline Integration (`tests/integration/test_pad_pipeline.py`) | 6 | ✅ Pass |
| Baseline Tests (Phases 0–4) | 338 | ✅ Pass |
| **Total Test Suite** | **434** | **✅ 100% Pass** |

---

### 4.2. Live Pipeline Integration Smoke Test

Executed full end-to-end processing loop on live hardware camera:
```bash
python main.py --cycles 2
```

**Log Output:**
```text
Smart Attendance System v0.1.0 starting...
Webcam opened: actual_resolution=(1280, 720), reported_fps=30.0
Camera 'camera_0' state transition: connecting -> connected
YoloPersonDetector initialized (model=yolov8n.pt, device=auto, conf=0.50, iou=0.45)
ByteTrackTracker initialized (session=1086f6ec, high_thresh=0.50, low_thresh=0.10)
ScrfdFaceDetector initialized on device=auto, input_size=(640, 640)
Passive PAD Aggregator initialized (pad=enabled, texture=enabled)
Pipeline initialized successfully (7 providers)
Running 2 mock processing cycles...
Cycle 1: detections=3, tracks=3, faces=1, liveness=1, events=0
Cycle 2: detections=3, tracks=3, faces=2, liveness=2, events=0
--- Pipeline Metrics ---
Frames processed: 2
Frames dropped:   0
Detection latency: 757.3 ms
Active tracks:    3
Passive PAD Aggregator shut down
ScrfdFaceDetector shut down
ByteTrackTracker shut down
YoloPersonDetector shut down
Webcam provider 'camera_0' successfully shut down
Pipeline shutdown complete
```

---

## 5. Security Principles & Architectural Guarantees

```text
PERSON DETECTED
       ≠
FACE DETECTED
       ≠
FACE IS LIVE
       ≠
PERSON IS A STUDENT
       ≠
ATTENDANCE IS MARKED
```

- **Fail-Closed Security**: Any unexpected condition, missing model file, or error returns `UNCERTAIN` or `ERROR` with score `0.0`. Never defaults to `LIVE`.
- **Hard Spoof Override**: Aggregator guarantees that a spoof verdict from any signal cannot be overturned by confidence from another signal.
- **Quality Pre-Gate**: Rejects low-quality faces before inference to avoid false acceptances / rejections on degraded data.
- **Strict Domain Boundaries**: `TrackId != StudentId`. No facial recognition, student galleries, or attendance marking introduced.
- **Zero Memory Leaks**: Bounded buffers, stateless inference routines, and TTL-based pruning of inactive tracks.
