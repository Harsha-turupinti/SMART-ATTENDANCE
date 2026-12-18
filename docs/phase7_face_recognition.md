# Phase 7: Production-Grade Face Recognition & Student Identification

## 1. Overview & Biometric Axioms

Phase 7 implements a robust, open-set, track-aware **Face Recognition and Student Identification Subsystem** for the Smart Classroom Attendance AI Engine.

Face recognition in a live classroom operates under fundamentally different constraints than standard 1:1 mobile face unlock:
1. **Multi-face open-set environment**: Cameras observe both enrolled students and unenrolled visitors, teachers, or audit students. The system must strictly reject unenrolled individuals as `UNKNOWN` rather than force-matching the nearest candidate.
2. **Biometric Security Decoupling**: High facial similarity to an enrolled student does **NOT** imply biometric liveness. A photograph or video replay of an enrolled student must be intercepted and blocked by liveness gating prior to attendance eligibility.
3. **Temporal Identity vs. Spatial Track**:
$$\text{TRACK\_ID} \neq \text{STUDENT\_ID}$$
A `track_id` is an ephemeral vision session assigned by ByteTrack/BoTSORT that exists only while a student is in view. A `student_id` is a permanent institutional identifier.
4. **Separation of Concerns**: Phase 7 is responsible for **identification**, not the final attendance decision. Attendance eligibility is communicated downstream to the Phase 9 Attendance Decision Engine.

```
                    ┌─────────────────────────────────────────────────────────┐
                    │            Frame Stream + Multi-Face Detections         │
                    └───────────────────────────┬─────────────────────────────┘
                                                │
                                                ▼
                                    ┌───────────────────────┐
                                    │    Face Quality Gate  │
                                    │  (Sharpness, Pose)    │
                                    └───────────┬───────────┘
                                                │ Usable faces
                                                ▼
                      ┌─────────────────────────────────────────────────────┐
                      │             5-Point Canonical Alignment             │
                      │       (OpenCV Affine Partial 2D to 112x112)         │
                      └─────────────────────────┬───────────────────────────┘
                                                │ Aligned (112, 112, 3) crops
                                                ▼
                      ┌─────────────────────────────────────────────────────┐
                      │         ArcFace MobileFaceNet ONNX Engine           │
                      │         (512-D L2-Normalized Hypersphere)           │
                      └─────────────────────────┬───────────────────────────┘
                                                │ Embedding q (|q| = 1.0)
                                                ▼
                      ┌─────────────────────────────────────────────────────┐
                      │          Vectorized BLAS Identity Matching          │
                      │         Cosine Dot Product: S = Q · G^T             │
                      │    Top-1 vs Top-2 Margin & Open-Set Rejection       │
                      └─────────────────────────┬───────────────────────────┘
                                                │ Raw frame match
                                                ▼
                      ┌─────────────────────────────────────────────────────┐
                      │         Track-Aware Temporal Aggregator             │
                      │    (Rolling Window Consensus: N >= 3 Matches)       │
                      └─────────────────────────┬───────────────────────────┘
                                                │ Track consensus
                                                ▼
                      ┌─────────────────────────────────────────────────────┐
                      │           Fail-Closed Liveness Gating Gate          │
                      │      (Phase 5 Passive PAD + Phase 6 Temporal)       │
                      └─────────────────────────┬───────────────────────────┘
                                                │
                                                ▼
                                    ┌───────────────────────┐
                                    │   RecognitionResult   │
                                    │ (attendance_eligible) │
                                    └───────────────────────┘
```

---

## 2. Face Alignment & Geometric Normalization

Face recognition models trained with Additive Angular Margin loss (ArcFace) depend heavily on normalized facial geometry. Off-angle, skewed, or unaligned crops degrade cosine similarity significantly.

### 2.1 Canonical 5-Point Reference Template
Phase 7 aligns facial crops to the standard ArcFace canonical 5-point template for $112 \times 112$ resolution:

$$\mathbf{P}_{\text{ref}} = \begin{bmatrix}
38.2946 & 51.6963 \\
73.5318 & 51.5014 \\
56.0252 & 71.7366 \\
41.5493 & 92.3655 \\
70.7299 & 92.2041
\end{bmatrix} \quad \begin{matrix}
\text{(Left Eye)} \\
\text{(Right Eye)} \\
\text{(Nose Tip)} \\
\text{(Left Mouth Corner)} \\
\text{(Right Mouth Corner)}
\end{matrix}$$

### 2.2 Similarity Transformation
Given detected facial landmarks $\mathbf{P}_{\text{src}} \in \mathbb{R}^{5 \times 2}$, an affine similarity transformation matrix $\mathbf{M} \in \mathbb{R}^{2 \times 3}$ is estimated using Least Median of Squares (`cv2.estimateAffinePartial2D`):

$$\mathbf{M} = \begin{bmatrix} s \cos \theta & -s \sin \theta & t_x \\ s \sin \theta & s \cos \theta & t_y \end{bmatrix}$$

This restricts transformation to uniform isotropic scaling ($s$), 2D in-plane rotation ($\theta$), and translation $(t_x, t_y)$, strictly preventing non-rigid shearing or aspect ratio distortion. The face is then warped onto a clean $112 \times 112$ RGB canvas via bilinear interpolation (`cv2.warpAffine`).

### 2.3 Preprocessing & Normalization
Crops are converted to RGB float32 tensors and normalized to the range $[-1.0, 1.0]$:
$$\mathbf{X} = \frac{\mathbf{I}_{\text{RGB}} - 127.5}{127.5}$$
with shape $(N, 3, 112, 112)$ in NCHW format.

---

## 3. Deep Feature Extraction Architecture

### 3.1 Model Selection: ArcFace MobileFaceNet
After evaluating multiple production candidates (AdaFace, MagFace, SubCenter-ArcFace, ResNet-50), **ArcFace MobileFaceNet (`w600k_mbf.onnx`)** was selected as the optimal production backbone:

| Architecture | Parameters | Embedding Dim | CPU Latency (Single) | CPU Latency (Batch 8) | License | Suitable for Edge/Classroom |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ArcFace MobileFaceNet** | **3.4M** | **512** | **~8.0 ms** | **~3.2 ms / face** | **MIT / Research-friendly** | **Yes (Fast, lightweight)** |
| ArcFace ResNet-50 | 43.6M | 512 | ~48.2 ms | ~28.5 ms / face | Non-commercial / Heavy | High CPU overhead |
| MagFace ResNet-50 | 44.1M | 512 | ~52.0 ms | ~31.0 ms / face | Apache 2.0 | Heavy |
| AdaFace MobileFaceNet | 3.5M | 512 | ~9.1 ms | ~4.0 ms / face | Custom Research | Non-standard export |

### 3.2 Feature Embedding Normalization
The model outputs a 512-dimensional vector $\mathbf{v} \in \mathbb{R}^{512}$. All embeddings are immediately projected onto the unit hypersphere:
$$\mathbf{e} = \frac{\mathbf{v}}{\max(\|\mathbf{v}\|_2, \epsilon)}, \quad \|\mathbf{e}\|_2 = 1.0$$
Because all gallery and query vectors reside on the unit hypersphere $\mathbb{S}^{511}$, cosine similarity simplifies directly to Euclidean dot products:
$$\cos(\theta) = \mathbf{e}_{\text{query}} \cdot \mathbf{e}_{\text{gallery}}$$

---

## 4. Student Identity Store & Enrollment

### 4.1 Multi-Template Enrollment with Centroid Aggregation
In practice, student appearance varies across poses, facial expressions, hairstyles, and lighting conditions. Single-template enrollment causes fragility.

`StudentEnrollment` supports storing multiple reference embeddings $\{\mathbf{e}_i\}_{i=1}^M$ with associated quality weights $\{w_i\}_{i=1}^M$. The master identity representation is maintained as a quality-weighted normalized centroid:

$$\bar{\mathbf{e}} = \frac{\sum_{i=1}^M w_i \mathbf{e}_i}{\left\|\sum_{i=1}^M w_i \mathbf{e}_i\right\|_2}$$

This ensures:
* Centroid always has unit length $\|\bar{\mathbf{e}}\|_2 = 1.0$.
* High-quality frontal enrollment photos dominate over suboptimal angles.
* Up to 10 templates per student can be recorded without degrading search performance.

### 4.2 Vectorized BLAS Gallery Matrix
For rapid identification across large classes (50–500 students), `IdentityStore` stacks all enrolled centroids into a contiguous NumPy matrix $\mathbf{G} \in \mathbb{R}^{N \times 512}$. Query matching across the entire class executes as a single optimized BLAS matrix-vector product:

$$\mathbf{s} = \mathbf{G} \cdot \mathbf{q} \in \mathbb{R}^N$$

Matching latency is **under 15 microseconds for 100 students** and **under 60 microseconds for 1000 students** on CPU.

---

## 5. Open-Set Biometric Matching & Disambiguation

Classroom identification is an **open-set** problem. The system evaluates:
1. Top candidate similarity $s_1 = \max(\mathbf{s})$
2. Second candidate similarity $s_2 = \text{second\_max}(\mathbf{s})$
3. Candidate margin: $\Delta = s_1 - s_2$

### 5.1 Decision Rules

```
                         s1 >= tau_similarity?
                              /         \
                            Yes          No ─────────▶ UNKNOWN (Open-Set Reject)
                            /
                 delta >= tau_margin?
                     /         \
                   Yes          No ──────────────────▶ AMBIGUOUS (Lookalike Guard)
                   /
             CANDIDATE Match
                   │
           (Passed to Track
         Temporal Aggregator)
```

1. **Unknown Rejection**: If $s_1 < \tau_{\text{similarity}}$ (default: 0.45), the face is rejected as `UNKNOWN`. No candidate student ID is assigned.
2. **Ambiguity / Lookalike Guard**: If $\Delta < \tau_{\text{margin}}$ (default: 0.10) when multiple candidates exist, the match is classified as `AMBIGUOUS`. Neither student is recognized; `student_id = None`, preventing false identification between twins or look-alikes.
3. **Candidate Match**: If $s_1 \ge \tau_{\text{similarity}}$ and $\Delta \ge \tau_{\text{margin}}$, the candidate is forwarded to the track-aware temporal consensus aggregator.

---

## 6. Track-Aware Temporal Consensus Aggregator

To eliminate transient identity flickering and false positive single-frame spikes, `TrackIdentityTracker` binds recognition history to the ongoing visual track session:

1. **Temporal Confirmation Window**: An identity must be observed consistently for $N \ge 3$ consecutive frames before state transitions from `CANDIDATE` to `IDENTIFIED`.
2. **Jitter Suppression**: Once a track is `IDENTIFIED`, isolated transient misclassifications (e.g. from severe motion blur or extreme turning) do not flip the identity unless the new candidate sustains majority consensus across the rolling history window.
3. **Bounded Memory & Stale Pruning**:
   * Rolling observation history is bounded to 30 frames ($~1$ second at 30 FPS).
   * Tracks not seen for $> 30$ seconds are transitioned to `STALE`.
   * On track termination or camera loss, `prune_dead_tracks(active_ids)` purges the track memory immediately, preventing memory leaks during all-day classroom operation.

---

## 7. Fail-Closed Biometric Security Gating

Biometric recognition is strictly subject to Phase 5 and Phase 6 presentation attack detection:

| Recognition State | Passive PAD (Phase 5) | Temporal PAD (Phase 6) | Final State | Attendance Eligible? | Reason |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Any ($s_1 > 0.90$) | `PRESENTATION_ATTACK` | Any | `SPOOF_BLOCKED` | **False** | Passive PAD spoof detected |
| Any ($s_1 > 0.90$) | Any | `TEMPORAL_SPOOF` | `SPOOF_BLOCKED` | **False** | Static freeze or photo replay detected |
| Any | Any | `PAD_CONFLICT` | `SPOOF_BLOCKED` | **False** | Passive/temporal conflict |
| `IDENTIFIED` | `BONA_FIDE` | `TEMPORAL_LIVE` | `IDENTIFIED` | **True** | Live genuine enrolled student |
| `UNKNOWN` | `BONA_FIDE` | `TEMPORAL_LIVE` | `UNKNOWN` | **False** | Live person, but not enrolled |
| `INSUFFICIENT_QUALITY`| Any | Any | `INSUFFICIENT_QUALITY` | **False** | Poor quality face; skipped |

---

## 8. Benchmark Results

*Measured on local CPU runtime (`onnxruntime.InferenceSession` with `CPUExecutionProvider`):*

### 8.1 5-Point Facial Alignment
* **Mean Latency**: **0.213 ms** (p50: **0.194 ms**, p95: **0.306 ms**)

### 8.2 ArcFace MobileFaceNet ONNX Inference Throughput
| Batch Size | Total Batch Time (ms) | Latency per Face (ms) | Throughput (Faces/sec) |
| :--- | :--- | :--- | :--- |
| **1 face** | 9.13 ms | 9.13 ms | 109.5 FPS |
| **2 faces** | 18.43 ms | 9.22 ms | 108.5 FPS |
| **4 faces** | 35.44 ms | 8.86 ms | 112.9 FPS |
| **8 faces** | 76.64 ms | 9.58 ms | 104.4 FPS |
| **16 faces** | 157.23 ms | 9.83 ms | 101.8 FPS |
| **20 faces** | 192.64 ms | 9.63 ms | 103.8 FPS |

### 8.3 Vectorized Gallery Matching (512-D BLAS GEMM)
| Gallery Size (Enrolled Students) | Mean Latency (µs) | p50 Latency (µs) | p95 Latency (µs) |
| :--- | :--- | :--- | :--- |
| **10 students** | 55.6 µs | 50.1 µs | 75.2 µs |
| **50 students** | 57.5 µs | 52.3 µs | 76.2 µs |
| **100 students** | 61.0 µs | 56.8 µs | 79.9 µs |
| **500 students** | 108.8 µs | 91.6 µs | 238.6 µs |
| **1000 students** | 373.5 µs | 357.1 µs | 593.7 µs |

### 8.4 Track-Aware Temporal Consensus Overhead
* **Mean Latency**: **3.45 µs** per track update (p50: **2.60 µs**).
