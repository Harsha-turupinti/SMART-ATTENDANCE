# ADR-004: Face Detection, 5-Point Landmark Localization, and Face Quality Assessment

## Status
Accepted

## Context
Phase 4 of the Smart Attendance System introduces production-grade face detection and 7-dimensional face quality assessment.

In classroom environments with 30–60 students:
1. Running face detection across full 1080p/4K frames on every frame is computationally prohibitive and prone to false positives on distant background posters or shirts.
2. Conversely, detecting faces exclusively within the upper body crops of tracked persons (`PersonTrack` from Phase 3) drastically reduces search space, enhances throughput, and naturally correlates detected faces to persistent track IDs.
3. Facial recognition (Phase 6) and passive liveness analysis (Phase 5) suffer severe degradation when presented with blurry, heavily angled, poorly illuminated, or occluded faces. A rigorous quality assessment engine is mandatory to filter out unusable face crops before expensive downstream processing.

We evaluated candidate face detection architectures:
- **SCRFD (Sample and Computation Redistribution for Face Detection)**: State-of-the-art accuracy on small, partially occluded faces. SCRFD-500M delivers sub-10ms CPU inference via ONNX Runtime and yields 5 keypoints with high fidelity. Pretrained weights (`buffalo_sc`) are under a non-commercial research license.
- **OpenCV YuNet**: Lightweight CNN detector implemented natively in OpenCV (`cv2.FaceDetectorYN`). Code and model weights are under the permissive Apache 2.0 license, suitable for commercial deployment.
- **MediaPipe Face Mesh**: 468 landmarks, high computational overhead, sub-optimal on small faces at distance.
- **RetinaFace**: High accuracy but heavier parameter footprint than SCRFD.

## Decisions

### 1. Dual Detector Strategy (SCRFD + YuNet)
We implemented a provider-agnostic `FaceDetector` interface with two production backends:
- **Primary Backend: SCRFD (`face.detector.provider: "scrfd"`)**: Uses InsightFace ONNX runtime with SCRFD-500M (`buffalo_sc`). Delivers superior detection sensitivity for distant, seated students.
- **Permissive Backend: YuNet (`face.detector.provider: "yunet"`)**: Uses OpenCV's native `FaceDetectorYN` (Apache 2.0 license) for deployments requiring zero-dependency or strict commercial licensing.
- **Licensing Clarity**: All custom code is MIT. SCRFD model weights are non-commercial; YuNet model weights are Apache 2.0. Both are swappable via configuration without touching pipeline logic.

### 2. ROI-Targeted Detection with Full-Frame Fallback
- For each active person track, the system extracts the upper body crop (upper 65% of person bounding box with 15% horizontal and 10% vertical padding).
- Coordinate transformation (`roi_to_frame_coords` and `landmarks_to_frame_coords`) maps bounding boxes and landmarks back into full-frame coordinates with boundary clamping.
- If multiple faces are detected inside a single person crop (e.g. background faces or graphic t-shirts), `select_best_face_candidate` picks the most centered, highest-confidence head face.
- If no faces are found across active tracks and `full_frame_fallback: true` is enabled, a full-frame detection sweep is executed.

### 3. Head Pose Estimation (Yaw, Pitch, Roll)
- Uses 5-point facial landmarks (`left_eye`, `right_eye`, `nose`, `left_mouth`, `right_mouth`).
- **Roll**: Computed directly from the 2D in-plane eye angle vector ($\arctan2(\Delta y, \Delta x)$), providing 100% numerical stability.
- **Yaw and Pitch**: Solved via OpenCV SQPNP (`cv2.solvePnP` with `cv2.SOLVEPNP_SQPNP`) against an anthropometric 3D canonical face model, with a closed-form geometric fallback for zero-failure resilience.
- Classified into qualitative `PoseState` (`FRONTAL`, `SLIGHTLY_ANGLED`, `ANGLED`, `EXTREME`).

### 4. 7-Dimension Face Quality Assessment
The `DefaultFaceQualityAnalyzer` evaluates 7 dimensions for every detected face:
1. **Size / Resolution**: Minimum pixel dimension vs `min_face_size` (default 48px).
2. **Sharpness / Blur**: Variance of the Laplacian on grayscale crop. Classifies into `BlurState` (`GOOD`, `ACCEPTABLE`, `BLURRY`, `SEVERELY_BLURRY`).
3. **Exposure / Illumination**: Mean YUV luminance and lateral symmetry. Classifies into `ExposureState` (`ACCEPTABLE`, `TOO_DARK`, `TOO_BRIGHT`).
4. **Head Pose**: Absolute pitch, yaw, and roll vs maximum allowed thresholds (default 20° pitch, 25° yaw, 15° roll).
5. **Occlusion Heuristic**: Anthropometric ratio consistency between eyes and mouth.
6. **Landmark Plausibility**: Geometric consistency checks ($x_{\text{left\_eye}} < x_{\text{right\_eye}}$, $y_{\text{eyes}} < y_{\text{nose}} < y_{\text{mouth}}$).
7. **Detector Confidence**: Raw detector confidence score.

**Hard Gating**: If any critical parameter fails (e.g. blur < threshold, size < 48px, extreme pose), `is_usable` is strictly set to `False`. Only usable faces are propagated to downstream recognition.

### 5. Adaptive Cadence Scheduling & Bounded Cache
To maintain 30 FPS across 30+ students on modest hardware:
- `TrackFaceCache` maintains up to 15 highest-quality observations per track.
- `FaceProcessingScheduler` adaptively adjusts processing interval:
  - New tracks or tracks with < 5 usable observations are evaluated every 2 frames.
  - Confirmed tracks that have already accumulated sufficient high-quality evidence are throttled to every 15 frames for periodic maintenance.
- Stale tracks are evicted upon tracker expiration.

### 6. Strict Decoupling & Scoping
- `TrackId != StudentId`: Track IDs are ephemeral vision tracking IDs scoped to a camera and session.
- No face recognition, embeddings, student identification, or attendance marking is performed in Phase 4.

## Consequences
- High processing throughput: Targeted ROI detection reduces inference area by 85–90% compared to full 1080p scanning.
- Robust quality gate: Prevents corrupted or low-quality face crops from polluting downstream liveness and embedding spaces.
- Full modularity: Swappable SCRFD and YuNet providers without pipeline modifications.
