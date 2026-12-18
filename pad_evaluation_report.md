# Passive Presentation Attack Detection (PAD) — Evaluation Report

**Date Generated**: 2026-09-05 09:08:31 UTC  
**Model**: MiniFASNet V2 (Depthwise Separable CNN + Fourier Auxiliary Supervision)  
**Input Dimensions**: 80×80 BGR, Scale Factor: 2.7×  
**Preprocessing**: Unnormalized `float32` [0.0, 255.0] with Aspect-Ratio Preserving Boundary Shifting  
**Dual-Signal Providers**: `MiniFASNetPadProvider` (primary deep learning) + `TexturePadProvider` (secondary classical CV)  

---

## 1. Summary Performance Across Test Conditions

| Condition | Evaluations | Mean Live | Median Live | Std Dev | Mean Spoof | % LIVE | % SPOOF | % UNCERTAIN | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **genuine_sample** | 1 | 0.961 | 0.961 | 0.000 | 0.039 | **100.0%** | **0.0%** | 0.0% | 21.5 |
| **spoof_sample** | 2 | 0.000 | 0.000 | 0.000 | 1.000 | **0.0%** | **50.0%** | 0.0% | 38.9 |

---

## 2. Security Decision Policy Compliance

- **Fail-Closed Principle**: Enforced. Inconclusive or quality-gated faces result in `UNCERTAIN` or `INSUFFICIENT_QUALITY`, never `LIVE`.
- **Quality vs Liveness Separation**: Enforced. Quality assesses observability; PAD assesses biometric authenticity.
- **Multi-Track Isolation**: Enforced. PAD results and cached states are bound strictly to `track_id` with monotonic expiration.

## 3. Detailed Inference Log (Sample First 20)

| Time | Condition | Track | Size | Quality | Yaw / Pitch | Logits [P, L, R] | Live Score | Spoof Score | Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 09:08:31 | spoof_sample | 1 | 193x249 | unusable (0.76) | -45°/-3° | [] | 0.000 | 1.000 | **insufficient_quality** |
| 09:08:31 | spoof_sample | 1 | 209x313 | excellent (0.95) | -3°/-2° | [-3.8, -1.7, 5.6] | 0.001 | 0.999 | **presentation_attack** |
| 09:08:31 | genuine_sample | 1 | 178x241 | excellent (0.97) | +22°/-2° | [-4.8, 6.5, -1.7] | 0.961 | 0.039 | **bona_fide** |
