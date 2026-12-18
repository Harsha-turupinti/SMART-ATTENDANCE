# ADR-005: Passive Liveness / Presentation Attack Detection (PAD)

**Status**: Accepted  
**Date**: 2026-09-05  
**Phase**: 5  

## Context

Phase 4 established face detection and quality assessment. Without liveness detection, the system is vulnerable to presentation attacks:
- **Print attacks**: Holding a printed photo in front of the camera
- **Replay attacks**: Playing a video on a screen in front of the camera
- **3D mask attacks**: Using a silicone or latex mask (out of scope for Phase 5)

Phase 5 introduces **passive** PAD — single-frame analysis requiring no user interaction.

## Decision

### Dual-Signal Architecture

We implement two complementary passive PAD signal providers:

1. **MiniFASNet V2 (Deep Learning Primary Signal)**
   - Architecture: Depthwise-Separable CNN with Fourier Transform auxiliary loss
   - Input: 80×80 BGR, 2.7× scale crop around face center
   - Output: 3-class softmax [spoof_print, live, spoof_replay]
   - Latency: ~3–8ms on CPU
   - Source: Silent-Face-Anti-Spoofing (MIT license)

2. **Texture Analysis (Classical CV Secondary Signal)**
   - LBP histogram entropy (micro-texture richness)
   - FFT moiré detection (screen replay artifacts)
   - Color distribution analysis (saturation/hue abnormality)
   - Zero deep learning dependencies
   - Latency: ~1–3ms on CPU

### Fail-Closed Security Model

The system follows strict fail-closed principles:
- Model unavailable → UNCERTAIN (never LIVE)
- Inference exception → ERROR (never LIVE)
- Score in uncertainty zone → UNCERTAIN
- Signal disagreement → UNCERTAIN
- High-confidence SPOOF in any signal → overrides to SPOOF

### Integration with Existing Architecture

Phase 5 implements the existing `LivenessSignalProvider` and `LivenessProvider` interfaces defined in Phase 0. No structural pipeline changes are required.

## Alternatives Considered

| Alternative | Reason Rejected |
|---|---|
| CDCN (Central Difference) | 256×256 input, ~25–40ms latency, too heavy for real-time |
| FAS-Swin-Tiny (Transformer) | ~100MB model, ~60–120ms, research-only license |
| LBP-only (no deep learning) | Insufficient accuracy for production security requirements |
| MiniFASNet-only (no texture) | Single model can't catch all attack types; defense in depth preferred |

## Consequences

- **Positive**: Real-time PAD with <10ms total latency, defense in depth
- **Positive**: Graceful degradation when model is absent
- **Positive**: Clean integration with zero pipeline changes
- **Negative**: MiniFASNet has limited 3D mask detection (addressed in Phase 7)
- **Negative**: Threshold calibration requires real classroom data
- **Risk**: LBP texture scoring needs validation against diverse lighting conditions

## Future Phases

- Phase 6: Temporal PAD (multi-frame analysis, video replay detection)
- Phase 7: Active Challenge (head turn, nod, smile for ambiguous cases)
- Phase 9: Evidence Fusion (combines PAD + recognition + quality signals)
