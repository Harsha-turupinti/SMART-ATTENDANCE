# MiniFASNet V2 Anti-Spoofing Model

## Model Information

- **Architecture**: MiniFASNet V2 (Depthwise-Separable CNN + FT Auxiliary Loss)
- **Input**: 80×80 BGR, scale factor 2.7×
- **Output**: 3-class softmax [spoof_print, live, spoof_replay]
- **Size**: ~1.8MB (FP32 ONNX), ~600KB (INT8 quantized)
- **License**: MIT (code), open-source (model weights)

## Source

Original repository: [minivision-ai/Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing)

ONNX exports:
- [garciafido/minifasnet-v2-anti-spoofing-onnx](https://huggingface.co/garciafido/minifasnet-v2-anti-spoofing-onnx)
- [facenox/face-antispoof-onnx](https://github.com/facenox/face-antispoof-onnx)

## Download

Run the download script:

```bash
python scripts/download_pad_model.py
```

Or manually place the ONNX model file in this directory with one of these names:
- `2.7_80x80_MiniFASNetV2.onnx`
- `MiniFASNetV2.onnx`
- `minifasnet_v2.onnx`
- `anti_spoof_model.onnx`

## Fallback Behavior

If no model file is present, the PAD subsystem will return `UNCERTAIN` for
all faces. This is a **fail-closed** security design — the system will
never classify a face as LIVE without a functioning model.
