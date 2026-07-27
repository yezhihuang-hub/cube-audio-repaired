# Current model root

The production runtime is **Sherpa-ONNX + Qwen3-ASR-0.6B FP32**. Git stores only `MODEL_MANIFEST.json`; model weights are installed separately.

The manifest requires exactly 11 runtime files:

- eight Qwen3-ASR FP32 ONNX/tokenizer files under `sherpa-onnx-qwen3-asr-0.6B-fp32/model_0.6B/`;
- Pyannote segmentation;
- ERes2Net-Large speaker embedding;
- Silero VAD.

Install with `setup-models.ps1` on Windows or `setup-models.sh` on Linux, then run:

```text
python scripts/verify_models.py
```

`cube-audio-models-fp32-v1.zip` is a legacy support source only. The installers use its Pyannote, ERes2Net and Silero files but ignore its Paraformer and punctuation files. The pinned Qwen ONNX files come from ModelScope `zengshuishui/Qwen3-ASR-onnx`, revision `9c182309f7bb075f241424441add9e16c5086dfb`.

Do not disable strict hashes or substitute INT8/1.7B files while citing the FP32 acceptance results. Qwen3-ASR is Apache-2.0; model sources and third-party licenses are documented in `docs/handoff/MODEL_SOURCES.md` and `THIRD_PARTY_LICENSES/`.
