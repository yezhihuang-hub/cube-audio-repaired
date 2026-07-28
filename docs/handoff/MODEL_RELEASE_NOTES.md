# models-fp32-v1：legacy support source

`cube-audio-models-fp32-v1.zip` 是早期 0.4.0 阶段发布的模型资产，当前保留它只是为了复用三个说话人配套模型，**不是 Sherpa Qwen3-ASR FP32 的完整模型包**。

- Release 资产：`cube-audio-models-fp32-v1.zip`
- ZIP 字节数：`1,148,396,221`
- ZIP SHA-256：`5c6e41d3bccdb4cae4e9643665f8702387277b11a78e3f634e7d21e8a1e69fea`
- 当前用途：legacy support source

当前安装器只会从该包读取：

1. `sherpa-onnx-pyannote-segmentation-3-0/model.onnx`
2. `3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx`
3. `silero_vad.onnx`

包内 Paraformer、`tokens.txt` 与 CT-Transformer 标点文件是历史内容，不会被安装进当前正式运行清单。

当前正式运行还需要固定 revision 的八个 Sherpa Qwen3-ASR-0.6B FP32 ONNX/Tokenizer 文件。二者合并后，由 `assets/models/extracted/MODEL_MANIFEST.json` 对恰好 11 个必需文件执行大小与 SHA-256 校验。

Linux 离线安装示例：

```bash
MODEL_ARCHIVE=/home/cube/cube-audio-models-fp32-v1.zip \
SHERPA_QWEN3_ASR_SOURCE_DIR=/home/cube/Qwen3-ASR-onnx/model_0.6B \
SHERPA_QWEN3_ASR_LOCAL_FILES_ONLY=1 \
./setup-models.sh
```

Windows 离线安装示例见 [04_模型恢复与Windows安装.md](04_模型恢复与Windows安装.md)。Qwen3-ASR 官方模型与代码采用 Apache-2.0；来源和许可见 [MODEL_SOURCES.md](MODEL_SOURCES.md) 与仓库 `THIRD_PARTY_LICENSES/`。
