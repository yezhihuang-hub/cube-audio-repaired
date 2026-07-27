# 模型来源与固定身份

## 1. 运行清单

`assets/models/extracted/MODEL_MANIFEST.json` 是服务启动时执行的唯一模型合同。当前共 11 个 `required=true` 文件：

- 8 个 Sherpa Qwen3-ASR-0.6B FP32 ONNX/Tokenizer 文件；
- 1 个 Pyannote segmentation 文件；
- 1 个 ERes2Net-Large speaker embedding 文件；
- 1 个 Silero VAD 文件。

文件大小与 SHA-256 以清单为准。安装脚本和 `/avs/ready` 都不能跳过该门禁。

## 2. Qwen3-ASR FP32

- 上游模型：`Qwen/Qwen3-ASR-0.6B`
- 官方代码与许可：`https://github.com/QwenLM/Qwen3-ASR`，Apache-2.0
- Sherpa 导出说明：`https://k2-fsa.github.io/sherpa/onnx/qwen3-asr/export.html`
- ONNX 转换项目：`https://github.com/Wasser1462/Qwen3-ASR-onnx`
- 固定下载仓库：`https://modelscope.cn/models/zengshuishui/Qwen3-ASR-onnx`
- 固定 revision：`9c182309f7bb075f241424441add9e16c5086dfb`
- 固定子目录：`model_0.6B`
- 精度/格式：FP32 ONNX external data

Sherpa 官方文档明确把上述 ModelScope 目录列为 0.6B FP32 下载位置。项目安装器仍会逐文件核对大小与 SHA-256，不以可变的 `master` 内容代替固定 revision。

Qwen3-ASR 官方模型和代码以 Apache-2.0 发布。仓库在 `THIRD_PARTY_LICENSES/Qwen3-ASR-Apache-2.0-NOTICE.txt` 中记录来源，并随附 Apache-2.0 正文。再分发 ONNX 转换件时还应保留转换项目和下载仓库自身提供的 NOTICE/归属信息。

## 3. 说话人配套模型

- Pyannote segmentation：`https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2`
- ERes2Net-Large：`https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx`
- Silero VAD：`https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx`

对应许可文本保存在 `THIRD_PARTY_LICENSES/`。最终商业发布仍应由权利人复核模型卡、NOTICE、训练数据来源和适用地区要求。

## 4. 旧 Release 的边界

GitHub Release `models-fp32-v1` 的 `MODEL_RELEASE_MANIFEST.json` 只证明旧 ZIP 的内容与来源；它不是当前 11 文件运行合同。旧 ZIP 只作为 Pyannote、ERes2Net 和 Silero 的 legacy support source，Paraformer 与标点模型不进入当前正式链路。
