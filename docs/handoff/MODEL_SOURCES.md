# 模型来源与固定身份

GitHub Release `models-fp32-v1` 的模型包清单与服务严格清单是两层不同证据：

- `MODEL_RELEASE_MANIFEST.json` 记录 Release 内容、来源 URL、字节数和许可证归属；
- `assets/models/extracted/MODEL_MANIFEST.json` 是服务启动时实际执行的 SHA-256 门禁。

当前正式链路只需要六个模型文件，合计 `1,239,784,776` 字节。模型包不包含 INT8、CAM++ 或历史 A/B 文件，避免接收方误把不同模型的结果混报。

稳定官方来源：

- `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-2024-03-09.tar.bz2`
- `https://github.com/k2-fsa/sherpa-onnx/releases/download/punctuation-models/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12.tar.bz2`
- `https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2`
- `https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx`
- `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx`

Release 包内保留 Sherpa-ONNX/3D-Speaker 的 Apache-2.0 以及 Pyannote/Silero 的 MIT 文本。最终商业发布仍应由权利人复核模型卡、NOTICE、训练数据与适用地区要求。
