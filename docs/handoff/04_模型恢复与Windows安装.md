# 模型恢复与 Windows 安装

## 1. 模型交付方式

源码仓库保持轻量；同一 GitHub 项目的 `models-fp32-v1` Release 提供当前正式全精度模型包。模型包只包含当前运行所需的六个文件、严格清单、来源/许可证说明，不携带 INT8 和历史 CAM++ A/B 模型。

正式最小集合共 `1,239,784,776` 字节：

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `sherpa-onnx-paraformer-zh-2024-03-09/model.onnx` | 822641426 | `ed302fb061dcb65655b5240f5f8cd18d6d6c2f5c2b5cb63184d413d728bc1ec4` |
| `.../tokens.txt` | 75354 | `6c0e3b35cece259829e6cb5b8d90d13db88f61ea3a2953d11898e4b2bfd7a2e2` |
| `sherpa-onnx-punct-.../model.onnx` | 294372519 | `e93593a6dbd69a07f8734ef269dbe861a379755f8d1c8354719432116f2c44bd` |
| `sherpa-onnx-pyannote-segmentation-3-0/model.onnx` | 5992913 | `220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079` |
| `3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx` | 116058710 | `19547e85b6c14ec44b8add4e7cb9ce353c7e995d4f1c9ffd408176ac3a2d6895` |
| `silero_vad.onnx` | 643854 | `9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6` |

## 2. Windows 一键安装

前置条件：64 位 Python 3.11、Git。克隆后在 PowerShell 执行：

```powershell
git clone https://github.com/yezhihuang-hub/cube-audio-repaired.git
Set-Location .\cube-audio-repaired
.\setup-windows.ps1
```

脚本创建 `.venv`、安装固定依赖、从项目 Release 下载模型包、验证压缩包和六个模型 SHA，并从 `.env.example` 创建本机 `.env`。随后运行：

```powershell
.\quick-smoke.ps1
.\start-product.ps1
```

网页地址为 `http://127.0.0.1:8088/`；Swagger 为 `/docs`。

## 3. 已有模型目录时

若从验收机或单独模型盘得到 `assets/models/extracted`，可不下载 Release：

```powershell
.\restore-models.ps1 -SourceModelRoot 'E:\cube-audio-models\extracted'
.\.venv\Scripts\python.exe .\scripts\verify_models.py
```

脚本只恢复当前正式六文件，并在复制前后校验字节数与 SHA。目标存在但内容错误时默认拒绝覆盖；只有人工确认目标后才使用 `-ReplaceCorrupt`。

## 4. 不允许的“快捷方式”

- 不设置 `MODEL_HASH_STRICT=0`；
- 不把 `ASR_MODEL_FILE` 改为 int8 后继续引用全精度 CER/RTF；
- 不把 ERes2Net-Large 换成 CAM++ 后继续引用当前 EER；
- 不使用历史 `src/Dockerfile` 的旧 OBS/CAM++ 下载链路；
- 不只检查“目录非空”，最终以 `/avs/ready` 的 verified 状态及 ASR/声纹 SHA 为准。

## 5. 官方来源

- Paraformer：Sherpa-ONNX `asr-models` Release 的 `sherpa-onnx-paraformer-zh-2024-03-09.tar.bz2`；上游模型页面为 [ModelScope Paraformer-large](https://www.modelscope.cn/models/iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8358-tensorflow1/summary)，Apache-2.0。
- 标点：[Sherpa-ONNX 官方示例下载](https://github.com/k2-fsa/sherpa-onnx/blob/master/nodejs-addon-examples/README.md)；上游 [CT-Transformer 标点模型](https://modelscope.cn/models/iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch/summary)，Apache-2.0。
- Pyannote segmentation：[Sherpa-ONNX speaker diarization](https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/index.html)；上游 `pyannote/segmentation-3.0` 为 MIT。
- ERes2Net-Large：[3D-Speaker](https://github.com/modelscope/3D-Speaker) 与 Sherpa-ONNX `speaker-recongition-models` Release，Apache-2.0。
- Silero VAD：[Silero VAD](https://github.com/snakers4/silero-vad)，MIT。
- ONNX 转换/运行框架：[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)，Apache-2.0。

完整第三方说明随模型 Release 和仓库 `docs/handoff/06_能力边界_安全隐私与许可证.md` 一起提供。

