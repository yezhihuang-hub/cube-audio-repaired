# 模型恢复与 Windows 安装

## 1. 当前模型合同

当前正式链路是 **Sherpa-ONNX + Qwen3-ASR-0.6B FP32 ONNX**，不再以 Paraformer、Hugging Face Transformers 或 `model.safetensors` 作为默认 ASR。

`assets/models/extracted/MODEL_MANIFEST.json` 是唯一运行清单，共 11 个必需文件：

- Qwen3-ASR FP32 ONNX：`conv_frontend.onnx`、`encoder.onnx`、`encoder.onnx.data`、`decoder.onnx`、`decoder.onnx.data`；
- Qwen tokenizer：`merges.txt`、`tokenizer_config.json`、`vocab.json`；
- 说话人配套模型：Pyannote segmentation、ERes2Net-Large speaker embedding、Silero VAD。

Qwen 转换件固定为 ModelScope `zengshuishui/Qwen3-ASR-onnx` revision `9c182309f7bb075f241424441add9e16c5086dfb` 下的 `model_0.6B`。Qwen3-ASR 官方模型与代码采用 Apache-2.0；固定来源、哈希和第三方许可见 [MODEL_SOURCES.md](MODEL_SOURCES.md) 与仓库 `THIRD_PARTY_LICENSES/`。

## 2. 联网一键安装

前置条件是 64 位 Python 3.11。PowerShell 中执行：

```powershell
Set-Location D:\path\to\cube-audio-repaired
.\setup-windows.ps1
```

脚本会：

1. 建立 `.venv` 并安装正式基础依赖；
2. 安装 Pyannote、ERes2Net 和 Silero；
3. 从固定 revision 安装八个 Sherpa Qwen3-ASR 文件；
4. 对当前 11 文件执行大小和 SHA-256 校验。

正式基础依赖不含 PyTorch、Transformers 或 Hugging Face Hub。

## 3. 离线安装

旧的 `cube-audio-models-fp32-v1.zip` 只作为 **legacy support source** 使用。安装器只从中读取 Pyannote、ERes2Net 和 Silero；包内 Paraformer、tokens 与标点模型不会进入当前运行链路。还必须另行准备完整的 `model_0.6B` 目录。

```powershell
.\setup-windows.ps1 `
  -ModelArchive 'D:\models\cube-audio-models-fp32-v1.zip' `
  -SherpaSourceDir 'D:\models\Qwen3-ASR-onnx\model_0.6B' `
  -LocalFilesOnly
```

若三个配套模型已按正式相对路径放在一个目录，也可不用旧 ZIP：

```powershell
.\setup-windows.ps1 `
  -SourceModelRoot 'D:\models\cube-audio-support' `
  -SherpaSourceDir 'D:\models\Qwen3-ASR-onnx\model_0.6B' `
  -LocalFilesOnly
```

`cube-audio-support` 必须包含：

```text
sherpa-onnx-pyannote-segmentation-3-0/model.onnx
3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx
silero_vad.onnx
```

## 4. 验证与启动

```powershell
.\.venv\Scripts\python.exe scripts\verify_models.py
.\quick-smoke.ps1
.\start-product.ps1
```

验证通过时会显示 `manifest_contract  True` 与 `passed  True`。若任何文件缺失、大小不符或哈希不符，服务必须保持未就绪，不要关闭严格校验绕过问题。

部署服务器、AIOS 合同测试和回滚步骤以根目录 [AIOS_部署调用.md](../../AIOS_部署调用.md) 为准。
