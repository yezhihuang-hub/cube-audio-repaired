# models-fp32-v1

这是 `cube-audio-repaired 0.4.0` 在 Windows CPU 上已验收、供 Linux CPU 迁移复验使用的全精度模型链路。Linux/Docker 仍须在接收方机器执行 smoke，不能引用 Windows 结果冒充容器验收。

- Release 资产：`cube-audio-models-fp32-v1.zip`
- ZIP 字节数：`1,148,396,221`
- ZIP SHA-256：`5c6e41d3bccdb4cae4e9643665f8702387277b11a78e3f634e7d21e8a1e69fea`
- 解压后必需模型总字节数：`1,239,784,776`
- 服务严格清单：`assets/models/extracted/MODEL_MANIFEST.json`

模型包包含：

1. Paraformer 中文 ASR FP32 模型与 tokens；
2. 中英标点恢复 FP32 模型；
3. Pyannote segmentation 3.0 FP32 模型；
4. 3D-Speaker ERes2Net-Large 声纹 FP32 模型；
5. Silero VAD 模型；
6. 每个文件的来源、大小、SHA-256 与第三方许可证文本。

模型包不包含 INT8、历史 CAM++、公开测试集、私人音频或声纹库。安装时不要手工挑文件；在仓库根执行：

```powershell
.\setup-windows.ps1
.\quick-smoke.ps1
```

Linux 使用：

```bash
./setup-models.sh
.venv/bin/python scripts/verify_models.py
```

Linux 脚本使用 `scripts/extract_model_archive.py` 安全归一化 ZIP 中来自 Windows 的路径分隔符，并拒绝绝对路径、目录穿越、重复归一化路径、符号链接和加密成员。安装脚本先验证整个 ZIP 的固定大小与 SHA-256，再验证六个运行文件；任何一层不匹配都会中止，不会把损坏文件静默替换到正式模型目录。完整来源与许可证说明见 [MODEL_SOURCES.md](MODEL_SOURCES.md) 和 [能力边界、安全、隐私与许可证](06_能力边界_安全隐私与许可证.md)。
