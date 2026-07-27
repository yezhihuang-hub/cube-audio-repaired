# 交付导航

这是 `cube-audio-repaired` 的接收、复核和服务器迁移入口。当前正式 ASR 是 **Sherpa-ONNX 1.13.4 + Qwen3-ASR-0.6B FP32 ONNX**，旧 Paraformer 与 Transformers 不进入默认运行链路；Pyannote、ERes2Net 和 Silero 继续提供说话人能力。正式清单包含 11 个必需文件，安装脚本从固定来源下载或从本地目录复制，并逐文件校验大小与 SHA-256。基础镜像和默认 Python 依赖不包含 PyTorch/Transformers。Qwen3-ASR 官方模型和代码采用 Apache-2.0。

接手服务器时直接阅读：

1. [AIOS 部署与调用（当前唯一操作入口）](../../AIOS_部署调用.md)
2. [Linux、Docker 与服务器迁移](05_Linux_Docker与服务器迁移.md)
3. [模型恢复与 Windows 安装](04_模型恢复与Windows安装.md)
4. [阶段 17：Sherpa Qwen3-ASR FP32 迁移与 A/B 验收](../../reports/17_Sherpa_Qwen3_FP32迁移与A-B验收.md)

需要追溯细节时再按以下顺序阅读：

1. [原项目问题与当前修复完整解析（历史阶段快照）](01_原项目问题与当前修复完整解析.md)
2. [当前完整链路与原版差异（历史阶段快照）](02_当前完整链路与原版差异.md)
3. [真实测试结果与简单复验](03_真实测试结果与简单复验.md)
4. [模型来源与固定身份](MODEL_SOURCES.md)
5. [模型 Release 与 legacy support source 说明](MODEL_RELEASE_NOTES.md)
6. [能力边界、安全、隐私与许可证](06_能力边界_安全隐私与许可证.md)
7. [接收方签收清单](07_接收方签收清单.md)
8. [Linux CPython 3.11 wheelhouse 说明](LINUX_WHEELHOUSE_NOTES.md)
9. [全工程总结与服务器接手指南（历史阶段快照）](08_全工程总结与服务器接手测试指南.md)
10. [Qwen3-ASR 旧 Transformers 联调交接（历史阶段快照）](09_Qwen3_ASR直接替换与AIOS联调交接.md)
11. [阶段 16：旧 Transformers 兼容验收（历史阶段快照）](../../reports/16_Qwen3_ASR直接替换与AIOS兼容验收.md)

历史阶段的完整过程记录位于仓库 `reports/`。若模型、镜像名、端口、命令或测试数量冲突，以根目录 [`AIOS_部署调用.md`](../../AIOS_部署调用.md)、阶段 17 报告、`assets/models/extracted/MODEL_MANIFEST.json` 和当前源码为准。
