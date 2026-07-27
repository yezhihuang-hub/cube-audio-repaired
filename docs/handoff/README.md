# 交付导航

这是 `cube-audio-repaired` 的接收、复核和服务器迁移入口。当前 ASR 已直接替换为固定 revision 的 Qwen3-ASR-0.6B，旧 Paraformer 不再进入运行链路；Pyannote、ERes2Net 和 Silero 继续提供说话人能力。仓库不携带模型权重或公开测试集原始数据，安装脚本会下载/复制模型并按固定 SHA-256 校验。Qwen 版本的 Docker 构建需要新的 PyTorch/Transformers 依赖，历史 wheelhouse 不能当作当前完整离线包。

接手服务器时直接阅读：

1. [Qwen3-ASR 直接替换与 AIOS 联调交接](09_Qwen3_ASR直接替换与AIOS联调交接.md)
2. [全工程总结、当前进展与服务器接手测试指南（Qwen 改造前历史总览）](08_全工程总结与服务器接手测试指南.md)

需要追溯细节时再按以下顺序阅读：

1. [原项目问题与当前修复完整解析](01_原项目问题与当前修复完整解析.md)
2. [当前完整链路与原版差异](02_当前完整链路与原版差异.md)
3. [真实测试结果与简单复验](03_真实测试结果与简单复验.md)
4. [模型恢复与 Windows 安装](04_模型恢复与Windows安装.md)
5. [Linux、Docker 与服务器迁移](05_Linux_Docker与服务器迁移.md)
6. [能力边界、安全、隐私与许可证](06_能力边界_安全隐私与许可证.md)
7. [接收方签收清单](07_接收方签收清单.md)
8. [Linux CPython 3.11 wheelhouse 说明](LINUX_WHEELHOUSE_NOTES.md)
9. [模型 Release 说明](MODEL_RELEASE_NOTES.md)
10. [GitHub 公开发布与远端回拉验收](../../reports/15_GitHub公开发布与远端回拉验收.md)
11. [Qwen3-ASR 直接替换与 AIOS 兼容验收](../../reports/16_Qwen3_ASR直接替换与AIOS兼容验收.md)

历史阶段的完整过程记录位于仓库 `reports/`。其中早期报告是当时的阶段快照；若模型、命令或测试数量冲突，以第 09 份 Qwen 交接、阶段 16 报告和当前源码为准。
