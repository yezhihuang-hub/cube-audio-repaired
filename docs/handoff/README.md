# 交付导航

这是 `cube-audio-repaired 0.4.0` 的接收、复核和服务器迁移入口。仓库不携带公开测试集原始数据；全精度运行模型通过同一 GitHub 仓库的 Release 提供，由安装脚本下载后按固定 SHA-256 校验。Linux Docker 的 CPython 3.11 依赖另由固定 wheelhouse Release 提供；它解决 Python 包出口受限，不等于基础镜像和系统包也能完全离线安装。

建议按以下顺序阅读：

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

历史阶段的完整过程记录位于仓库 `reports/`。其中早期报告是当时的阶段快照；当前最终口径以本目录、根 `README.md` 和版本 `0.4.0` 源码为准。
