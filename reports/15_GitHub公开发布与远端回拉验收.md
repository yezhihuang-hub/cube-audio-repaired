# 阶段十五：GitHub 公开发布与远端回拉验收

> 日期：2026-07-20  
> 公开仓库：<https://github.com/yezhihuang-hub/cube-audio-repaired>  
> 模型 Release：<https://github.com/yezhihuang-hub/cube-audio-repaired/releases/tag/models-fp32-v1>  
> 最终远端验收提交：`4d7cc5172558bf30c81f8afe6586e5be49332146`

## 1. 发布方式

最终交付不再制作或约束“小于 1 GB 的迁移包”。Git 仓库只保存源码、网页、测试、报告、指标摘要、严格模型清单和一段公开小样本；六个全精度模型放在同仓库 Release。这样既不把大二进制写进 Git 历史，也允许接收方用标准 clone + setup 流程复现。

公开前暂存区共 144 个文件、约 1.52 MB，最大 Git 文件 177,572 字节；没有 ONNX、`.env`、声纹库、日志、私人问题录音、完整公开测试集或超过 100 MB 的 Git 对象。模型 Release 单资产元数据为：

| 项目 | 结果 |
|---|---:|
| 资产名 | `cube-audio-models-fp32-v1.zip` |
| GitHub 状态 | `uploaded`，非 draft，非 prerelease |
| 字节数 | 1,148,396,221 |
| SHA-256 | `5c6e41d3bccdb4cae4e9643665f8702387277b11a78e3f634e7d21e8a1e69fea` |
| ZIP 成员 | 14 |
| 解压后运行模型 | 6 文件，1,239,784,776 字节 |

## 2. 验收方法

验收没有使用发送目录、原工程虚拟环境或 `-ModelArchive` 本地捷径，而是在一个不存在的新目录执行：

```powershell
git clone https://github.com/yezhihuang-hub/cube-audio-repaired.git fresh-check
Set-Location .\fresh-check
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup-windows.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\quick-smoke.ps1
```

因此本轮同时覆盖 GitHub clone、Python 3.11 自动发现、空 `.venv` 依赖安装、Release 真实下载、ZIP 大小/SHA、模型逐文件哈希、服务启动、HTTP、声纹、联合输出和 WebSocket。

## 3. 首次回拉发现的问题与修复

首次远端下载完整完成后，恢复门禁拒绝了仓库中的 `MODEL_MANIFEST.json`：Git 的 Windows checkout 把 LF 转成 CRLF，使文件从 1,729 字节变为 1,779 字节。这个失败证明严格门禁没有因为“文件名存在”就放行。

修复包含两层：

1. `.gitattributes` 对严格模型清单强制 `eol=lf`；
2. `restore-models.ps1` 先验证 Release 内源清单的固定大小与 SHA，再允许用这个已验证源清单修复目标文本清单；模型二进制仍逐项验证，损坏目标不会被静默接受。

修复提交为 `4d7cc5172558bf30c81f8afe6586e5be49332146`。另用硬链接模型构造了 1,779 字节目标清单回归：脚本将其恢复为 1,729 字节，SHA-256 为 `81c2d7a17df33695bb4b24158c80f91a628b6a74825788b20eae8b0bcd613ec1`，六个模型全部通过。

## 4. 最终远端结果

第二次执行仍从 GitHub Release 下载完整 1.15 GB 资产，并在保留首次失败状态的克隆中成功自修复清单。安装最终输出：

- `pip check`：通过；
- 六个模型：全部 verified；
- `manifest_contract=true`；
- 无服务测试：`118 passed, 5 skipped`，0 failed；五项 skip 正是需要 live URL 的合同项；
- 真实产品 acceptance：6/6，通过；
- ASR SHA：`ed302fb061dcb65655b5240f5f8cd18d6d6c2f5c2b5cb63184d413d728bc1ec4`；
- 声纹 SHA：`19547e85b6c14ec44b8add4e7cb9ce353c7e995d4f1c9ffd408176ac3a2d6895`。

公开样本的实际输出：

```text
普通 ASR：欢迎大家来体验达摩院推出的语音识别模型。
联合识别：[00:00.892–00:05.195] smoke-speaker：欢迎大家来体验达摩院推出的语音识别模型。
实时识别：[00:00.700–00:05.360] smoke-speaker：欢迎大家来体验达摩院推出的语音识别模型。
```

同音频登记后，单声纹 identify 接受 `smoke-speaker`；联合身份分数 `0.9875916737`，实时身份分数 `0.9921473584`，实时 `segment` 在 `session_summary` 之前到达，丢弃段数为 0。这里的同音频分数只证明接口闭环，不是独立身份准确率；正式声纹能力仍以 3D-Speaker 公共 trials EER 和部署现场阈值校准为准。

脱敏机器记录见 `evidence/test-runs/github-remote-smoke-summary.json`。原始 smoke 目录含完整 embedding 和本地路径，因此按隐私规则不上传。

## 5. 当前可签收与边界

可以签收：公开仓库可克隆；模型 Release 可下载；Windows CPU 空环境路径可恢复；模型哈希、普通 ASR、登记/identify、联合命名和停顿级实时 WebSocket 全链路通过。

不能扩大表述：Linux/Docker 尚未在本机真实构建；复杂远场重叠多人仍是明确精度边界；默认声纹阈值不是部署校准结论；项目源码仍缺权利人确认的顶层 LICENSE，公开可见不等于自动授予复用或商用许可。
