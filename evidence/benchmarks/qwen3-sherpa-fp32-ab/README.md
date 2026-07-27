# Qwen3-ASR FP32 同机 A/B 与验收记录

测试日期：2026-07-28

本目录保存同一台 32 逻辑核 Windows 机器、同一份 AISHELL-1 官方 test
数据上的直接 ASR A/B 记录。三个 100 条测试均采用：

- 按 `SHA-256(utterance_id)` 升序选择相同的 100 条音频；
- 16 kHz 单声道原始 WAV；
- `language=zh-CN`、不传热词；
- FP32 权重、CPU、8 个推理线程、`batch_size=1`；
- NFKC、ASCII 小写并删除 Unicode 空白和标点后计算 micro CER；
- 加载耗时与解码耗时分开统计。

## 100 条主结果

| 后端 | 模型 | CER | 错误数 / 参考字符 | RTF | 首次模型初始化 |
|---|---|---:|---:|---:|---:|
| Sherpa-ONNX | Qwen3-ASR-0.6B FP32 | 1.8024% | 27 / 1498 | 0.2498 | 4.15s |
| Transformers | Qwen3-ASR-0.6B FP32 | 1.8692% | 28 / 1498 | 0.3983 | 5.77s |
| Sherpa-ONNX | Qwen3-ASR-1.7B FP32 | 1.4019% | 21 / 1498 | 0.5583 | 19.08s |

这些是固定 100 条子集结果，不应冒充 AISHELL-1 全量官方成绩。它们足以用于本工程
三种运行时的受控比较，但正式服务器切换后仍需跑旧 AIOS 合同测试和长音频复验。

## 线程扫描

线程扫描使用相同排序的前 10 条、共 43.344 秒音频。4、16、32 线程来自各自的
10 条 JSON；8 线程值由两份 100 条主结果中前 10 条记录的延迟和重算得到。32 线程
并不等于更快：

| 模型 | 4 线程 RTF | 8 线程 RTF | 16 线程 RTF | 32 线程 RTF |
|---|---:|---:|---:|---:|
| 0.6B FP32 | 0.321 | 0.263 | **0.235** | 0.430 |
| 1.7B FP32 | 0.776 | 0.600 | **0.557** | 0.876 |

16 线程是本机这组扫描中的最佳值；服务器需要按相同方法复验，不能只凭逻辑核数配置。

## 文件

- `sherpa-0.6b-fp32-aishell100.json`
- `transformers-0.6b-fp32-aishell100.json`
- `sherpa-1.7b-fp32-aishell100.json`
- `sherpa-0.6b-thread{4,16,32}-aishell10.json`
- `sherpa-1.7b-thread{4,16,32}-aishell10.json`
- `alimeeting-32s-ab.json`
- `hotword-http-ab.json`
- `final-http-contract-smoke.json`
- `server-192.168.3.146-cutover.json`

三份 AISHELL 100 条 JSON 和六份线程扫描 JSON 包含选择规则、模型路径、线程数、
时长、错误计数和逐条转写。`alimeeting-32s-ab.json` 是固定双人片段的派生对比摘要，
包含官方源文件指纹、通道、裁剪指纹、共享分段、错误计数和转写。
`hotword-http-ab.json` 保存热词效果的派生转写、CER 与 HTTP 状态，不包含原始响应键，
不能单独作为字段合同证据；字段白名单由独立的 `final-http-contract-smoke.json` 记录。
`server-192.168.3.146-cutover.json` 保存正式服务器 canary、切换、外部 HTTP、
Docker 网络和回滚点摘要，不保存密码、原始音频或完整业务响应。
