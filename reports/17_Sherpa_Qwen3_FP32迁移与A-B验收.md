# Sherpa Qwen3-ASR FP32 迁移与 A/B 验收

日期：2026-07-28

## 结论

正式默认选择 **Sherpa-ONNX + Qwen3-ASR-0.6B FP32**。

不选择 INT8。Qwen3-ASR-1.7B FP32 已验证可运行，直接 ASR RTF 为 0.558、低于 1，
且在固定 100 条子集上更准；但其解码 RTF 是 0.6B FP32 的约 2.23 倍。为了给当前
纯 CPU 的多人分离、长音频和并发请求保留余量，本轮不把 1.7B 设为默认。1.7B
不进入本轮正式模型包，仅保留完整测试记录；以后若需要高精度档，应在服务器完成
长音频与并发复验，并另行建立模型清单和部署配置。

## 保持不变的产品与 AIOS 合同

- `POST /avs/audio/v1/recognition`
- 原有 `file`、`hotwords`、`language` 表单参数
- `diarize=true` 时的说话人区分
- 由 VAD / 说话人分离片段提供的毫秒级起止时间
- AIOS 返回外壳：`code`、`message`、`data`
- `data[]`：`key`、`text`、`start`、`end`、`sentence_info`
- `sentence_info[]`：`text`、`start`、`end`、`spk`
- 长音频分段、聚合、请求关联、超时和错误传播
- 声纹登记、验证、识别及网页入口

Qwen3-ASR 本身暂不提供词级时间戳；本项目对外时间段原本就来自 Sherpa 的
VAD / diarization，因此不会改变旧 AIOS 时间戳语义。

## 新链路

```text
上传音频
  → ffmpeg 归一化为 16 kHz 单声道
  → Sherpa Silero VAD
  → Sherpa Pyannote segmentation
  → Sherpa ERes2Net speaker embedding
  → Sherpa FastClustering
  → 按说话人片段切分/合并
  → Sherpa OfflineRecognizer(Qwen3-ASR-0.6B FP32)
  → 原结果聚合
  → 原 AIOS JSON
```

热词不是识别后的字符串替换。每个请求把逗号分隔的词表写入该请求自己的
Qwen3 stream option，参与模型解码；请求结束即丢弃，不进入下一次请求。

## 同机 A/B

### AISHELL-1 固定 100 条子集

三个测试使用同一音频、同一顺序、同一规范化、CPU 8 线程和 `batch_size=1`。

| 后端 | 模型 | CER | S / D / I | RTF | 首次模型初始化 |
|---|---|---:|---:|---:|---:|
| Sherpa-ONNX | 0.6B FP32 | **1.8024%** | 24 / 2 / 1 | **0.2498** | 4.15s |
| Transformers | 0.6B FP32 | 1.8692% | 26 / 1 / 1 | 0.3983 | 5.77s |
| Sherpa-ONNX | 1.7B FP32 | **1.4019%** | 17 / 2 / 2 | 0.5583 | 19.08s |

在这 100 条上，Sherpa 0.6B 相比当前 Transformers 0.6B：

- 在该子集净少 1 个字符错误；
- RTF 从 0.3983 降至 0.2498；
- 同条件解码速度约为 1.59 倍。

这只是确定性 100 条子集，不是 AISHELL-1 全量官方成绩，不能据此宣称普遍准确率
领先。原始逐条结果位于
`evidence/benchmarks/qwen3-sherpa-fp32-ab/`。

### 32 秒 AliMeeting 双人片段

官方远场 `Eval_Ali/Eval_Ali_far/audio_dir/R8001_M8004_MS801.wav` 的 0 号通道，
裁剪 5–37 秒。两种 ASR 后端复用同一上游说话人分段和同一 `num_speakers=2`：

| 后端 | 说话人数 | 片段数 | 参考 CER | 本地链路 RTF |
|---|---:|---:|---:|---:|
| Sherpa 0.6B FP32 | 2 | 3 | 9.27% | 0.568 |
| Transformers 0.6B FP32 | 2 | 3 | 9.93% | 0.735 |

由于下游 ASR 复用同一上游分段，两次的说话人数和时间边界一致；这不是两次独立的
说话人分离效果对比。ASR 文字有少量差异，Sherpa 在该样本少 1 个字符错误，但单样本
不能证明总体领先。源文件、通道、裁剪区间与 SHA-256 见
`evidence/benchmarks/qwen3-sherpa-fp32-ab/alimeeting-32s-ab.json`。

### 热词与 HTTP 合同

首次真实 HTTP 测试暴露并修复了一个错误：Qwen3 不能把热词作为
`create_stream(hotwords=...)` 的 contextual-bias 参数，而应创建普通 stream 后调用
`stream.set_option("hotwords", value)`。

修复后：

- 热词效果 A/B 中，有热词、无热词交替的连续请求均为 HTTP 200；
- 独立最终 HTTP smoke 的有/无热词请求均为 200，合同校验器确认最外层、音频层和
  句子层字段与旧 AIOS 白名单精确一致；
- 热词效果 A/B 未观察到跨请求串扰；由于显式空热词使用了另一条音频，该 HTTP
  记录不能单独证明完全不继承，隔离性还由每次新建 stream 的实现和单元测试补强；
- 在“美芝压缩机 / 威灵电器”样本中，热词把“微零电器”纠正为“威灵电器”，
  CER 从 25% 降到 12.5%；
- “美芝压缩机”仍未纠正，说明热词是概率提示，不是强制字符串替换。

`hotword-http-ab.json` 保存派生文本、CER 和 HTTP 状态，不含原始响应字段，不能单独
作为合同证据。字段白名单及两次最终真实 HTTP 校验结果记录于
`evidence/benchmarks/qwen3-sherpa-fp32-ab/final-http-contract-smoke.json`。

## 线程选择

同一前 10 条 AISHELL 音频的扫描结果：

| 模型 | 4 线程 | 8 线程 | 16 线程 | 32 线程 |
|---|---:|---:|---:|---:|
| 0.6B FP32 RTF | 0.321 | 0.263 | **0.235** | 0.430 |
| 1.7B FP32 RTF | 0.776 | 0.600 | **0.557** | 0.876 |

32 线程在这组单次扫描中反而更慢，可能与 ONNX 算子调度、缓存和线程争用有关。
服务器是 32 逻辑核，建议从 `SHERPA_NUM_THREADS=16` 开始复验，而不是机械地设置
32；正式参数仍以服务器重复测量和并发测试为准。

## 上线门槛

正式覆盖 8088 前必须在服务器 canary 端口完成：

1. `/avs/ready` 显示 `qwen3-asr-sherpa-onnx`、`fp32-onnx` 和严格哈希通过；
2. 旧 AIOS 请求与三层 JSON 字段完全一致；
3. 有/无热词请求均为 200，连续请求不串扰；
4. 32 秒双人片段仍为 2 人且无尾段丢失；
5. 一条实际长音频 RTF 小于 1、尾段完整；
6. canary 通过后再切换 8088，并保留旧镜像的一条命令回滚。

## 官方能力依据

- [Sherpa-ONNX Qwen3-ASR 预训练模型](https://k2-fsa.github.io/sherpa/onnx/qwen3-asr/pretrained.html)
- [Sherpa-ONNX Qwen3-ASR 导出说明](https://k2-fsa.github.io/sherpa/onnx/qwen3-asr/export.html)
- [v1.12.34：首次加入 Qwen3-ASR](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v1.12.34)
- [v1.12.36：修复热词、FP32 和逐流语言提示](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v1.12.36)
- [Qwen3-ASR 时间戳支持仍在讨论](https://github.com/k2-fsa/sherpa-onnx/issues/3552)

正式 0.6B FP32 ONNX 文件取自
[ModelScope `zengshuishui/Qwen3-ASR-onnx`](https://modelscope.cn/models/zengshuishui/Qwen3-ASR-onnx)，
固定 revision `9c182309f7bb075f241424441add9e16c5086dfb`，并对 8 个运行文件逐个固定
大小和 SHA-256。该页面把模型标为 Apache-2.0，同时注明转换实现只作参考、无生产
完备性保证；本项目的严格哈希能防止文件漂移或损坏，但不能代替对第三方转换来源的
信任评估。上游 Qwen 官方模型同样标明
[Apache-2.0](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf)。
