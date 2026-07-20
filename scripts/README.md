# 公开基准执行脚本

这些脚本只通过修复版服务的 multipart HTTP 接口取结果，不会在脚本内直接加载模型。因此产品调用与公开验收走同一条入口。

## 前置条件

1. 启动修复版 FastAPI 服务，默认监听 `http://127.0.0.1:8088`。
2. 使用项目 Python 环境运行脚本；正式 CN-Celeb 全量评分必须安装 NumPy，以便用紧凑数组处理 3,604,800 条 trials。
3. 数据集路径必须指向合法获取并已解压的数据；脚本不会静默下载或改写参考标注。
4. 输出目录建议放在 `artifacts/benchmarks/<run-id>/`，不同运行不要复用同一目录，除非明确使用 `--resume`。
5. ASR/SV 必须显式提供实际加载模型的 64 位 SHA-256、不可变服务版本和预处理说明。它们与 endpoint、transcript/trials SHA 一起写入 run manifest；`--resume` 有任何不一致都会在发请求前拒绝。

所有脚本都把失败保留在分母中：

- ASR 失败使用空假设，整句计为删除；
- 声纹失败给 target 最低分、non-target 最高分，按最坏情况计入；
- diarization 失败输出空 RTTM，参考语音全部计为 Miss。

## AISHELL-1 / CER

固定哈希顺序的 500 条 smoke：

```powershell
python scripts/run_aishell_benchmark.py `
  --dataset-root datasets/AISHELL-1 `
  --output-dir artifacts/benchmarks/aishell-smoke `
  --limit 500 --workers 2 --resume `
  --model-sha256 $asrModelSha256 `
  --service-version $serviceVersion `
  --preprocessing-description "16 kHz mono float32; service VAD/ASR preprocessing v1"
```

正式 7,176 条 test（不传 `--limit`）：

```powershell
python scripts/run_aishell_benchmark.py `
  --dataset-root datasets/AISHELL-1 `
  --output-dir artifacts/benchmarks/aishell-formal `
  --workers 2 --resume --hash-audio `
  --model-sha256 $asrModelSha256 `
  --service-version $serviceVersion `
  --preprocessing-description "16 kHz mono float32; service VAD/ASR preprocessing v1"
```

正式 `--limit 0` 默认强制发现恰好 7,176 条；非标准镜像可显式传 `--expected-count N`，只有有意关闭完整性门禁时才传 `--expected-count 0`。输出另含 `asr_run_manifest.json`。CER 为全 test 的微平均 `Σ(S+D+I)/ΣN_ref`。

## 3D-Speaker / CN-Celeb 声纹 trials

快速或正式运行只由 trials 文件和数据根目录决定：

```powershell
python scripts/run_sv_benchmark.py `
  --dataset-root datasets/3D-Speaker-test `
  --trials datasets/3D-Speaker-test/trials.txt `
  --output-dir artifacts/benchmarks/sv-3dspeaker `
  --workers 2 --resume `
  --model-sha256 $speakerModelSha256 `
  --service-version $serviceVersion `
  --preprocessing-description "16 kHz mono float32; full-utterance speaker embedding v1"
```

CN-Celeb1 v2 正式运行同样不传 `--limit`：

```powershell
python scripts/run_sv_benchmark.py `
  --dataset-root datasets/CN-Celeb1-v2 `
  --trials datasets/CN-Celeb1-v2/eval/trials.lst `
  --output-dir artifacts/benchmarks/sv-cnceleb-formal `
  --workers 2 --resume `
  --model-sha256 $speakerModelSha256 `
  --service-version $serviceVersion `
  --preprocessing-description "16 kHz mono float32; full-utterance speaker embedding v1"
```

支持 `label enroll test` 与 `enroll test label` 两种三列格式。全量实现按行流式写 score，不把数百万个 JSON 对象留在内存；EER/minDCF 使用紧凑 NumPy 数组排序。请为 `sv_trial_scores.jsonl` 和 CSV 预留数 GB 空间。

输出：`sv_embeddings.jsonl`、`sv_trial_scores.jsonl`、`sv_trial_scores.csv`、`sv_failures.jsonl`、`sv_summary.json`、`sv_run_manifest.json` 和 `sv_embedding_cache_manifest.json`。`dcf_raw` 是原始 DCF；`official_min_dcf` 是与 3D-Speaker 官方表可比的归一化 minDCF（兼容字段 `min_dcf`/`min_dcf_normalized` 仍保留）。

跨 3D-Speaker 协议复用时，只复制 `sv_embeddings.jsonl` 与 `sv_embedding_cache_manifest.json` 到新协议的空输出目录，再带 `--resume` 运行。cache manifest 不绑定 trials，但绑定模型 SHA、服务版本和预处理；每条 embedding cache key 绑定音频内容 SHA-256、绝对路径和大小。新协议自己的 `sv_run_manifest.json` 会另行绑定其 trials SHA，因而不会混淆协议分数。

## AliMeeting / RTTM DER、JER

先把官方 Eval 远场 TextGrid 严格转换为标准 RTTM。准备脚本会把较短的
TextGrid stem 唯一映射到完整的 `_MSxxx` WAV stem，并保留官方转换器的
speaker 顺序、0.01 秒舍入和重叠区间行为，不需要额外安装解析依赖：

```powershell
python scripts/prepare_alimeeting_eval.py `
  --far-root datasets/AliMeeting-Eval/extracted/Eval_Ali/Eval_Ali_far `
  --output-dir datasets/AliMeeting-Eval/prepared/reference-rttm
```

```powershell
python scripts/run_diarization_benchmark.py `
  --dataset-root datasets/AliMeeting-Eval/extracted/Eval_Ali/Eval_Ali_far/audio_dir `
  --reference-rttm datasets/AliMeeting-Eval/prepared/reference-rttm `
  --output-dir artifacts/benchmarks/alimeeting-eval `
  --workers 1 --timeout 1800
```

脚本优先选路径中带 `far` 的同名音频，并流式提取多通道 PCM/WAVEX
第一通道。内置评分使用 10 ms 帧、0.25 s collar、保留重叠语音、匈牙利
全局 speaker 映射。输出包括 `system.rttm`、原始 HTTP JSONL、逐会议
JSONL/CSV 与 summary。论文级发布时应再用 AliMeeting 官方评分 recipe 对
保存的 `system.rttm` 复算，内置分数作为可复现交叉检查。

## 修复前后比较

仅比较同口径、同数据、同归一化协议的 summary：

```powershell
python scripts/compare_benchmark_summaries.py `
  --baseline artifacts/benchmarks/baseline/asr_summary.json `
  --candidate artifacts/benchmarks/repaired/asr_summary.json `
  --output-dir artifacts/benchmarks/comparison
```

生成 `benchmark_comparison.json` 和 `benchmark_comparison.csv`。所有自动比较字段均为越低越好；脚本不会把 CER、DER 和 EER 混成一个“准确率”。
