# 阶段 16：Qwen3-ASR 直接替换与 AIOS 兼容验收

> **历史阶段快照，已被取代**：本文记录旧 Transformers/Hugging Face 方案和当时的服务器验证，仅用于审计追溯。当前正式链路是 Sherpa-ONNX + Qwen3-ASR-0.6B FP32；部署与调用以根目录 [`AIOS_部署调用.md`](../AIOS_部署调用.md) 和 [`阶段 17 报告`](17_Sherpa_Qwen3_FP32迁移与A-B验收.md) 为准，以下正文不可作为当前操作手册。

> 日期：2026-07-27
> 分支：`agent/qwen3-aios-direct`
> 目标服务器：`192.168.3.146:18088`，Ubuntu 24.04，32 逻辑 CPU，
> 62 GiB 内存，无已确认 NVIDIA GPU

## 1. 最终结论

本阶段已在独立 worktree 中完成以下事项：

1. `POST /avs/audio/v1/recognition` 的 ASR 从 Paraformer **直接替换**为
   `Qwen/Qwen3-ASR-0.6B-hf`，没有 Paraformer 自动回退；
2. 保留 Silero VAD、Pyannote segmentation、ERes2Net embedding 和
   文件内说话人聚类，因此旧接口仍能区分说话人；
3. 保持原 AIOS 最小请求：`file` 必填，`hotwords` 可选，
   `language` 默认 `zh-CN`；
4. 成功响应严格恢复为原 AIOS 字段，`spk` 为整数；
5. `hotwords` 不再报 422，也不再被忽略，而是进入 Qwen 上下文；
6. 模型、Docker、可信内网启动和 AIOS 冒烟工具均已补齐；
7. 本地真实模型、公开短句、公开多人片段、live HTTP 与产品闭环均通过。

尚未宣称完成的事项只有两项：目标 Ubuntu 服务器尚未用本分支重新构建，
外部 AIOS 系统尚未真实消费这个新服务。当前服务器上已经运行的旧容器
不会因本地改造自动变化。

## 2. 阶段一报告：原合同和原链路审计

### 2.1 AIOS 原成功合同

请求：

```http
POST /avs/audio/v1/recognition
Content-Type: multipart/form-data
```

原参数：

| 参数 | 必填 | 默认值 |
| --- | ---: | --- |
| `file` | 是 | 无 |
| `hotwords` | 否 | `null` |
| `language` | 否 | `zh-CN` |

原成功响应只包含：

```text
code / message / data
data[]: key / text / start / end / sentence_info
sentence_info[]: text / start / end / spk
```

当前产品内部还需要 `segments`、`warnings`、`model_metadata` 等 rich
result。直接从聚合层删除这些字段会破坏联合识别和实时麦克风，因此本次
只在 `/recognition` 的 FastAPI 响应边界做旧合同过滤。

### 2.2 原链路主要问题

- Paraformer 路线没有把 `hotwords` 接进真实模型推理；
- 修复版此前为了避免“假支持”，对非空热词返回 HTTP 422；
- 新产品响应比 AIOS 原合同多出大量字段，`spk` 还是字符串；
- `language` 虽进入接口，却没有完整传到 worker；
- Paraformer、tokens、标点模型被启动检查硬编码，导致不能真正替换 ASR；
- 说话人链路和 ASR 在同一个 worker 中，不能粗暴删除 Sherpa runtime。

## 3. 阶段二报告：模型与技术路线决策

### 3.1 为什么选择 0.6B

官方提供 0.6B 和 1.7B 两个 Qwen3-ASR checkpoint。现有服务器没有确认
可用 GPU，首版选择 0.6B：

- 固定权重约 1.565 GB，CPU/62 GiB 内存可承载；
- 1.7B 在 CPU 上的首 token 和长音频耗时风险更高；
- AIOS 合同不随模型大小变化，未来有 GPU 时可以单独评估 1.7B；
- 当前优先级是先打通真实服务器链路，而不是在未测硬件上追求最大模型。

官方资料：

- [Qwen3-ASR-0.6B 模型卡](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf)
- [Qwen3-ASR 官方仓库](https://github.com/QwenLM/Qwen3-ASR)
- [Transformers Qwen3-ASR 文档](https://huggingface.co/docs/transformers/v5.13.1/en/model_doc/qwen3_asr)

### 3.2 最终链路

```text
AIOS multipart 文件
  -> 上传限制与音频归一化
  -> 16 kHz 单声道
  -> Silero VAD
  -> Pyannote segmentation
  -> ERes2Net embedding + FastClustering
  -> 得到文件级 speaker 时间区间
  -> Qwen3-ASR-0.6B 批量转写真实区间
       language -> 语言 prefill
       hotwords -> system vocabulary context
  -> 内部 rich result
  -> AIOS 旧合同响应过滤
```

Qwen 不承担 diarization。说话人时间戳继续来自现有全局分离链路，因此
不额外加载约 0.6B 的 forced aligner。

### 3.3 热词实现中发现并修复的问题

真实模型测试发现：Transformers 5.13.1 的
`apply_transcription_request(..., prompt=...)` 会把 `prompt` 转交给
feature extractor 并警告它被忽略。仅看 mock 测试会漏掉这个问题。

最终实现改为官方 chat-template 形式：

- `Vocabulary: AIOS, 摩尔线程.` 放入 `system` message；
- `language Chinese<asr_text>` 放入 assistant prefill；
- 自动语言检测时使用 generation prompt；
- 批次中部分样本强制语言时，其他样本使用空 assistant prefill。

真实推理不再出现 “prompt ignored” 警告，热词确实进入模型输入。它仍是
上下文偏置，不是百分之百强制输出规则。

## 4. 阶段三报告：实现与部署改造

### 4.1 关键实现

| 文件 | 作用 |
| --- | --- |
| `src/audio/service/asr/qwen3_asr_backend.py` | Qwen lazy load、CPU/CUDA、dtype、批量转写、语言和热词 chat template |
| `src/audio/service/asr/sherpa_onnx_worker.py` | 保留说话人链路，只把区间解码器换成 Qwen |
| `src/audio/service/asr/sherpa_onnx_model_service.py` | Qwen 本地 snapshot、严格哈希、健康信息和 worker 生命周期 |
| `src/audio/service/asr_service.py` | 热词/语言进入 worker，支持 Qwen 官方语言代码 |
| `src/audio/models/asr_models.py` | 定义严格 AIOS 旧响应模型 |
| `src/audio/api/asr_api.py` | 只在旧接口出口过滤扩展字段 |
| `assets/models/extracted/MODEL_MANIFEST.json` | 固定 Qwen revision 和全部运行文件 SHA-256 |

### 4.2 模型供应

固定模型：

```text
repo_id  = Qwen/Qwen3-ASR-0.6B-hf
revision = 7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c
weights  = d3f212dd20abecd315d830bc54ae3865e56ebfc3276484e57b771288ba27fd35
```

Qwen 模型目录被 `.gitignore` 排除，不把 1.6 GB 权重写入 Git 历史。
`scripts/download_qwen3_asr_model.py` 支持固定 HTTPS 下载、断点续传、
本地目录复制、逐文件字节数和 SHA-256 校验。

`setup-models.ps1` / `setup-models.sh` 只从旧模型包取：

- Pyannote segmentation；
- ERes2Net-Large；
- Silero VAD。

Paraformer、tokens 和旧标点模型不再安装或进入运行 manifest。

### 4.3 服务器 Docker

服务器默认参数：

```text
QWEN3_ASR_DEVICE=cpu
QWEN3_ASR_DTYPE=float32
QWEN3_ASR_BATCH_SIZE=1
MAX_CONCURRENT_REQUESTS=1
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
```

`docker-compose.lan-open.yml` 显式选择：

- `0.0.0.0:18088 -> 8088`；
- 无应用访问码；
- `CUBE_ALLOW_INSECURE_LAN=true`；
- 模型只读挂载，产物目录可写。

Dockerfile 默认仍拒绝“无访问码 + 非回环”启动，只有可信内网 compose
显式 opt-in。这不是公网部署方案。

## 5. 阶段四报告：测试与真实验收

### 5.1 静态和自动化

```text
pytest:             158 passed, 5 skipped
live HTTP:          4 passed
pip check:          passed
model verification: passed
git diff --check:   passed（仅 Windows 换行提示）
```

五个常规 skip 需要 live HTTP/WebSocket URL；它们不是单元测试失败。启动
真实服务后，本阶段另外执行了 live HTTP 和完整产品 acceptance。

### 5.2 AISHELL-1 三条真实短句

数据来自 [OpenSLR 33](https://www.openslr.org/33/)：

| 文件 | 参考 | Qwen 输出 |
| --- | --- | --- |
| `BAC009S0901W0407.wav` | 值得一提的是 | 值得一提的是。 |
| `BAC009S0904W0416.wav` | 这个程度是美的 | 这个程度是美的。 |
| `BAC009S0916W0426.wav` | 祝可爱的你 | 祝可爱的你。 |

去除模型自动标点后 3/3 完全一致，字符错误数 0。三条合计 5.790 秒，
Qwen 推理 2.412 秒，RTF 0.4166。该数据量只能证明真实模型可用，不能
代替 AISHELL 完整 test 集 CER。

### 5.3 原 AIOS HTTP 合同

只传 `file`：

```json
{
  "code": 200,
  "message": "",
  "data": [
    {
      "key": "BAC009S0901W0407_...",
      "text": "值得一提的是。",
      "start": 0,
      "end": 1952,
      "sentence_info": [
        {
          "text": "值得一提的是。",
          "start": 402,
          "end": 1550,
          "spk": 1
        }
      ]
    }
  ]
}
```

结果：

| 请求 | HTTP | 合同 | 耗时 | RTF |
| --- | ---: | --- | ---: | ---: |
| 只传 `file` | 200 | 通过 | 0.727 s | 0.3724 |
| `file + language + hotwords` | 200 | 通过 | 0.754 s | 0.3862 |

严格检查了顶层 3 个字段、data 5 个字段、sentence 4 个字段和
`type(spk) is int`。

### 5.4 AliMeeting 多人公开片段

数据来自 [OpenSLR 119](https://www.openslr.org/119/)：

```text
录音：R8001_M8004_MS801
通道：0
范围：5.000–37.000 秒
参考说话人数：2
系统说话人数：2
完整 HTTP 耗时：21.352 秒
RTF：0.6673
```

使用参考 RTTM、0.25 秒 collar、10 ms 帧：

```text
speaker_count_abs_error = 0
DER = 0.004486  (0.4486%)
JER = 0.005218  (0.5218%)
miss = 0
confusion = 0
false alarm = 0.11 秒
```

这是一个特意选取的 32 秒、两人先后发言片段，只用于端到端 smoke；
不能把它冒充 AliMeeting 完整 Eval/Test 指标。

### 5.5 产品闭环

`quick-smoke.ps1` 在真实 Qwen worker 上完成：

- health ready；
- 声纹登记；
- identify 返回登记姓名；
- 旧 ASR 非空；
- 联合识别返回登记姓名；
- 实时 WebSocket 在 stop 前产出 segment；
- 实时 segment 返回登记姓名。

最终 `passed=true`。

### 5.6 Linux CI 与生产镜像

GitHub Actions 在 Ubuntu 24.04 上使用 Python 3.11.15 完成：

- 固定 CPU 版 `torch==2.7.1+cpu` 和 Qwen3 依赖安装；
- `pip check`；
- 全部非 live 自动化测试；
- 生产 Docker 镜像构建。

工作流 `qwen3-python-and-docker` 于 2026-07-27 通过，耗时约 3 分钟；
[运行记录](https://github.com/yezhihuang-hub/cube-audio-repaired/actions/runs/30274944608)。
该记录证明代码和镜像在干净 Linux CI 环境可构建，不代替目标服务器的真实 RTF
与外部 AIOS 端到端验收。

## 6. 已知边界

1. 当前本地 RTF 不能直接代表目标服务器，服务器部署后必须重测；
2. 37 分钟录音不能用 32 秒 RTF 简单线性承诺完成时间；
3. 热词是上下文偏置，不是强制术语替换；
4. 自动说话人数仍受录音质量、重叠语音和聚类阈值影响；
5. HTTP 内网网页可以上传文件，但远程浏览器实时麦克风仍要求 HTTPS；
6. 对外 AIOS 联调必须由 AIOS 真实调用并验证下游消费，合同客户端不能
   代替外部系统本身。

## 7. 服务器验收门槛

只有以下全部满足，才能写“服务器 Qwen 版和 AIOS 全链路完成”：

1. 目标服务器拉取本分支/正式合并提交；
2. Qwen、Pyannote、ERes2Net、Silero 全部通过哈希；
3. Docker 镜像重新构建，`/avs/ready` 显示
   `asr_backend=qwen3-asr-transformers`；
4. VPN 客户端用 `scripts/run_aios_http_smoke.py` 通过；
5. 服务器保留单人、双人、热词、长音频的 JSON 和 RTF；
6. AIOS 自己完成真实调用并正确读取旧返回字段。

详细命令见
[`docs/handoff/09_Qwen3_ASR直接替换与AIOS联调交接.md`](../docs/handoff/09_Qwen3_ASR直接替换与AIOS联调交接.md)。
