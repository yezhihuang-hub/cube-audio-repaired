# Qwen3-ASR 直接替换与 AIOS 联调交接

> **历史阶段快照，已被取代**：本文记录旧 Transformers/Hugging Face 方案和当时的 `18088` 部署，仅用于审计追溯。当前正式链路是 Sherpa-ONNX + Qwen3-ASR-0.6B FP32；请改用根目录 [`AIOS_部署调用.md`](../../AIOS_部署调用.md) 和 [`阶段 17 报告`](../../reports/17_Sherpa_Qwen3_FP32迁移与A-B验收.md)，以下正文不可作为当前操作手册。

## 1. 一句话说明

本次改造的目标是：**服务器地址和 AIOS 原接口不变，只把转写模型从 Paraformer 直接替换为 Qwen3-ASR-0.6B，同时保留原来的说话人区分链路。**

AIOS 仍只需要调用：

```text
POST http://192.168.3.146:18088/avs/audio/v1/recognition
```

上传一个录音文件，服务返回转写文本和按时间划分的说话人编号。AIOS 不需要调用网页中的另外三个产品功能。

> 重要：`192.168.3.146:18088` 是现有服务器地址。只有把本分支重新构建并部署后，该地址背后的 ASR 才会变成 Qwen3-ASR；仅修改本地代码不会自动更新服务器。

## 2. 为什么选 0.6B，不选 1.7B

现有服务器是 x86 CPU 机器：

- Ubuntu 24.04；
- 32 个逻辑 CPU；
- 62 GiB 内存；
- 没有已确认可用的 NVIDIA GPU。

因此首个服务器版本选择 `Qwen/Qwen3-ASR-0.6B-hf`：

- 比 1.7B 更适合当前纯 CPU 环境；
- 模型权重约 1.6 GB，服务器内存足够；
- 仍需以真实录音记录 RTF，不能在实测前承诺实时速度；
- 37 分钟长录音应先用 1～3 分钟样例验通，再跑完整文件。

运行参数固定为 CPU、`float32`、批大小 1。将来换到有可用 GPU 的服务器后，可以再单独评估 1.7B；这不改变 AIOS 接口。

## 3. 新旧链路差别

### 旧链路

```text
录音文件
  -> 解码、转为 16 kHz 单声道
  -> VAD / 说话人分段 / 声纹向量 / 聚类
  -> Paraformer 转写
  -> AIOS 旧格式 JSON
```

### 新链路

```text
录音文件
  -> 解码、转为 16 kHz 单声道
  -> Silero VAD
  -> Pyannote 说话人分段
  -> ERes2Net 声纹向量和文件内聚类
  -> Qwen3-ASR-0.6B 分段转写
  -> AIOS 旧格式 JSON
```

变化只有两个核心点：

1. ASR 从 Paraformer **直接替换**为 Qwen3-ASR-0.6B，不保留 Paraformer 自动回退；
2. 原来无法工作的 `hotwords` 改为 Qwen 的上下文提示。

说话人区分链路没有删除。返回的 `spk` 是一个录音文件内的整数编号，例如 `0`、`1`。它表示“本文件中的不同说话人”，不是已登记姓名；姓名映射属于产品的其他接口，不是本次 AIOS 合同的一部分。

## 4. AIOS 请求合同

请求类型是 `multipart/form-data`。

| 参数 | 是否必填 | 默认行为 | 说明 |
| --- | --- | --- | --- |
| `file` | 是 | 无 | 要转写的录音文件 |
| `hotwords` | 否 | 不发送热词 | 逗号或中文标点分隔，例如 `AIOS,摩尔线程` |
| `language` | 否 | 服务端使用 `zh-CN` | 例如 `zh-CN` |

AIOS 最小请求只发送 `file` 即可：

```bash
curl --fail \
  -F "file=@/path/to/test.wav" \
  http://192.168.3.146:18088/avs/audio/v1/recognition
```

带语言和热词：

```bash
curl --fail \
  -F "file=@/path/to/test.wav" \
  -F "language=zh-CN" \
  -F "hotwords=AIOS,摩尔线程" \
  http://192.168.3.146:18088/avs/audio/v1/recognition
```

服务内部可以保留有默认值的扩展参数，但 AIOS 不需要发送它们，说话人区分默认开启。

### 热词能力边界

这里的热词是 Qwen3-ASR 的**上下文偏置**：把专业词汇作为提示交给模型，以提高相关词的识别概率。它不是解码器级强制词表，因此：

- 可能改善 `AIOS`、设备名、项目名等专业词；
- 不能保证每次都一定输出某个词；
- 必须用同一批音频做“无热词/有热词”对照，才能确认收益；
- 不应把整段参考答案作为热词传入。

## 5. AIOS 成功响应合同

成功时顶层只能有以下三个字段：

```json
{
  "code": 200,
  "message": "",
  "data": []
}
```

每个 `data` 元素只能有五个字段：

```json
{
  "key": "test",
  "text": "今天开会。好的。",
  "start": 0,
  "end": 3200,
  "sentence_info": []
}
```

每个 `sentence_info` 元素只能有四个字段，`spk` 必须是整数：

```json
{
  "text": "今天开会。",
  "start": 0,
  "end": 2000,
  "spk": 0
}
```

```json
{
  "text": "好的。",
  "start": 2100,
  "end": 3200,
  "spk": 1
}
```

内部使用的模型信息、警告、请求编号、声纹向量等字段不能泄漏到这个旧接口的成功响应中。

## 6. 第一次部署到现有服务器

以下命令均在服务器 `192.168.3.146` 上执行。仓库固定位置是：

```text
/home/cube/cube-audio-repaired
```

### 6.1 登录并更新代码

```bash
ssh cube@192.168.3.146
cd /home/cube/cube-audio-repaired
git fetch origin
git switch agent/qwen3-aios-direct
git pull --ff-only origin agent/qwen3-aios-direct
```

如果该分支已合并到正式交付分支，则把上面两条分支命令替换为正式交付分支；不要在服务器上手工复制单个 Python 文件。

### 6.2 准备 Qwen3-ASR 模型

模型目录必须是：

```text
/home/cube/cube-audio-repaired/assets/models/extracted/Qwen3-ASR-0.6B-hf
```

先检查：

```bash
cd /home/cube/cube-audio-repaired
test -f assets/models/extracted/Qwen3-ASR-0.6B-hf/config.json
test -f assets/models/extracted/Qwen3-ASR-0.6B-hf/model.safetensors
```

先让仓库脚本安装并校验全部必需模型：

```bash
cd /home/cube/cube-audio-repaired
chmod +x setup-models.sh
./setup-models.sh
```

如果服务器下载 Hugging Face 较慢，可先从其他电脑复制完整 Qwen 目录，再执行：

```bash
MODEL_ARCHIVE=/home/cube/cube-audio-models-fp32-v1.zip \
QWEN3_ASR_SOURCE_DIR=/home/cube/Qwen3-ASR-0.6B-hf \
./setup-models.sh
```

脚本只从旧模型包取 Silero、Pyannote 和 ERes2Net，不再安装
Paraformer/旧标点模型；Qwen 文件固定 revision，并逐文件检查大小和
SHA-256。

### 6.3 构建并启动

```bash
cd /home/cube/cube-audio-repaired
export HOST_UID="$(id -u)"
export HOST_GID="$(id -g)"

docker compose \
  --project-name cube-audio-lan \
  -f docs/handoff/docker-compose.lan-open.yml \
  up -d --build
```

该 Compose 约定：

- 服务监听服务器所有网卡的 `18088` 端口；
- VPN/同一内网用户访问 `http://192.168.3.146:18088`；
- 不使用应用访问码；
- Qwen 使用 CPU、`float32`、批大小 1；
- 模型目录以只读方式挂载到容器。

第一次启动会加载 Qwen 和说话人模型，健康状态可能需要几分钟。查看进度：

```bash
docker compose \
  --project-name cube-audio-lan \
  -f docs/handoff/docker-compose.lan-open.yml \
  ps

docker compose \
  --project-name cube-audio-lan \
  -f docs/handoff/docker-compose.lan-open.yml \
  logs -f --tail=200 cube-audio
```

出现 `healthy` 后按 `Ctrl+C` 只会退出日志查看，不会关闭服务。

### 6.4 就绪检查

在服务器执行：

```bash
curl --fail http://127.0.0.1:18088/avs/ready
```

在已连接 VPN 的测试电脑执行：

```bash
curl --fail http://192.168.3.146:18088/avs/ready
```

就绪响应中的 ASR 后端和模型应显示 Qwen3-ASR，而不是 Paraformer。只有健康检查成功，不等于 AIOS 合同已经通过；还必须执行下一节的真实文件调用。

## 7. 真实 HTTP 冒烟与结果记录

仓库提供：

```text
scripts/run_aios_http_smoke.py
```

它会：

1. 流式上传真实音频；
2. 记录 HTTP 状态、完整耗时和音频时长；
3. 计算 `RTF = 请求总耗时 / 音频时长`；
4. 保存服务返回的完整 JSON；
5. 严格检查顶层三个字段、`data` 五个字段和 `sentence_info` 四个字段；
6. 检查 `spk` 是整数；
7. 合同不匹配时返回非零退出码。

在已连接 VPN、并已拉取本仓库的测试电脑上运行：

```bash
python scripts/run_aios_http_smoke.py \
  --audio /path/to/test.wav
```

Windows 示例：

```powershell
.\.venv\Scripts\python.exe scripts\run_aios_http_smoke.py `
  --audio 'D:\测试音频\多人会议.wav'
```

默认已经指向：

```text
http://192.168.3.146:18088/avs/audio/v1/recognition
```

热词对照：

```bash
python scripts/run_aios_http_smoke.py \
  --audio /path/to/test.wav \
  --hotwords "AIOS,摩尔线程" \
  --output artifacts/aios-http-smoke/with-hotwords.json
```

不带热词时不要写空字符串，直接省略 `--hotwords`。输出默认保存在：

```text
artifacts/aios-http-smoke/
```

脚本退出码：

- `0`：HTTP 成功且旧 AIOS 合同完全匹配；
- `1`：服务器有响应，但返回合同不匹配；
- `2`：连接、超时或其他 HTTP 请求过程失败。

先分别跑一段单人音频和一段清晰的两人轮流说话音频。再跑长音频，并把脚本生成的 JSON 交给接手人查看 RTF 和具体输出。

### 7.1 本地真实模型预验收记录（2026-07-27）

以下是在 Windows、Ryzen 9 7945HX、PyTorch 2.7.1 CPU 环境得到的
**本地预验收**，用于证明当前代码链路可运行，不代表服务器实测速率：

| 项目 | 结果 |
| --- | --- |
| 纯本地测试 | `158 passed, 5 skipped`；跳过项均要求外部 live URL |
| Linux CI | Ubuntu 24.04 上依赖安装、`pip check`、单测和生产 Docker 构建全部通过 |
| 模型校验 | Qwen 固定 revision 和 10 个当前必需文件全部通过 |
| AISHELL-1 三条公开短句 | 去除模型自动标点后 3/3 与参考文本完全一致；该结果只是小样本 smoke，不是完整 CER |
| Qwen 单模型三条合计 | 5.790 秒音频，推理 2.412 秒，RTF 0.4166 |
| 旧 AIOS 最小请求 | 只发送 `file`，HTTP 200，严格旧合同通过，RTF 0.3724 |
| 语言 + 热词请求 | HTTP 200，热词进入 Qwen system context，严格旧合同通过，RTF 0.3862 |
| AliMeeting 双人片段 | 公开 Eval 录音 `R8001_M8004_MS801` 第 0 通道、5–37 秒；参考 2 人、输出 2 人 |
| AliMeeting 片段耗时 | 32 秒音频，完整 HTTP 耗时 21.352 秒，RTF 0.6673 |
| AliMeeting 片段分离 | 0.25 秒 collar、10 ms 帧：DER 0.4486%、JER 0.5218%；只是单个 32 秒片段，不能当完整集指标 |
| Live HTTP 合同 | 含 32 秒文件的 4/4 项通过 |
| 产品闭环 | health、登记、identify、旧 ASR、联合识别、实时 WebSocket 六项全部通过 |

本地 JSON 记录生成在 Git 忽略的 `artifacts/live-aios/`，关键响应与指标另写入当前阶段报告。公开数据来源为
[AISHELL-1](https://www.openslr.org/33/) 和
[AliMeeting](https://www.openslr.org/119/)。

## 8. AIOS 整体流程怎样接

AIOS 侧只需要做三件事：

1. 把识别地址配置为
   `http://192.168.3.146:18088/avs/audio/v1/recognition`；
2. 用 `multipart/form-data` 的 `file` 字段上传录音；
3. 按本文第 5 节读取 `data[].text` 和 `data[].sentence_info[]`。

现有接口是文件上传接口，不是浏览器实时麦克风接口。AIOS 服务到服务地上传文件不受浏览器“HTTP 禁止远程麦克风”的限制。

建议 AIOS 侧首次联调把请求超时临时设为 7200 秒，并串行发送样例。确认真实 RTF 后再决定生产超时和并发策略。

## 9. 日常启动、重启和停止

服务器重启后，容器配置为自动重启；通常不需要人工再次启动。

查看：

```bash
cd /home/cube/cube-audio-repaired
HOST_UID="$(id -u)" HOST_GID="$(id -g)" docker compose \
  --project-name cube-audio-lan \
  -f docs/handoff/docker-compose.lan-open.yml \
  ps
```

重启：

```bash
cd /home/cube/cube-audio-repaired
HOST_UID="$(id -u)" HOST_GID="$(id -g)" docker compose \
  --project-name cube-audio-lan \
  -f docs/handoff/docker-compose.lan-open.yml \
  restart cube-audio
```

完全停止：

```bash
cd /home/cube/cube-audio-repaired
HOST_UID="$(id -u)" HOST_GID="$(id -g)" docker compose \
  --project-name cube-audio-lan \
  -f docs/handoff/docker-compose.lan-open.yml \
  down
```

停止服务不会删除宿主机的模型文件和测试记录。

## 10. 验收清单

- [ ] 服务器容器为 `healthy`；
- [ ] 服务器本机和 VPN 测试电脑都能访问 `/avs/ready`；
- [ ] 就绪信息显示 Qwen3-ASR-0.6B；
- [ ] 最小请求只发送 `file`，返回 HTTP 200；
- [ ] `run_aios_http_smoke.py` 退出码为 0；
- [ ] 返回值精确符合原 AIOS 字段；
- [ ] 两人清晰轮流说话样例中能看到整数 `spk`；
- [ ] 无热词和有热词各保留一份 JSON；
- [ ] 长音频保留耗时和 RTF 记录；
- [ ] AIOS 配置实际指向新地址后，再跑一次 AIOS 端到端业务流程。

## 11. 当前没有声称完成的事项

本文和冒烟脚本用于让 AIOS 接入可执行、可检查，但**不能把“接口代码兼容”写成“AIOS 已经完成真实联调”**。

只有同时满足以下条件，才能对外写“AIOS 端到端联调完成”：

1. Qwen 版本已经部署到 `192.168.3.146:18088`；
2. HTTP 冒烟脚本使用真实服务器和真实音频通过；
3. AIOS 自己已经调用该地址；
4. AIOS 后续业务节点正确消费了返回值；
5. AIOS 侧保存了整条流程的成功证据。

当前这份代码提供的是原接口兼容实现、服务器部署方式和真实 HTTP 验证工具；最后一步仍需 AIOS 环境配合。

## 12. 网络边界

此部署按需求不设置应用访问码，访问边界是 VPN/内网本身。任何能访问 `192.168.3.146:18088` 的主机都可以调用该服务，因此不能把 18088 暴露到公网。
