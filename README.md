# 声迹工作台：当前 Qwen3-ASR + 声纹分离交付说明

这是 `cube-audio` 的当前可部署工程。146 与 206 使用的是同一套源码和接口合同；区别只在于主机 CPU 架构、依赖构建方式和运行参数，不是两套业务链路。

当前正式基线为：

- Python 3.11；
- Sherpa-ONNX 1.13.4；
- Sherpa Qwen3-ASR 0.6B FP32 ONNX；
- Silero VAD；
- Sherpa ERes2Net-Large 说话人向量；
- `spectralcluster==0.2.22` 的 SpectralCluster 自动聚类；
- FastAPI multipart HTTP 接口，默认端口 8088。

生产 ASR 不回退到 Paraformer，也没有接入口癖过滤、重复词改写或其他语义后处理实验模块。仓库保存源码、部署文件、测试和模型清单；模型大文件及真实声纹库不进入 Git。

## 一、先看结论：默认文件识别链路

`POST /avs/audio/v1/recognition` 的默认请求固定为 `diarize=true`、不指定 `num_speakers`、不允许部分失败。它走的是“先 VAD，再用声纹窗口做自动聚类，再把聚类时间线喂给 Qwen3”的链路：

```mermaid
flowchart TD
    A[上传音频] --> B[保存到请求私有目录]
    B --> C[统一为单声道 16 kHz float32 WAV]
    C --> D[Silero VAD 找出语音范围]
    D --> E[语音范围切 1.5 秒窗口<br/>步长 0.75 秒]
    E --> F[ERes2Net-Large 提取每个窗口的声纹向量]
    F --> G[SpectralCluster 自动估计说话人数]
    G --> H[压平重叠窗口并生成全局 speaker 时间线]
    H --> I[平滑短暂跳变、合并同人边界、最长 28 秒切片]
    I --> J[Qwen3-ASR 批量转写每个真实时间片]
    J --> K[按时间和说话人合并结果]
    K --> L[输出 AIOS 原有响应字段]
```

最重要的时间线结论：

1. VAD 只负责找“哪里有人说话”，不是最终的说话人标签。
2. 默认自动人数模式中，Pyannote 分割模型不参与这一次请求；最终边界来自 VAD 范围上的声纹窗口聚类。
3. Qwen3 实际接收的是聚类后生成的说话人时间片，不是未经处理的原始 VAD 片段。
4. 所有边界都在整段逻辑音频上计算，speaker ID 是文件级作用域，不再按 30 秒小块重新编号。

## 二、文件识别的逐阶段实现

### 1. 上传和音频标准化

接口接收 multipart `file`，支持 WAV、MP3、M4A、WMA、FLAC、OGG、OPUS、AAC 和 WebM。WAV 等无损格式直接读取；压缩格式由 FFmpeg 转成单声道 16 kHz WAV。每个请求使用随机临时目录，处理结束自动清理。

默认安全上限来自环境变量：

- `MAX_UPLOAD_BYTES=1073741824`，默认 1 GiB；
- `MAX_AUDIO_SECONDS=14400`，默认 4 小时；
- `FFMPEG_TIMEOUT=600`；
- `ASR_REQUEST_TIMEOUT` 控制单次识别超时。

整段音频会先被标准化成模型统一使用的 16 kHz `float32` 样本。静音音频直接返回 `NO_SPEECH`，不会启动无意义的转写。

### 2. VAD：只确定语音候选范围

正式配置优先使用 Sherpa 的 Silero VAD，当前默认阈值和最小语音/静音参数写在 `sherpa_onnx_worker.py` 的 VAD 初始化中。VAD 输出若干 `(start, end)` 秒级范围。

如果 Silero VAD 初始化或运行失败，代码会记录 warning 并使用能量 VAD 兜底；这不是正常生产路径。VAD 没有识别说话人，也没有生成最终文本。

### 3. 默认自动人数：ERes2Net + SpectralCluster

当请求没有传 `num_speakers` 时，worker 调用 `speaker_clustering.py` 的自动路径：

1. 对每个 VAD 语音范围生成重叠窗口，默认窗口长度 1.5 秒、步长 0.75 秒，短于 0.5 秒的窗口跳过；
2. 每个窗口通过 Sherpa `SpeakerEmbeddingExtractor` 生成 ERes2Net-Large 向量，并做 L2 归一化；
3. 使用 `spectralcluster` 的 `SpectralClusterer` 做自动人数估计和标签预测；
4. 相似度是余弦相似度，邻接矩阵按 3D-Speaker 风格做行裁剪并对称化；
5. 小于等于默认 4 个窗口的小簇会并入最近的大簇；
6. 簇中心余弦相似度达到默认 `0.8` 的簇会继续合并；
7. 重叠窗口被压平为不重叠的毫秒边界，并按首次出现顺序重编号为 `0、1、2...`。

自动模式的主要参数是：

| 参数 | 默认值 | 作用 |
| --- | ---: | --- |
| `DIARIZATION_SPECTRAL_MAX_SPEAKERS` | 20 | 自动估计人数上限 |
| `DIARIZATION_SPECTRAL_MAX_SIZE` | 400 | 单次 SpectralCluster 最大窗口数 |
| `DIARIZATION_SPECTRAL_MIN_NEIGHBORS` | 6 | 每行保留的近邻下限 |
| `DIARIZATION_SPECTRAL_MIN_CLUSTER_WINDOWS` | 4 | 小簇清理阈值 |
| `DIARIZATION_SPECTRAL_MERGE_COSINE` | 0.8 | 簇中心合并阈值 |
| `DIARIZATION_WINDOW_SECONDS` | 1.5 | 声纹窗口长度 |
| `DIARIZATION_WINDOW_STEP_SECONDS` | 0.75 | 声纹窗口步长 |
| `DIARIZATION_SPECTRAL_BLAS_THREADS` | 1 | 聚类阶段 BLAS 线程数 |

SpectralCluster 内部配置了 Agglomerative fallback，但它只是在谱聚类不适用时的内部兜底，不是默认主算法。`DIARIZATION_CLUSTER_THRESHOLD` 不控制这条自动 SpectralCluster 路径。

### 4. 显式固定人数：Pyannote 分支仍然保留

当前没有删除 Pyannote，因为高级接口仍支持已知人数场景：

```text
POST /avs/audio/v1/recognition/advanced
diarize=true
num_speakers=N
```

当 `num_speakers=N`（1–20）时，代码切换到 Sherpa 的固定人数 `OfflineSpeakerDiarization`：

```text
Pyannote segmentation
        +
ERes2Net speaker embedding
        ↓
Sherpa FastClustering（固定 N 个簇）
```

这一分支使用 `sherpa-onnx-pyannote-segmentation-3-0/model.onnx`，并使用 `DIARIZATION_CLUSTER_THRESHOLD` 等固定人数配置。它不是默认 `/recognition` 自动人数链路，但模型仍属于当前完整能力包；正式 worker 启动时也会检查该能力是否可用。

如果业务永远不需要固定人数，可以未来单独设计“移除固定人数能力”的版本；当前交付不做这个破坏性变更，以免改变高级接口行为。

### 5. 时间线整理：只改边界和标签，不改文字

聚类或固定人数分支得到边界后，worker 依次执行：

- 可选的短暂 `A-B-A` speaker 跳变平滑；
- 相同 speaker 且间隔不超过 `DIARIZATION_BOUNDARY_MERGE_GAP_MS` 的边界合并；
- 按首次出现顺序重编号 speaker；
- 将超过 `ASR_MAX_SEGMENT_SECONDS`（默认 28 秒）的真实区间切成模型可接受的多个区间。

这些步骤只处理时间范围和 speaker 标签，不删除“呃、嗯”等口癖，不折叠重复词，不做 LLM 改写，也不跨时间片重写文本。

### 6. Qwen3-ASR：按最终时间片批量转写

worker 为每个最终区间截取实际音频样本，调用 Sherpa Qwen3-ASR 的 `transcribe_batch`。默认配置是：

- `QWEN3_ASR_BACKEND=sherpa-onnx`；
- Qwen3-ASR 0.6B FP32 ONNX；
- `SHERPA_PROVIDER=cpu`；
- Docker Compose 默认 `QWEN3_ASR_BATCH_SIZE=1`；
- `SHERPA_QWEN3_MAX_TOTAL_LEN=512`；
- `hotwords` 和 `language` 作为请求级上下文传入，不是强制替换文本。

批量转写成功后，每个文本会保留其真实的 `start`、`end` 和 `spk`。如果高级接口开启 `allow_partial=true`，单个失败片段会作为 `status=error` 返回；默认旧接口不允许部分失败，任何 ASR 批量失败都会返回错误。

### 7. 结果聚合：结构性整理，不是语义后处理

ASR 输出后只做以下结构操作：

- 去掉明确重复的重叠结果；
- 相同 speaker、间隔不超过 `DIARIZATION_PARAGRAPH_MERGE_GAP_MS`（默认 3 秒）的片段合并；
- 产品段落最大时长由 `DIARIZATION_PARAGRAPH_MAX_DURATION_MS`（默认 45 秒）限制；
- 重新生成 `text`、`timestamp`、`sentence_info` 和 `segments`；
- 保留 warning、partial、no_speech 和模型元数据。

这不是口癖过滤模块。当前发布版本没有“弱过滤/强过滤”、没有 8090 实验接口，也没有跨时间段的文本重写。

## 三、不同接口的真实行为

### 旧 AIOS 主接口

```text
POST /avs/audio/v1/recognition
```

表单字段只有：

- `file`：必填音频文件；
- `hotwords`：可选热词；
- `language`：可选语言，默认 `zh-CN`。

这个接口内部固定使用自动说话人分离，并保持原 AIOS 返回模型：`code`、`message`、`data[]`，其中每个数据项包含 `key`、`text`、`start`、`end`、`sentence_info[]`；每个 `sentence_info` 包含 `text`、毫秒级 `start/end` 和整数 `spk`。内部更丰富的 `segments`、`warnings`、模型信息等不会泄漏到这个旧合同。

### 高级文件接口

```text
POST /avs/audio/v1/recognition/advanced
```

在旧字段基础上增加：

- `diarize=true|false`；
- `num_speakers=1..20`；
- `allow_partial=true|false`。

`diarize=false` 时不做声纹聚类，VAD 语音范围统一标记为 speaker `0`。`num_speakers` 只能和 `diarize=true` 一起使用。

### 已登记身份的联合识别

```text
POST /avs/audio/v1/recognition/identified
```

该接口先走文件 ASR/diarization，再把匿名 cluster 的代表性声纹向量与持久声纹库比对，映射成已登记姓名或“陌生人”。陌生人标签不会自动写回声纹库，也不保证跨会话保持同一个人。

### 实时 WebSocket

```text
WS /avs/audio/v1/realtime
```

实时链路不是文件 SpectralCluster 的简单复用：

1. 客户端发送 `start` JSON；
2. 持续发送 16 kHz、单声道、little-endian PCM16；
3. 服务端使用增量 VAD 和有界队列形成一句自然停顿片段；
4. 每个实时片段调用 Qwen3-ASR，实时片段本身不运行文件级 diarization；
5. 已登记说话人先做声纹比对，未登记人员在当前 WebSocket 会话内使用 embedding centroid 在线聚类；
6. `stop` 只负责结束会话并冲刷最后一句。

实时陌生人标签是会话内标签，不等价于跨会议的永久身份。

## 四、模型文件和当前为什么仍包含 Pyannote

模型根目录由 `AVS_MODEL_CONFIG__MODEL_PATH` 指定，默认是 `assets/models/extracted`：

```text
assets/models/extracted/
├── sherpa-onnx-qwen3-asr-0.6B-fp32/model_0.6B/
│   ├── conv_frontend.onnx
│   ├── encoder.onnx
│   ├── encoder.onnx.data
│   ├── decoder.onnx
│   ├── decoder.onnx.data
│   └── tokenizer/{merges.txt,tokenizer_config.json,vocab.json}
├── sherpa-onnx-pyannote-segmentation-3-0/model.onnx
├── 3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx
└── silero_vad.onnx
```

正式清单共 11 个文件，启动时检查大小和 SHA-256。Qwen3 ONNX 的转换版本、模型来源和第三方许可记录在 `assets/models/extracted/MODEL_MANIFEST.json` 与 `THIRD_PARTY_LICENSES/`。

Pyannote 不是默认自动聚类的主路径，但当前仍有两个用途：

1. 支持 `recognition/advanced` 的显式固定人数模式；
2. 保证当前完整能力包在启动时可以提供固定人数 diarization。

因此不能根据默认请求没调用 Pyannote，就把它从当前发布包中直接删除。

## 五、部署形态

GitHub 保存的是“工程源码 + Docker 构建文件”，不是已经上传好的通用镜像。别人可以在其他机器或服务器上自行构建：

```bash
git clone https://github.com/yezhihuang-hub/cube-audio-repaired.git
cd cube-audio-repaired
cp .env.example .env
./setup-models.sh
docker compose -f compose.aios.yml build
docker compose -f compose.aios.yml up -d --no-build
curl --fail http://127.0.0.1:8088/avs/ready
```

Docker 的模型目录只读挂载到 `/opt/cube-audio/models`，声纹库、日志和运行产物挂载到 `/opt/cube-audio/artifacts`，宿主默认映射 `8088:8088`。

### x86_64 和 ARM64

- `python:3.11-slim-bookworm` 基础镜像有多架构变体；
- Qwen3、Pyannote、ERes2Net、Silero 的 ONNX 文件与 CPU 架构无关；
- `sherpa-onnx`、NumPy、SciPy、scikit-learn 等依赖必须匹配目标架构；
- GitHub CI 当前验证的是 Linux x86_64；`setup-wheelhouse.sh` 的离线 wheelhouse 也是 x86_64 专用；
- ARM64 服务器应在 ARM 主机上重新解析/编译依赖并构建镜像，不能直接搬运 146 的 amd64 镜像。

## 六、Windows 本机运行

正式基线使用 64 位 Python 3.11（`>=3.11,<3.12`）：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
Copy-Item .env.example .env
.\start-product.ps1
```

本机已有模型时可以直接双击 `start-product.cmd`。局域网共享使用 `start-lan.cmd`；远程浏览器麦克风需要可信 HTTPS，普通 HTTP 只适合文件上传。不要把 8088 直接映射到公网。

## 七、健康检查和测试

启动后先检查进程和模型：

```bash
curl http://127.0.0.1:8088/avs/health
curl http://127.0.0.1:8088/avs/ready
curl -X POST http://127.0.0.1:8088/avs/audio/v1/recognition \
  -F 'file=@src/audio/_assets/asr_example.wav'
```

源码测试：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

测试验证接口合同、模型清单、worker 请求关联、VAD/聚类边界、声纹服务、实时 WebSocket 和 Docker 构建契约。真实服务器仍需另外做 `/avs/ready`、multipart smoke 和 AIOS 端到端联调。

更完整的服务器部署、灰度、备份和回滚步骤见 [`AIOS_部署调用.md`](AIOS_部署调用.md)。

## 八、当前边界和常见误解

| 说法 | 当前实际情况 |
| --- | --- |
| “默认链路是 Pyannote 分割” | 不准确；默认自动人数走 Silero VAD + ERes2Net + SpectralCluster。 |
| “项目已经回退到 Paraformer” | 不准确；正式 ASR 是 Sherpa Qwen3-ASR 0.6B FP32。 |
| “Qwen3 直接吃每个原始 VAD 段” | 不准确；默认先做全文件声纹窗口聚类，再按 speaker 时间线切片。 |
| “当前有口癖过滤” | 没有；只做时间段、speaker 标签和重复结果的结构性整理。 |
| “146 和 206 是两套工程” | 不是；代码和 AIOS 合同相同，差异主要是 amd64/ARM64 构建和运行参数。 |
| “GitHub 链接里已经包含模型镜像” | 没有；需要恢复模型并在目标机器构建 Docker 镜像。 |

## 九、代码定位

- 文件识别编排：`src/audio/service/asr_service.py`
- VAD、固定人数和自动聚类调用：`src/audio/service/asr/sherpa_onnx_worker.py`
- 3D-Speaker 风格窗口与 SpectralCluster：`src/audio/service/speaker_clustering.py`
- 文本/时间段结构聚合：`src/audio/service/result_aggregation.py`
- Sherpa Qwen3 backend：`src/audio/service/asr/sherpa_qwen3_asr_backend.py`
- HTTP 合同：`src/audio/api/asr_api.py`、`src/audio/models/asr_models.py`
- Docker 部署：`Dockerfile`、`compose.aios.yml`

第三方组件的许可证见 `THIRD_PARTY_LICENSES/`。本仓库没有自动授予原工程源码的复制、修改或商用许可；实际部署前请由权利人确认项目级 LICENSE/NOTICE。
