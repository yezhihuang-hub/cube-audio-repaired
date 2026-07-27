# Linux、Docker 与服务器迁移

## 1. 当前部署基线

```text
AIOS / 浏览器文件上传
        |
        v
POST /avs/audio/v1/recognition :8088
        |
        v
Sherpa-ONNX Qwen3-ASR-0.6B FP32
        |
        +-- Silero VAD
        +-- Pyannote segmentation
        `-- ERes2Net-Large speaker embedding / clustering
```

正式镜像是 `cube-audio-sherpa-qwen3:0.6b-fp32`。基础镜像安装 Python 3.11、Sherpa-ONNX 和音频依赖，不安装 PyTorch/Transformers。模型不烘焙进镜像，以只读目录挂载；声纹库和日志写入独立的 `deploy-artifacts/`。

Qwen3-ASR 官方模型与代码采用 Apache-2.0。当前 ONNX 转换来源、固定 revision 与逐文件哈希见 [MODEL_SOURCES.md](MODEL_SOURCES.md)。

## 2. 准备源码与模型

```bash
cd /home/cube/cube-audio-repaired
cp -n .env.example .env
chmod +x setup-models.sh
```

联网安装：

```bash
./setup-models.sh
python3 scripts/verify_models.py
```

网络受限时，旧 1.1 GB 包只提供三个说话人配套模型，还要同时给出完整 Qwen `model_0.6B` 目录：

```bash
MODEL_ARCHIVE=/home/cube/cube-audio-models-fp32-v1.zip \
SHERPA_QWEN3_ASR_SOURCE_DIR=/home/cube/Qwen3-ASR-onnx/model_0.6B \
SHERPA_QWEN3_ASR_LOCAL_FILES_ONLY=1 \
./setup-models.sh

python3 scripts/verify_models.py
```

验证器必须按 `MODEL_MANIFEST.json` 通过全部 11 个必需文件。旧包内的 Paraformer 与标点文件不会被安装到正式运行清单。

## 3. 构建并启动 AIOS 服务

`compose.aios.yml` 使用外部 Docker 网络 `cube-network`。首次部署先确保网络存在：

```bash
docker network inspect cube-network >/dev/null 2>&1 || docker network create cube-network

export HOST_UID="$(id -u)"
export HOST_GID="$(id -g)"

docker compose \
  --project-name cube-audio-sherpa \
  -f compose.aios.yml \
  build

docker compose \
  --project-name cube-audio-sherpa \
  -f compose.aios.yml \
  up -d --no-build
```

默认宿主端口和容器端口都是 `8088`。如目标编排必须改宿主端口，只设置 `CUBE_AUDIO_HOST_PORT`，不要改容器内部 `8088` 或 API 路径。

## 4. 验证

```bash
curl --fail http://127.0.0.1:8088/avs/health
curl --fail http://127.0.0.1:8088/avs/ready

python3 scripts/run_aios_http_smoke.py \
  --audio src/audio/_assets/asr_example.wav \
  --url http://127.0.0.1:8088/avs/audio/v1/recognition
```

`/avs/ready` 至少应满足：

- `status=ready`、`worker_ready=true`；
- `asr_backend=sherpa-onnx`；
- `asr_model` 指向 `sherpa-onnx-qwen3-asr-0.6B-fp32/model_0.6B`；
- `model_verification.status=verified` 且 `strict_hashes=true`。

AIOS smoke 必须返回旧合同的精确字段，不允许用网页“看起来有结果”替代接口验收。

## 5. 网络与切换边界

- `compose.aios.yml` 适用于已确认可信的 VPN/内网，应用访问码为空；不得直接暴露到公网。
- 普通 HTTP 可用于 AIOS 和浏览器文件上传，但远程浏览器实时麦克风需要 HTTPS/WSS 安全上下文。
- `docs/handoff/docker-compose.*.yml` 是其他安全拓扑示例；其中 `18088` 若出现，只是隔离的 LAN 示例端口，不是当前 AIOS 默认端口。
- 首次替换现网必须使用独立容器名、端口和 artifacts 目录做 canary；通过 `/ready`、AIOS 合同 smoke 和业务样本后再切换。

精确的 canary、现网切换与回滚命令只以根目录 [AIOS_部署调用.md](../../AIOS_部署调用.md) 为准。

## 6. 停止与排障

```bash
docker compose \
  --project-name cube-audio-sherpa \
  -f compose.aios.yml \
  ps

docker compose \
  --project-name cube-audio-sherpa \
  -f compose.aios.yml \
  logs --tail=200 cube-audio

docker compose \
  --project-name cube-audio-sherpa \
  -f compose.aios.yml \
  down
```

常见问题依次检查：11 文件校验、模型挂载路径、`cube-network`、宿主 `8088` 占用、容器日志与 `/avs/ready`。不要通过关闭哈希校验、改回 Paraformer或临时安装 Transformers 来掩盖部署错误。
