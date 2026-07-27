# AIOS 部署与调用

## 1. 服务链路

```text
录音文件
  -> FFmpeg 解码并归一化为 16 kHz 单声道
  -> Silero VAD
  -> Pyannote 说话人分段
  -> ERes2Net-Large 声纹向量与文件内聚类
  -> Qwen3-ASR-0.6B 分段转写
  -> 原 AIOS 成功响应格式
```

AIOS 只调用：

```text
POST /avs/audio/v1/recognition
Content-Type: multipart/form-data
```

`spk` 是当前录音文件内的整数说话人编号，不是登记姓名。

## 2. 旧请求参数

| 字段 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `file` | 是 | 无 | 要识别的录音文件 |
| `hotwords` | 否 | 空 | 逗号或中文标点分隔的 Qwen 上下文词汇 |
| `language` | 否 | `zh-CN` | 语言提示 |
| `diarize` | 否 | `true` | 是否区分说话人 |
| `num_speakers` | 否 | 自动判断 | 已知人数时可传 `1`～`20` |
| `allow_partial` | 否 | `false` | 分段失败时是否允许返回部分结果 |

原 AIOS 最小请求仍只需要 `file`，并且默认区分说话人：

```bash
curl --fail \
  -F "file=@/绝对路径/testaudio.wav" \
  http://服务器IP:8088/avs/audio/v1/recognition
```

带热词的请求：

```bash
curl --fail \
  -F "file=@/绝对路径/testaudio.wav" \
  -F "hotwords=AIOS,摩尔线程" \
  -F "language=zh-CN" \
  http://服务器IP:8088/avs/audio/v1/recognition
```

## 3. 精确成功响应

成功响应顶层只能包含 `code`、`message`、`data`。`data[]` 只能包含
`key`、`text`、`start`、`end`、`sentence_info`；每个
`sentence_info[]` 只能包含 `text`、`start`、`end`、`spk`，其中时间单位
为毫秒，`spk` 必须是整数。

```json
{
  "code": 200,
  "message": "",
  "data": [
    {
      "key": "temp_1785168000_testaudio",
      "text": "今天开会。好的。",
      "start": 0,
      "end": 3200,
      "sentence_info": [
        {
          "text": "今天开会。",
          "start": 0,
          "end": 2000,
          "spk": 0
        },
        {
          "text": "好的。",
          "start": 2100,
          "end": 3200,
          "spk": 1
        }
      ]
    }
  ]
}
```

## 4. 启动

在仓库根目录执行：

```bash
cp -n .env.example .env
chmod +x setup-models.sh
./setup-models.sh
python3 scripts/verify_models.py --model-root assets/models/extracted

export HOST_UID="$(id -u)"
export HOST_GID="$(id -g)"
mkdir -p "${CUBE_AUDIO_ARTIFACT_DIR:-./deploy-artifacts}/logs"

docker compose \
  --project-name cube-audio-aios \
  -f compose.aios.yml \
  up -d --build
```

如果服务器无法直连 Hugging Face，可以使用 HTTPS 镜像下载；所有文件仍会按
固定 revision、大小和 SHA-256 校验，任何不一致都会失败：

```bash
QWEN3_ASR_ENDPOINT=https://hf-mirror.com ./setup-models.sh
```

默认监听宿主 `8088`。需要其他端口或持久化目录时，在启动前设置：

```bash
export CUBE_AUDIO_HOST_PORT=18088
export CUBE_AUDIO_ARTIFACT_DIR=/home/cube/cube-audio-data
```

正式 AIOS 服务还会加入已有外部 Docker 网络 `cube-network`，容器名保持
`cube-audio`，以兼容可能使用 `http://cube-audio:8088` 的内部调用。临时
canary 不得使用这个容器名。

模型目录也可以显式指定；该目录始终以只读方式挂载：

```bash
export CUBE_AUDIO_MODEL_DIR=/home/cube/cube-audio-models
```

只有该目录已经包含与 `MODEL_MANIFEST.json` 一致且校验通过的完整模型时，才可
使用自定义模型目录。

等待 Qwen 和说话人模型加载后检查：

```bash
docker compose \
  --project-name cube-audio-aios \
  -f compose.aios.yml \
  ps

curl --fail \
  "http://127.0.0.1:${CUBE_AUDIO_HOST_PORT:-8088}/avs/ready"
```

就绪结果必须包含：

```text
"status":"ready"
"asr_backend":"qwen3-asr-transformers"
```

## 5. testaudio 与 AIOS smoke

仓库自带旧链路使用过的公开普通话样例：

```text
src/audio/_assets/asr_example.wav
```

参考文本：

```text
欢迎大家来体验达摩院推出的语音识别模型。
```

严格检查 HTTP 状态、耗时、RTF 和旧 AIOS 字段合同：

```bash
python3 scripts/run_aios_http_smoke.py \
  --audio src/audio/_assets/asr_example.wav \
  --url "http://127.0.0.1:${CUBE_AUDIO_HOST_PORT:-8088}/avs/audio/v1/recognition" \
  --output "${CUBE_AUDIO_ARTIFACT_DIR:-./deploy-artifacts}/aios-testaudio.json"
```

脚本退出码为 `0` 才表示成功响应合同完全一致。单人 testaudio 只能验证
转写和接口；还要上传一段清晰的两人轮流对话，确认
`sentence_info[].spk` 至少出现两个稳定编号。

最终 AIOS 测试应由 AIOS 自身使用相同 `multipart/form-data` 请求调用正式
服务器地址，并确认下游节点能读取 `data[].text` 和
`data[].sentence_info[]`。仅运行 curl 或 smoke 脚本不能宣称 AIOS 整体
业务流程已经联调完成。

## 6. 停止与回退

停止新服务：

```bash
docker compose \
  --project-name cube-audio-aios \
  -f compose.aios.yml \
  down
```

再次启动：

```bash
docker compose \
  --project-name cube-audio-aios \
  -f compose.aios.yml \
  up -d --no-build
```

替换旧服务前不要删除旧容器。先记录并停止占用目标端口的唯一旧容器：

```bash
mapfile -t OLD_CIDS < <(
  docker ps \
    --filter "publish=${CUBE_AUDIO_HOST_PORT:-8088}" \
    --format '{{.ID}}'
)
test "${#OLD_CIDS[@]}" -eq 1
OLD_CID="${OLD_CIDS[0]}"
printf '%s\n' "$OLD_CID" \
  > "${CUBE_AUDIO_ARTIFACT_DIR:-./deploy-artifacts}/rollback-old-container.id"
docker stop "$OLD_CID"
```

如果新服务未通过 `/avs/ready`、testaudio 或 AIOS 流程，立即回退：

```bash
docker compose \
  --project-name cube-audio-aios \
  -f compose.aios.yml \
  down

docker start "$(
  cat "${CUBE_AUDIO_ARTIFACT_DIR:-./deploy-artifacts}/rollback-old-container.id"
)"
curl --fail \
  "http://127.0.0.1:${CUBE_AUDIO_HOST_PORT:-8088}/avs/ready"
```

只有新服务和 AIOS 实际流程均验收通过后，才能删除旧容器、旧工程和旧镜像。

## 7. 安全边界

此 Compose 不设置应用访问码，也不提供 TLS，只能部署在已确认可信且隔离的
VPN/内网。默认绑定 `0.0.0.0`；应通过防火墙只允许业务网段，或在启动前绑定
服务器的指定内网地址：

```bash
export CUBE_AUDIO_BIND_IP=192.168.3.146
```

禁止把该端口映射到公网。AIOS 的服务到服务文件上传不受浏览器安全上下文限制；
远程浏览器实时麦克风仍需要受信任的 HTTPS。
