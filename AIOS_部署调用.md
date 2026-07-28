# cube-audio：AIOS 调用与服务器接手

最后更新：2026-07-28

## 1. 当前结论

服务器 `192.168.3.146:8088` 已切换到新链路：

```text
上传音频
  → FFmpeg 转为 16 kHz 单声道
  → Sherpa Silero VAD
  → Sherpa Pyannote 说话人分段
  → Sherpa ERes2Net-Large 声纹向量
  → Sherpa FastClustering 说话人聚类
  → Sherpa Qwen3-ASR-0.6B FP32 转写
  → 原 AIOS JSON
```

正式配置：

| 项目 | 当前值 |
| --- | --- |
| ASR | Qwen3-ASR-0.6B FP32 ONNX |
| 运行时 | Sherpa-ONNX 1.13.4，CPU |
| CPU 线程 | 16 |
| INT8 | 不使用 |
| 容器 | `cube-audio` |
| 镜像 | `cube-audio-sherpa-qwen3:0.6b-fp32` |
| 代码和模型 | `/home/cube/cube-audio-sherpa-qwen3` |
| Docker 网络 | `cube-network` |
| 正式端口 | `8088` |

32 逻辑核不等于单请求应设 32 线程。同机实测单请求 16 线程快于 32 线程；需要提高
整机吞吐量时，应先压测受控并发，而不是改成 INT8 或把单请求强行设为 32 线程。

历史服务均已保留：

- `18088`：旧 Paraformer 测试服务，未修改；
- `cube-audio-transformers-rollback-20260728-030021`：切换前的 Transformers
  容器，已停止，用于回滚；
- `/home/cube/cube-audio-qwen3` 和
  `/home/cube/cube-audio-repaired`：旧目录，不得删除。

## 2. 地址

连接公司 VPN/受信内网后：

| 用途 | 地址 |
| --- | --- |
| 产品网页 | `http://192.168.3.146:8088/` |
| OpenAPI | `http://192.168.3.146:8088/docs` |
| 就绪检查 | `http://192.168.3.146:8088/avs/ready` |
| 文件识别 | `POST http://192.168.3.146:8088/avs/audio/v1/recognition` |
| AIOS 容器内 | `POST http://cube-audio:8088/avs/audio/v1/recognition` |

服务没有访问码，只能放在公司 VPN/受信内网，不能映射到公网。

普通 HTTP 可以上传文件。远程浏览器会禁止 HTTP 页面调用麦克风；浏览器实时麦克风
需要可信 HTTPS/WSS，这不影响 AIOS 上传录音文件。

## 3. 原 AIOS 接口

```text
POST /avs/audio/v1/recognition
Content-Type: multipart/form-data
```

AIOS 只需发送原来的三个参数：

| 参数 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `file` | 文件 | 是 | 无 | WAV、MP3、M4A、FLAC 等录音 |
| `hotwords` | 字符串 | 否 | 空 | 当前请求的专业词提示 |
| `language` | 字符串 | 否 | `zh-CN` | 普通话传 `zh-CN` |

为兼容原 AIOS，上述三个参数不需要改变。新版还保留以下可选扩展参数；
AIOS 不传时，服务使用默认值：

| 参数 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `diarize` | 布尔 | 否 | `true` | 是否区分说话人 |
| `num_speakers` | 整数 | 否 | 自动判断 | 已知说话人数时传 `1～20`；未知时省略，不要传 `0` |
| `allow_partial` | 布尔 | 否 | `false` | 是否允许部分成功；原 AIOS 建议保持默认值 |

不传新增参数时，服务默认区分说话人，并且不返回部分失败结果。

成功响应只有以下字段；时间单位为毫秒，`spk` 是当前录音内的整数说话人编号：

```json
{
  "code": 200,
  "message": "",
  "data": [
    {
      "key": "temp_1785178751_meeting",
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

字段白名单：

```text
最外层：code, message, data
data[]：key, text, start, end, sentence_info
sentence_info[]：text, start, end, spk
```

一个上传文件成功时，`data` 中只有一个逻辑结果。

## 4. 热词

最简单的格式：

```text
AIOS,摩尔线程,美芝压缩机,威灵电器
```

热词通过当前请求自己的 Qwen3-ASR stream option 参与解码：

- 是解码上下文提示，不是识别后的字符串替换；
- 不保证目标词一定出现；
- 只影响当前请求，不会串到下一条音频；
- 最多 256 个词，规范化后总长度最多 4096 字符；
- 不需要时直接省略 `hotwords`，不要传 Swagger 的示例值 `string`。

语言常用值包括 `zh-CN`、`zh`、`yue`、`yue-HK`、`en`、`en-US`、
`en-GB`、`ja`、`ko`、`de`、`fr`、`es`、`ru`、`pt`、`it`、`ar`、
`hi`、`th` 和 `vi`。传 `auto` 时不强制指定语言，由模型判断。

服务器固定使用 Qwen3-ASR-0.6B FP32 ONNX、16 个 Sherpa 线程、
`batch_size=1`、最大总序列长度 512、最大新生成 token 数 256、
说话人聚类阈值 0.85 和最大分段长度 28 秒；这些不是普通请求参数。

## 5. 调用示例

Windows PowerShell：

```powershell
curl.exe --fail --show-error `
  -F "file=@D:\测试音频\meeting.wav" `
  -F "language=zh-CN" `
  -F "hotwords=AIOS,摩尔线程" `
  http://192.168.3.146:8088/avs/audio/v1/recognition
```

Linux：

```bash
curl --fail --show-error \
  -F "file=@/绝对路径/meeting.wav" \
  -F "language=zh-CN" \
  -F "hotwords=AIOS,摩尔线程" \
  http://192.168.3.146:8088/avs/audio/v1/recognition
```

Python：

```python
from pathlib import Path

import requests


audio_path = Path("/绝对路径/meeting.wav")
with audio_path.open("rb") as audio:
    response = requests.post(
        "http://192.168.3.146:8088/avs/audio/v1/recognition",
        files={"file": (audio_path.name, audio, "audio/wav")},
        data={"language": "zh-CN", "hotwords": "AIOS,摩尔线程"},
        timeout=7200,
    )

response.raise_for_status()
result = response.json()
assert result["code"] == 200
print(result["data"][0]["text"])
```

## 6. AIOS 对接

AIOS 与本服务都在 `cube-network` 时，使用：

```text
http://cube-audio:8088/avs/audio/v1/recognition
```

对接要求：

1. 方法是 `POST`；
2. 编码是 `multipart/form-data`；
3. `file` 必须是真实文件字段，不是服务器文件路径字符串；
4. 普通话传 `language=zh-CN`；
5. `hotwords` 可省略；
6. 长音频 HTTP 超时要足够长；
7. 只读取第 3 节的原合同字段。

服务器已验证 `cube-network` 内可以通过 `cube-audio:8088` 解析并访问服务。最终
业务验收仍应由 AIOS 提交一条真实录音，确认其后续节点能够读取返回值。

## 7. 当前服务器验收结果

正式切换前后均做了真实 HTTP 请求：

- 模型文件严格 SHA 校验：11/11 通过；
- 后端：`qwen3-asr-sherpa-onnx`；
- 精度：`fp32-onnx`；
- 说话人分段和独立声纹模型均成功加载；
- 5.55 秒单人样本：HTTP 200，原合同通过，外部正式地址 RTF `0.197`；
- 32 秒 AliMeeting 双人片段：HTTP 200，2 个说话人、3 个片段，RTF `0.240`；
- 有热词和无热词请求均为 HTTP 200；
- 正式容器健康，重启次数为 0；
- `18088` 旧服务仍健康。

服务器证据目录：

```text
/home/cube/cube-audio-sherpa-qwen3/deploy-artifacts-canary/
/home/cube/cube-audio-sherpa-qwen3/deploy-artifacts/cutover/
```

本地 A/B 完整报告：

```text
reports/17_Sherpa_Qwen3_FP32迁移与A-B验收.md
evidence/benchmarks/qwen3-sherpa-fp32-ab/
```

## 8. 日常查看和重启

登录服务器后：

```bash
cd /home/cube/cube-audio-sherpa-qwen3

docker ps --filter name='cube-audio'
curl --fail http://127.0.0.1:8088/avs/ready
docker logs --tail 200 cube-audio
```

重启正式服务：

```bash
docker restart cube-audio
curl --fail http://127.0.0.1:8088/avs/ready
```

退出 SSH 不会关闭服务；容器使用 `restart: unless-stopped`。

若容器被人工删除，重新创建：

```bash
cd /home/cube/cube-audio-sherpa-qwen3

HOST_UID="$(id -u)" \
HOST_GID="$(id -g)" \
CUBE_AUDIO_BIND_IP=0.0.0.0 \
CUBE_AUDIO_HOST_PORT=8088 \
CUBE_AUDIO_CONTAINER_NAME=cube-audio \
CUBE_AUDIO_NETWORK=cube-network \
CUBE_AUDIO_ARTIFACT_DIR=./deploy-artifacts \
docker compose \
  --project-name cube-audio-sherpa-prod \
  -f compose.aios.yml \
  up -d --no-build
```

## 9. 回滚

只有新链路出现严重故障并确认没有在途 AIOS 请求时才执行。

先验证回滚点，不能先停新服务：

```bash
old=cube-audio-transformers-rollback-20260728-030021

docker inspect "$old" \
  --format 'image={{.Config.Image}} status={{.State.Status}} mounts={{json .Mounts}}'
docker image inspect cube-audio-qwen3:0.6b >/dev/null
test -d /home/cube/cube-audio-qwen3/assets/models/extracted
test -d /home/cube/cube-audio-qwen3/deploy-artifacts
```

确认回滚点完整后：

```bash
set -euo pipefail

old=cube-audio-transformers-rollback-20260728-030021
failed="cube-audio-sherpa-failed-$(date +%Y%m%d-%H%M%S)"

docker stop --timeout 60 cube-audio
docker network disconnect cube-network cube-audio
docker rename cube-audio "$failed"

docker rename "$old" cube-audio
docker network connect --alias cube-audio cube-network cube-audio
docker start cube-audio
curl --fail http://127.0.0.1:8088/avs/ready
```

回滚成功前，不得删除新旧任一容器、镜像、模型或挂载目录。

## 10. 迁移到另一台 x86 CPU 服务器

目标服务器需要 Linux x86_64、Docker、Docker Compose、至少约 16 GB 可用内存和
约 10 GB 可用磁盘。简化步骤：

1. 克隆 GitHub 分支 `agent/qwen3-aios-direct` 到全新目录；
2. `install -m 600 .env.example .env`；
3. 执行 `bash setup-models.sh`；
4. 执行两个模型校验命令：

   ```bash
   python3 scripts/download_qwen3_asr_model.py --verify-only
   python3 scripts/verify_models.py --model-root assets/models/extracted
   ```

5. 先使用独立端口启动并验证，再切正式端口；
6. 保留旧容器、镜像和挂载目录，直到真实 AIOS 全流程验收结束。

不得在正在运行的旧服务目录里直接 `git pull` 或覆盖模型。
