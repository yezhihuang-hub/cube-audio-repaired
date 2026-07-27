# cube-audio 新链路：上手、接口与 AIOS 测试

> 这是当前版本的唯一接手入口。测试新服务请使用 `8088`，不要使用历史测试端口 `18088`。

## 1. 当前链路

```text
录音文件
  -> FFmpeg/音频解码，统一为 16 kHz 单声道
  -> Silero VAD 检测有效语音
  -> Pyannote 说话人分段
  -> ERes2Net-Large 提取声纹向量
  -> FastClustering 在整段录音内聚类说话人
  -> Qwen3-ASR-0.6B 分段转写
  -> 返回 AIOS 原接口格式
```

当前版本的要点：

- ASR 使用 `Qwen3-ASR-0.6B`，运行在 x86 CPU；
- 说话人是在整段录音内统一聚类，不按 30 秒重新编号；
- `hotwords` 会作为 Qwen 上下文词汇使用；
- `spk` 是当前文件内的匿名整数编号，例如 `0`、`1`，不是登记姓名；
- AIOS 仍调用原来的一个文件识别接口，不需要调用声纹登记等产品接口。

## 2. 已部署服务

连接公司 VPN 后使用：

| 用途 | 地址 |
| --- | --- |
| 产品网页 | `http://192.168.3.146:8088/` |
| 接口文档 | `http://192.168.3.146:8088/docs` |
| 就绪检查 | `http://192.168.3.146:8088/avs/ready` |
| 文件识别 | `POST http://192.168.3.146:8088/avs/audio/v1/recognition` |
| AIOS 容器内部地址 | `POST http://cube-audio:8088/avs/audio/v1/recognition` |

服务器当前信息：

```text
代码目录：/home/cube/cube-audio-qwen3
Git 分支：agent/qwen3-aios-direct
部署提交：2f3f65e70c26d99ee5fdac68ac4461e804bc4df7
正式容器：cube-audio
镜像：cube-audio-qwen3:0.6b
Docker 网络：cube-network
宿主端口：8088
聚类阈值：0.85
```

容器设置为 `restart: unless-stopped`。退出 SSH 不会关闭服务，服务器重启后也会自动启动。

当前不设置应用访问码，访问边界是公司 VPN/内网，禁止把 8088 暴露到公网。

## 3. 最快测试

### 3.1 对方通过网页测试

1. 连接公司 VPN；
2. 打开 `http://192.168.3.146:8088/`；
3. 进入“单识别”或“联合识别”；
4. 上传一段清晰录音并开始分析；
5. 先测单人录音，再测两人轮流说话的录音。

远程地址目前是普通 HTTP。文件上传可以正常使用，但浏览器会禁止远程 HTTP 网页调用麦克风；实时麦克风需要 HTTPS，这不影响 AIOS 上传录音文件。

### 3.2 直接调用接口

Linux：

```bash
curl --fail \
  -F "file=@/绝对路径/test.wav" \
  -F "language=zh-CN" \
  -F "hotwords=AIOS,摩尔线程" \
  http://192.168.3.146:8088/avs/audio/v1/recognition
```

Windows PowerShell：

```powershell
curl.exe --fail `
  -F "file=@D:\测试音频\test.wav" `
  -F "language=zh-CN" `
  -F "hotwords=AIOS,摩尔线程" `
  http://192.168.3.146:8088/avs/audio/v1/recognition
```

不需要热词时，直接省略 `hotwords`。

### 3.3 AIOS 测试

服务器上的实际业务容器已经配置为：

```text
LUYA_AUDIO_RECOGNITION_URL=http://cube-audio:8088/avs/audio/v1/recognition
```

因此 AIOS 不需要修改地址。请在 AIOS 原来的“上传录音并转写”流程中提交：

1. 一段 10～30 秒单人普通话；
2. 一段 30～90 秒、两人轮流说话的清晰录音；
3. 一段实际业务录音。

验收时确认：

- 请求没有 HTTP 错误；
- 返回 `code` 为 `200`；
- 文本没有只识别开头、后续大段丢失；
- `sentence_info` 中有时间和整数 `spk`；
- 两人录音能得到两个稳定的说话人编号；
- AIOS 后续页面或节点能够正常读取结果。

出现问题时请记录测试时间、文件名、音频时长、预计说话人数、页面截图或接口响应；如音频允许共享，再提供原始测试文件。

## 4. 接口参数

接口：

```text
POST /avs/audio/v1/recognition
Content-Type: multipart/form-data
```

| 参数 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `file` | 文件 | 是 | 无 | 待识别的 WAV、MP3、M4A 等录音 |
| `hotwords` | 字符串 | 否 | 空 | 逗号或中文标点分隔的上下文词汇 |
| `language` | 字符串 | 否 | `zh-CN` | 语言提示 |
| `diarize` | 布尔 | 否 | `true` | 是否区分说话人 |
| `num_speakers` | 整数 | 否 | 自动判断 | 已知人数时可传，例如 `2` |
| `allow_partial` | 布尔 | 否 | `false` | 个别分段失败时是否允许部分结果 |

原 AIOS 只发送 `file`、可选 `hotwords` 和可选 `language` 即可；新增参数都有默认值，不要求 AIOS 修改。

`hotwords` 是上下文提示，不是强制词表。它能提高项目名、设备名和专业术语的识别概率，但不能保证强制输出某个词。

## 5. 成功返回值

时间单位是毫秒，`spk` 必须是整数：

```json
{
  "code": 200,
  "message": "",
  "data": [
    {
      "key": "temp_xxx_test",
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

AIOS 主要读取：

```text
data[].text
data[].sentence_info[].text
data[].sentence_info[].start
data[].sentence_info[].end
data[].sentence_info[].spk
```

## 6. 当前已验证结果

正式 8088 服务已完成以下验证：

- `/avs/ready`：模型文件和 SHA 校验通过，Qwen worker 为 ready；
- Docker 内部：`cube-audio` 在 `cube-network` 中可被业务容器解析；
- 实际业务容器 `app-luya-luya-1` 使用自身配置地址上传真实 WAV，HTTP 200，返回字段合同通过；
- 5.55 秒单人录音：约 1.82 秒完成，RTF 约 `0.329`；
- 32 秒双人录音：约 15.81 秒完成，RTF 约 `0.494`，得到 2 个说话人。

这是 CPU 离线识别服务。长音频耗时会随语音长度、说话人数和音质变化；噪声、多人重叠说话和大量极短句也会降低说话人区分效果。

## 7. 服务器查看与重启

登录服务器后：

```bash
cd /home/cube/cube-audio-qwen3
```

查看状态：

```bash
docker compose \
  --project-name cube-audio-qwen3 \
  -f compose.aios.yml \
  ps

curl --fail http://127.0.0.1:8088/avs/ready
```

查看日志：

```bash
docker logs --tail 200 -f cube-audio
```

按 `Ctrl+C` 只退出日志查看，不会关闭服务。

重启：

```bash
docker restart cube-audio
```

容器被删除后重新创建：

```bash
cd /home/cube/cube-audio-qwen3
HOST_UID="$(id -u)" HOST_GID="$(id -g)" \
docker compose \
  --project-name cube-audio-qwen3 \
  -f compose.aios.yml \
  up -d --no-build
```

旧正式容器暂时保留为停止状态：

```text
cube-audio-rollback-20260727-224459
```

它只用于新服务故障时回滚，不要在正常测试时启动。历史测试端口 `18088` 也不是本次 AIOS 验收地址。

## 8. 新电脑本地运行

Windows 需要 Python 3.11、足够磁盘空间和网络：

```powershell
git clone https://github.com/yezhihuang-hub/cube-audio-repaired.git
Set-Location .\cube-audio-repaired
git switch agent/qwen3-aios-direct
.\setup-windows.ps1
.\quick-smoke.ps1
.\start-product.cmd
```

网页地址：

```text
http://127.0.0.1:8088/
```

保持启动窗口开启；按 `Ctrl+C` 停止本地服务。本地运行不会影响服务器上的正式服务。
