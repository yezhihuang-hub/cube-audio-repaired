# Xbox 正式 8088 替换与 AIOS 合同验收

验收日期：2026-07-28

## 1. 当前正式服务

- 设备：`192.168.3.206`（ARM64 Xbox）
- 正式端口：`8088`
- 正式容器：`cube-audio`
- 正式镜像：`cube-audio-sherpa-qwen3:0.6b-fp32`
- ASR：Qwen3-ASR 0.6B FP32，Sherpa-ONNX CPU 后端
- 说话人链路：Silero VAD、ERes2Net 声纹嵌入、SpectralCluster 聚类
- 容器策略：`restart: unless-stopped`
- AIOS Docker 网络：`cube-network`

正式服务已经替换完成，模型校验与 `/avs/ready` 均通过。

## 2. AIOS 调用地址

同一 Xbox Docker 网络中的 AIOS：

```text
http://cube-audio:8088/avs/audio/v1/recognition
```

连接同一内网或 VPN 的其他设备：

```text
http://192.168.3.206:8088/avs/audio/v1/recognition
```

接口文档：

```text
http://192.168.3.206:8088/docs
```

## 3. 原接口合同保持不变

请求方法和路径：

```text
POST /avs/audio/v1/recognition
Content-Type: multipart/form-data
```

公开请求字段与旧服务逐项一致：

| 字段 | 类型 | 必填 | 默认值 |
|---|---|---:|---|
| `file` | 音频文件 | 是 | 无 |
| `hotwords` | string | 否 | null |
| `language` | string | 否 | `zh-CN` |

接口内部仍默认开启说话人区分。产品网页需要的高级控制已放到独立入口，不会改变 AIOS 原接口。

返回 JSON 字段与旧服务逐层一致：

```text
code
message
data[]
  key
  text
  start
  end
  sentence_info[]
    text
    start
    end
    spk
```

`spk` 继续返回整数。

## 4. 实际验收结果

- 本地完整自动化测试：`213 passed, 5 skipped`
- 新旧 OpenAPI 对比：字段、必填项和响应状态定义完全一致
- 正式 `8088` 文件上传测试：HTTP 200
- 正式返回结构与旧服务：完全一致
- 同一公开双人音频：
  - 新服务：识别为 2 人
  - 旧服务：误拆为 3 人
- Xbox 宿主机访问 `/avs/ready`：HTTP 200
- 当前电脑经 VPN 访问 `/avs/ready`：HTTP 200
- `cube-network` 内部解析 `cube-audio`：成功
- Docker 网络内部访问 `http://cube-audio:8088/avs/ready`：HTTP 200

## 5. 服务器文件位置

```text
/home/cube/cube-audio-qwen3-aios
```

正式运行日志与验收输出：

```text
/home/cube/cube-audio-qwen3-aios/deploy-artifacts/production
```

候选期的新旧合同对照结果：

```text
/home/cube/cube-audio-qwen3-aios/deploy-artifacts/spectral-candidate
```

## 6. 查看服务

```bash
docker ps --filter name='^/cube-audio$'
curl --fail http://127.0.0.1:8088/avs/ready
docker logs --tail 100 cube-audio
```

## 7. 回滚保障

旧厂商容器未删除，保留为：

```text
cube-audio-legacy-pre-qwen3
```

旧容器当前为停止状态，并已关闭自动重启，避免与新服务争抢 `8088`。只有在确认需要回滚时，才应停止并移除新容器，再恢复旧容器名称和启动策略。
