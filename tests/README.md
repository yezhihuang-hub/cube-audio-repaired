# 测试体系

## 本地单元与脚本 smoke

```powershell
python -m unittest discover -s tests -v
```

也可在已安装 test extra 的环境运行：

```powershell
pytest -q tests
```

覆盖范围：

- 44.1 kHz 双声道 WAV 统一为 16 kHz mono PCM16/float32；
- 数字静音、低能量静音、非有限波形与真实能量边界；
- request_id worker READY 握手、乱序并发返回隔离、超时后陈旧结果隔离；
- 长音频单文档聚合、重叠重复去除、真实重叠 speaker 保留、失败段 `partial` 传播；
- 声纹 cosine、归一化、阈值包含语义、注册中心与 identify 排名；
- CER S/D/I、EER、minDCF、RTTM DER/JER 的固定算例；
- 三套公开基准脚本对假 HTTP 服务的端到端产物检查。

依赖尚未安装时，与生产模块直接相关的测试会显示 `skip`；这不等于通过。正式验收环境必须安装完整项目依赖并确保这些测试实际执行。

## 真实 HTTP 合同测试

默认不会启动或连接服务。服务已就绪后：

```powershell
$env:ASR_TEST_BASE_URL = "http://127.0.0.1:8088"
$env:ASR_LONG_AUDIO_FIXTURE = "C:\path\to\your\long-multispeaker-test.wav"
python -m unittest tests.test_http_contract -v
```

可选变量：

- `ASR_SPEECH_FIXTURE`：已知包含语音的短 WAV；默认用项目预热音频；
- `ASR_HTTP_CONCURRENCY_ROUNDS`：语音/静音并发轮数，默认 2；
- `ASR_TEST_TIMEOUT`：单次 HTTP 秒级超时，默认 600。
- `ASR_TEST_ACCESS_CODE`：局域网共享模式的 `X-Cube-Access-Code`；本机无保护模式留空。

真实实时 WebSocket 合同测试还可设置：

```powershell
$env:REALTIME_TEST_URL = "ws://127.0.0.1:8088/avs/audio/v1/realtime"
$env:REALTIME_TEST_ACCESS_CODE = ""  # 共享模式填写本次启动码
pytest -q tests/test_realtime_live_contract.py
```

真实合同会检查静音无幻觉、双声道 WAV 归一化元数据、语音与静音并发不串单、长音频保持 `data[0]` 单文档兼容且没有精确重复 segment。
