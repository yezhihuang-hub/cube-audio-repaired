# 声迹工作台（cube-audio repaired）

这是原 `cube-audio` 的独立修复与公开交付工程。公开 Git 仓库包含修复代码、产品网页、测试代码、指标摘要和阶段报告；正式全精度模型放在同一 GitHub 项目的 Release，由安装脚本下载并按固定 SHA-256 校验。公开仓库不包含私人问题音频、声纹库或公开测试集原始大数据。

当前版本为 `0.4.0`，技术基线是 Python 3.11 + Sherpa-ONNX 1.13.4 CPU。它同时提供产品网页和兼容 API：本机模式打开 `http://127.0.0.1:8088/`，局域网共享模式由启动器显示实际访问地址，开发者仍可使用 `/docs`。完整链路已覆盖声纹登记、单声纹、单识别、文件联合识别、实时麦克风和带访问码的局域网共享；公开基准、产品设计、实现、总体验收和局域网验收记录见阶段 7–12 报告。

## 最快开始

新电脑从 GitHub 接收时：

```powershell
git clone https://github.com/yezhihuang-hub/cube-audio-repaired.git
Set-Location .\cube-audio-repaired
.\setup-windows.ps1
.\quick-smoke.ps1
.\start-product.ps1
```

接手人先读最短版 [`00_接手人直接照做.md`](docs/handoff/00_接手人直接照做.md)；需要完整链路、测试和迁移证据时再读 [`08_全工程总结与服务器接手测试指南.md`](docs/handoff/08_全工程总结与服务器接手测试指南.md)。

许可说明：原工程没有随附可证明覆盖全部源码的项目级 LICENSE，因此本仓库公开可见不等于自动授予复制、修改或商用许可；权利人确认权属后仍需补充正式 LICENSE/NOTICE。第三方模型和测试音频来源另有记录，详见 [`docs/handoff/06_能力边界_安全隐私与许可证.md`](docs/handoff/06_能力边界_安全隐私与许可证.md)。

本机已经有 `.venv`、`.env` 和模型时，只给当前电脑使用可双击：

```text
start-product.cmd
```

脚本会启动仅监听 `127.0.0.1` 的本地服务并打开浏览器。保持命令窗口开启；按 `Ctrl+C` 停止服务。如果 8088 已经有健康实例，脚本只打开页面，不会重复启动。

要让同一局域网的其他电脑或手机访问，先关闭占用同一端口的本地模式窗口，再双击：

```text
start-lan.cmd
```

发现可用私网地址时，窗口会显示一个 `[RECOMMENDED] http://局域网IP:8088/` 和本次启动的临时访问码。把这两项发给获准使用的人；对方打开网页后在“共享访问”区域输入访问码。模型、声纹库和推理仍只运行在服务主机，远程设备只负责网页和音频采集/上传。访问码不会进入网址，只在对方当前浏览器标签页的 `sessionStorage` 中保存，关闭标签页即清除。

工作台有五个入口：

- **声纹登记**：填写姓名，上传 WAV 或直接用麦克风录 5–10 秒；同名可多次登记；
- **单声纹**：判断一段声音是谁，或核验是否为指定人员；
- **单识别**：只转写内容，可选择匿名说话人分离；
- **联合识别**：同时转写、分离和查询声纹库，输出“时间 + 姓名/陌生人 + 内容”；
- **实时麦克风**：浏览器持续发送 16 kHz PCM16，每次自然停顿后立即出一句；Enter 只结束并冲刷最后一句。

首次使用实时或现场登记时，请允许浏览器访问麦克风。本机 `localhost/127.0.0.1` 可通过 HTTP 使用麦克风；其他设备以普通 `http://局域网IP` 打开时，浏览器只允许文件上传，实时麦克风和现场录制会被网页明确禁用，因为 `getUserMedia()` 要求可信 HTTPS 安全上下文。局域网远程麦克风的 HTTPS 启动方式见下文。

## 1. 目录约定

```text
cube-audio-repaired/
├── src/                         修复后的服务源码；Python 包根目录
│   └── audio/web/               无外部 CDN 的产品网页
├── tests/                       单元、集成、并发与回归测试
├── scripts/                     模型准备、服务冒烟与公开基准脚本
├── assets/models/extracted/     服务唯一读取的模型根；Release 下载后写入
├── evidence/                    公开指标摘要与小型测试记录
├── docs/handoff/                问题修复、模型和服务器迁移说明
├── start-product.cmd/.ps1       Windows 本机专用一键启动入口
├── start-lan.cmd/.ps1           Windows 局域网共享一键启动入口
├── quick-smoke.ps1              小型真实模型产品闭环验收
├── setup-windows.ps1            Windows 环境与模型一键安装
└── reports/                     每一阶段的可审计报告
```

完整公开测试集和本地运行产物不进入仓库；模型通过 GitHub Release 分发，不写进 Git 历史，也不烘焙进应用镜像。`artifacts/` 由本地测试和运行过程按需生成并保持在 Git 之外。

## 2. 模型布局

设置 `AVS_MODEL_CONFIG__MODEL_PATH` 指向 `assets/models/extracted`。旧变量 `MODEL_PATH_PREFIX` 仅为迁移兼容保留，新部署不要同时设置两者。目录内至少应有以下基线文件；服务启动时应检查真实必需文件，而不是只检查目录是否非空。

```text
assets/models/extracted/
├── sherpa-onnx-paraformer-zh-2024-03-09/
│   ├── model.onnx               原始精度 ASR 模型
│   └── tokens.txt
├── sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12/
│   └── model.onnx
├── sherpa-onnx-pyannote-segmentation-3-0/
│   └── model.onnx
├── 3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx  默认
└── silero_vad.onnx
```

`ASR_MODEL_FILE=model.onnx` 是正式精度基线；同仓库 `models-fp32-v1` Release 只携带上述已验收的全精度链路，不携带 INT8 或历史 CAM++ A/B 模型。若以后另行测试量化或替代模型，必须把结果单独标记，不能与当前全精度基线混报。`SPEAKER_EMBEDDING_MODEL_FILE` 默认选择 3D-Speaker 专用 ERes2Net-Large；同一个所选模型同时用于匿名 diarization 的聚类 embedding，以及独立的 enroll/verify/identify 声纹 embedding，避免两条链路预处理或模型不一致。每个模型文件都记录来源 URL、许可证、字节数和 SHA-256；缺失或校验不符时对应能力不可用。修复版运行时不自行访问上游模型源，只校验本地资产；首次安装由顶层脚本从本项目 Release 下载固定模型包。`AVS_MODEL_CONFIG__DISABLE_UPDATE` 仅保留配置兼容性。

## 3. Windows CPU 安装与启动

前置条件：64 位 CPython 3.11.15（至少保证 `>=3.11,<3.12`）和可用的模型目录。WAV、浏览器现场录音和实时麦克风不依赖 FFmpeg；若要上传 MP3/M4A/WebM 等压缩格式，则应把 FFmpeg 加入 `PATH` 并先用 `ffmpeg -version` 验证。

在 PowerShell 中执行：

```powershell
Set-Location .\cube-audio-repaired
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
Copy-Item .env.example .env
.\start-product.ps1
```

若本机的 `py` 启动器没有 3.11，可使用已安装的 3.11 解释器绝对路径创建环境。不要使用 3.12、3.13 或 3.14 运行正式基线，因为 Sherpa wheel、数值依赖与验收环境会发生变化。

`--app-dir src` 是本源码目录布局所必需的，否则未执行 editable install 的环境会报 `Could not import module "main"`。`--env-file .env` 同样必须保留，因为 ASR 精度模型、ERes2Net-Large、线程数和运行限额由该文件传入 worker；遗漏它可能触发自动模型候选而偏离验收配置。

若不使用启动脚本，等价命令为：

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --app-dir src --env-file .env --host 127.0.0.1 --port 8088
```

实时端口要求 WebSocket 传输依赖；项目已固定 `websockets==16.1`，`setup-windows.ps1` 会随其他依赖一起在线安装。缺少该依赖时 Uvicorn 只能处理 HTTP，浏览器实时入口会连接失败。

### 3.1 Windows 局域网共享

最简单的方式是双击 `start-lan.cmd`。PowerShell 等价命令为：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\start-lan.ps1
```

启动器会：

- 监听 `0.0.0.0:8088`，自动列出可分享的私网 IPv4 地址、网卡名和 Windows 网络类别；
- 每次生成 144-bit 临时访问码，并为全部 `/avs/*` HTTP API 和实时 WebSocket 启用访问控制；
- 自定义 `-AccessCode` 时只接受 16–128 位 Base64url 字符，降低过短口令风险并避免特殊字符进入启动环境；
- 带访问码等待模型 `/avs/ready` 后再打开本机浏览器；
- 不自动修改防火墙或网络类别；发现 Public 网络时红色警告；
- 发现 8088 被旧 `127.0.0.1` 实例占用时明确拒绝，不会把本地实例误报为共享实例；
- 正常按 `Ctrl+C` 或异常退出时清理本次启动的 Uvicorn 及其模型 worker，不影响其他端口上的用户进程。

如果 8088 正被本机模式占用，可以先在旧窗口按 `Ctrl+C`，或另用端口：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\start-lan.ps1 -Port 8089
```

如果可信的“专用网络”客户端仍被 Windows 防火墙阻挡，以管理员身份运行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\start-lan.ps1 -OpenFirewall
```

该参数只建立 `Private` Profile、TCP 8088、`LocalSubnet` 来源、且限定当前 Python 程序的入站规则，绝不开放 Public Profile。若同名规则已存在，启动器会核验端口、地址、程序等范围，不匹配就拒绝复用。持久规则可在管理员 PowerShell 中用 `-RemoveFirewall` 明确删除：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\start-lan.ps1 -Port 8088 -RemoveFirewall
```

若当前 Wi-Fi 被 Windows 标记为“公用网络”，Private 规则不会生效；只能在确认该网络可信后，由用户在 Windows 设置中手动改为“专用网络”。不要在酒店、机场或其他不可信 Wi-Fi 上开放服务。

远程实时麦克风必须使用客户端信任、且证书 SAN 覆盖共享 DNS 名或 IPv4 地址的证书：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\start-lan.ps1 `
  -Port 8443 `
  -ShareHost cube-audio.lan `
  -SslCertFile .\certs\cube-audio.pem `
  -SslKeyFile .\certs\cube-audio-key.pem
```

`-ShareHost` 必须填写证书 SAN 覆盖的 DNS 名或 IPv4 地址；启动器会把它用于推荐分享地址，而就绪检查仍在本机完成。此时网页和 WebSocket 自动使用 HTTPS/WSS。自签名但未被客户端信任的证书不能算正式解决方案。当前访问码是受控局域网的轻量保护，不是用户账号、权限角色或互联网级认证；不得把 8088 直接做路由器端口映射或暴露到公网。

## 4. Linux CPU 启动

Debian/Ubuntu 示例：

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg libsndfile1
cd /path/to/cube-audio-repaired
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[test]'
cp .env.example .env
./setup-models.sh
.venv/bin/python scripts/verify_models.py
.venv/bin/python -m uvicorn main:app --app-dir src --env-file .env --host 127.0.0.1 --port 8088
```

正式报告必须记录操作系统、CPU、Python、Sherpa-ONNX、NumPy、SoundFile、线程数、模型 SHA-256 和完整启动参数。不能从外部 `onnxruntime` provider 列表推断 Sherpa wheel 是否使用 GPU；本项目验收固定使用普通 CPU wheel。

## 5. 健康检查与最小请求

模型就绪后：

```powershell
Invoke-RestMethod http://127.0.0.1:8088/avs/health
curl.exe -X POST http://127.0.0.1:8088/avs/audio/v1/recognition `
  -F "file=@src/audio/_assets/asr_example.wav"
```

健康检查必须区分“进程存活”和“模型已就绪”。正式冒烟应检查：业务码、完整聚合响应、音频元数据、非空转写，以及模型/worker 的 ready 状态。

Recognition 仍使用 multipart 表单。与说话人数有关的参数是：

- `diarize=true|false`：是否运行匿名说话人分离；
- `num_speakers=1..20`：可选的已知说话人数，只能与 `diarize=true` 一起使用；省略时由聚类自动推断；
- `allow_partial=true|false`：是否允许个别真实音频段失败后返回显式部分结果。

`DIARIZATION_CLUSTER_THRESHOLD=0.85` 仅保留为**历史问题域回归参数**。早期扫描使用的 speaker embedding 链路与最终 ERes2Net-Large 不同；切换最终模型后，同一条 193.8 秒问题音频在 0.85 下实际输出 3 个匿名 cluster。该录音没有人工 RTTM，因而既不能判断 2 个还是 3 个 cluster 更准确，也不能计算 DER/JER。Sherpa 官方没有给出本模型组合的推荐值；在带 RTTM 的公开 Eval 集完成阈值选择、并在独立 Test 集冻结验收前，不声明 0.85 为最佳阈值或自动人数准确率。若业务先验明确知道人数，可在单次请求中传 `num_speakers=N`，但结果必须标记为 oracle speaker-count，不能伪装成自动人数估计。

产品新增接口：

- `POST /avs/audio/v1/recognition/identified`：文件 ASR + diarization + 登记身份映射；
- `WS /avs/audio/v1/realtime`：首包为 `start` JSON，随后为 little-endian 16 kHz 单声道 PCM16，`stop` 只结束会话；
- 原 `/recognition` 和 `/speaker/*` 全部保留。

未知身份处理边界：文件联合识别按匿名 diarization cluster 标为“陌生人1、2……”；实时识别在当前 WebSocket 会话内按 embedding centroid 聚类。陌生人标签不会自动写入持久声纹库，也不保证跨会话是同一个人。

## 6. 离线安装

当前公开仓库提供经过固定哈希验收的 **Linux x86_64 / CPython 3.11 Python wheelhouse**。它位于独立 Release [`wheelhouse-linux-cp311-v1`](https://github.com/yezhihuang-hub/cube-audio-repaired/releases/tag/wheelhouse-linux-cp311-v1)，不放进 Git 历史。服务器先执行：

```bash
chmod +x setup-wheelhouse.sh
./setup-wheelhouse.sh
```

脚本固定校验 ZIP 的 `39,876,072` 字节大小和 SHA-256 `eb21ffc682652a16bc0148154d39ba989cb81dc4aff8f3b6c883dc6de8d6dee2`，安全解包后再锚定内层清单自身并校验全部载荷，最终写入 `wheelhouse/linux-x86_64-cp311/`。34 个 wheel 由 build/runtime/test 三份哈希锁以 3/24/7 的闭包分组；Docker 的 Python 安装层使用 `RUN --network=none`、`--no-index` 和 `--require-hashes`，不会回退到 PyPI。

该资产不能用于 Windows、ARM64 或 Python 3.12。它只让 Python 依赖离线且可复现；首次基础镜像拉取、Debian `apt` 系统包和模型 Release 仍需要网络或预先准备的离线等价物。完整合同、失败根因和服务器命令见 [`docs/handoff/LINUX_WHEELHOUSE_NOTES.md`](docs/handoff/LINUX_WHEELHOUSE_NOTES.md)。

## 7. Linux CPU Docker

镜像不包含模型和数据集。先恢复并验证 wheelhouse，再构建：

```bash
./setup-wheelhouse.sh
docker build -t cube-audio-repaired:cpu .
export CUBE_LAN_ACCESS_CODE="$(python3 -c 'import secrets; print(secrets.token_urlsafe(18))')"
mkdir -p deploy-artifacts/logs
docker run --rm --name cube-audio-repaired \
  --user "$(id -u):$(id -g)" \
  -p 127.0.0.1:8088:8088 \
  --env-file .env \
  -e CUBE_LAN_ACCESS_CODE="$CUBE_LAN_ACCESS_CODE" \
  -e AVS_MODEL_CONFIG__MODEL_PATH=/opt/cube-audio/models \
  -e VOICEPRINT_STORE_PATH=/opt/cube-audio/artifacts/voiceprints.json \
  -e LOG_DIR=/opt/cube-audio/artifacts/logs \
  -v "$PWD/assets/models/extracted:/opt/cube-audio/models:ro" \
  -v "$PWD/deploy-artifacts:/opt/cube-audio/artifacts" \
  cube-audio-repaired:cpu
```

当前 Dockerfile 已固定 `python:3.11.15-slim-bookworm` 的 Linux/amd64 manifest digest，并对 Python 依赖执行强制断网、哈希锁安装；基础镜像和 Debian `apt` 仍是联网层。正式验收还应记录最终 image ID。Dockerfile 默认非 root 运行，只开放 8088；非回环监听若没有在运行时注入 `CUBE_LAN_ACCESS_CODE` 会以退出码 64 拒绝启动，健康检查也会带该访问码。访问码不是镜像层 ENV，不能写入 Dockerfile 或构建参数。不需要 AMD 设备、`ipc: host`、额外 capability 或私有网络。模型挂载为只读，输出目录单独可写。

组织若明确选择“VPN 本身即访问边界、应用不再要求访问码”，应使用 `docs/handoff/docker-compose.vpn.example.yml`：它仅适用于 Linux Docker host network，强制 Uvicorn 绑定宿主 `127.0.0.1:8088`，不声明端口映射；远程用户只能通过限定 VPN 来源的 HTTPS/WSS 反向代理进入。VPN 内普通 HTTP 地址仍不能提供浏览器麦克风安全上下文，且该模式意味着所有 VPN 用户都拥有当前声纹接口能力。

## 8. 配置和凭据

从 `.env.example` 复制本地 `.env`，但不要提交 `.env`。当前 CPU/offline 路线不需要数据库、Redis、MinIO、LLM、对象存储或私有镜像凭据，因此不再提供这些无关默认值。

- 应用配置只通过环境变量或部署平台 secret 注入；代码、Dockerfile、compose、构建脚本和报告中不得出现真实用户名、密码、token、access key 或内网基础设施默认凭据。
- 私有镜像认证使用本机 credential helper、`docker login` 的标准输入或 CI secret；不要把凭据写成 Docker build argument，因为它可能进入镜像历史。
- 若未来必须访问私有模型镜像，优先传入短期 token 的文件路径（例如 `MODEL_MIRROR_TOKEN_FILE`），由运行时 secret mount 提供；不要把 token 写入 URL 或 `.env.example`。
- 已在旧下载件或历史镜像中出现的凭据必须在真实系统中轮换；从新目录删除字符串不能替代轮换。

## 9. 数据集与基准输出

公开验收数据按能力隔离：

```text
datasets/
├── aishell-1/                   ASR：正式 test 7,176 条
├── alimeeting/                  diarization：Eval 远场第一通道
├── 3d-speaker-test/             声纹快速基线
└── cn-celeb1-v2/                声纹正式 trials

artifacts/benchmarks/
├── asr/                         逐条 JSONL、CER、RTF、失败清单
├── diarization/                 RTTM、DER/JER、人数误差
└── speaker-verification/        trial scores、EER、minDCF
```

下载来源、许可证、大小、哈希和解压清单必须与结果一起保存。ASR、匿名说话人分离和已知身份声纹是三种独立能力，分别使用 CER、DER/JER、EER/minDCF，不得合成一个模糊的“准确率”。

## 10. 测试入口

纯本地测试可执行：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

包含真实 HTTP、193.8 秒长音频和真实 WebSocket 的完整产品回归，需要先启动服务，再设置 `ASR_TEST_BASE_URL`、`ASR_LONG_AUDIO_FIXTURE` 和 `REALTIME_TEST_URL`。共享模式测试还可设置 `ASR_TEST_ACCESS_CODE` 和 `REALTIME_TEST_ACCESS_CODE`。当前权威口径为：无 live 服务 `129 passed, 5 skipped`；历史真实 HTTP/WebSocket 服务 `122 passed, 1 skipped`；唯一的 193.8 秒长音频项随后单独 `1 passed in 62.32s`。产品 acceptance 六项全部通过。Chrome 另行实测了共享访问码、文件联合识别、远程 HTTP 麦克风安全提示以及桌面/移动布局；详细边界见 handoff 文档和阶段报告。

命名产品闭环可复跑：

```powershell
.\.venv\Scripts\python.exe scripts\run_product_acceptance.py `
  --base-url http://127.0.0.1:8088 `
  --audio src\audio\_assets\asr_example.wav `
  --speaker-id 张三 `
  --output-dir artifacts\product-acceptance
```

该脚本会真实执行登记、单声纹、旧 ASR、联合识别和实时 WebSocket，并保存完整 JSON/JSONL；不要对含真实人员的生产声纹库随意运行测试登记。
服务启用了共享访问码时，先在验收进程环境中设置同一个 `CUBE_LAN_ACCESS_CODE`。脚本会把它用于 HTTP 请求头和 WebSocket 首帧，但验收产物只记录是否提供访问码，不保存访问码原文；落盘前还会递归移除接口响应中的精确 `embedding` 字段，只保留维度、模型身份、分数和文本等复核信息。实际声纹库仍是敏感生物特征数据，必须独立保护。

## 11. 报告索引

- [`01_现状结构与设计审计.md`](reports/01_现状结构与设计审计.md)
- [`02_问题复现与根因分析.md`](reports/02_问题复现与根因分析.md)
- [`03_公开基准调研与技术路线决策.md`](reports/03_公开基准调研与技术路线决策.md)
- [`04_实现与可复现交付.md`](reports/04_实现与可复现交付.md)
- [`05_最佳声纹模型选择与切换.md`](reports/05_最佳声纹模型选择与切换.md)
- [`06_最终回归与问题音频复验.md`](reports/06_最终回归与问题音频复验.md)
- [`07_公开基准最终验收.md`](reports/07_公开基准最终验收.md)
- [`08_产品化设计与实时协议.md`](reports/08_产品化设计与实时协议.md)
- [`09_产品化实现交付.md`](reports/09_产品化实现交付.md)
- [`10_产品化最终验收.md`](reports/10_产品化最终验收.md)（本轮最终报告）
- [`11_工程总体验收与迁移交付说明.md`](reports/11_工程总体验收与迁移交付说明.md)（总体验收、原版差异与迁移手册）
- [`12_局域网共享模式实现与验收.md`](reports/12_局域网共享模式实现与验收.md)（共享启动、访问控制、HTTPS 边界与真实 WLAN 验收）
- [`13_多人对话与陌生人区分公开集调研及实测.md`](reports/13_多人对话与陌生人区分公开集调研及实测.md)（AliMeeting 远场边界与四人轮流说话验收）
- [`14_完整迁移交付包制作与独立验收.md`](reports/14_完整迁移交付包制作与独立验收.md)（历史阶段快照；当前已由 GitHub 仓库 + 模型 Release 交付方式取代）
- [`15_GitHub公开发布与远端回拉验收.md`](reports/15_GitHub公开发布与远端回拉验收.md)（公开仓库、模型 Release、CRLF 门禁修复与全新克隆实测）
