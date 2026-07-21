# Linux CPython 3.11 wheelhouse 说明

本文说明服务器首次 Docker 构建失败的原因、Linux wheelhouse 的固定发布合同，以及接收方下一次部署和验收命令。它只解决 Python 依赖下载，不代表整个镜像已经可以在完全断网环境构建。

## 1. 这次失败发生在哪里

服务器已经成功完成以下步骤：

- 拉取 `python:3.11.15-slim-bookworm` 基础镜像；
- 在镜像内执行 Debian `apt-get update`；
- 安装 `ca-certificates`、`ffmpeg` 和 `libsndfile1`；
- 把工程源码复制进构建上下文。

失败发生在旧 Docker 构建步骤 `python -m pip install .`。项目采用 PEP 517，pip 会先创建隔离构建环境，再根据 `pyproject.toml` 安装构建依赖：

```text
setuptools>=80,<84
wheel>=0.45,<1
```

服务器日志中的关键错误是：

```text
Could not find a version that satisfies the requirement setuptools<84,>=80
(from versions: none)
```

该区间本身并非无解；兼容 CPython 3.11 的 setuptools 版本真实存在。`from versions: none` 表示 BuildKit 内的 pip 没有从当前 Python 包索引获得任何候选包，常见原因包括 PyPI 出口、DNS、代理或企业镜像配置不可用。此时安装甚至尚未进入 FastAPI、Sherpa-ONNX 等应用运行依赖阶段，因此不是模型文件损坏、Python 版本不兼容或 ASR/声纹代码错误。

还要注意：Compose 的 `env_file` 只注入运行时容器，不会自动修复 Docker 的构建阶段网络和代理。

## 2. 固定 Release 合同

Linux wheelhouse 使用同一公开仓库的独立 GitHub Release：

- tag：`wheelhouse-linux-cp311-v1`
- 资产：`cube-audio-wheelhouse-linux-x86_64-cp311-v1.zip`
- 预期 URL：<https://github.com/yezhihuang-hub/cube-audio-repaired/releases/download/wheelhouse-linux-cp311-v1/cube-audio-wheelhouse-linux-x86_64-cp311-v1.zip>
- 固定字节数：`39,876,072`
- 固定 SHA-256：`eb21ffc682652a16bc0148154d39ba989cb81dc4aff8f3b6c883dc6de8d6dee2`
- 安装目录：`wheelhouse/linux-x86_64-cp311/`
- 内层清单：`SHA256SUMS`
- 构建锁：`requirements-build.lock.txt`
- 运行锁：`requirements-runtime.lock.txt`
- 测试锁：`requirements-test.lock.txt`

ZIP 固定包含 39 个成员：34 个 wheel、1 份 README、3 份锁文件和 `SHA256SUMS`。内层清单有 38 行，覆盖除清单自身之外的全部文件；build/runtime/test 三份锁分别固定 3、24、7 个包，并且所有锁哈希都必须与对应 wheel 一致。

该资产仅适用于 Linux x86_64、CPython 3.11 和当前固定依赖合同。它不能给 Windows 使用，也不能直接给 ARM64、CPython 3.12 或其他平台复用。

仓库根的 `setup-wheelhouse.sh` 是权威恢复入口。脚本会下载固定 Release，校验 ZIP 的固定大小和 SHA-256，安全解包；随后先用脚本内固定值校验 `SHA256SUMS` 自身，再用该清单逐项校验全部 38 个载荷，最后原子地写入上述固定目录。任何一层不匹配都必须失败关闭，不能仅凭“文件存在”或仅信任包内自带清单继续构建。

## 3. 服务器下一步命令

在服务器的 SSH 窗口执行：

```bash
cd /home/cube/cube-audio-repaired

git pull --ff-only
git rev-parse HEAD

chmod +x setup-wheelhouse.sh setup-models.sh
./setup-wheelhouse.sh
./setup-models.sh

python3 scripts/verify_models.py --json
```

如果固定 Release ZIP 已由受控通道复制到服务器，可用本地归档覆盖下载来源：

```bash
WHEELHOUSE_ARCHIVE=/受控路径/cube-audio-wheelhouse-linux-x86_64-cp311-v1.zip \
  ./setup-wheelhouse.sh
```

本地覆盖只跳过下载，不跳过脚本内固定的 ZIP 大小、SHA-256、安全解包和内层清单校验。

只有 wheelhouse 和模型两套校验都成功，才继续构建 VPN 无访问码实例：

```bash
export HOST_UID="$(id -u)"
export HOST_GID="$(id -g)"
mkdir -p deploy-artifacts/logs

docker compose \
  --project-name cube-audio-vpn \
  -f docs/handoff/docker-compose.vpn.example.yml \
  config --quiet

docker compose \
  --project-name cube-audio-vpn \
  -f docs/handoff/docker-compose.vpn.example.yml \
  build --pull

docker compose \
  --project-name cube-audio-vpn \
  -f docs/handoff/docker-compose.vpn.example.yml \
  up -d

docker compose \
  --project-name cube-audio-vpn \
  -f docs/handoff/docker-compose.vpn.example.yml \
  ps

docker compose \
  --project-name cube-audio-vpn \
  -f docs/handoff/docker-compose.vpn.example.yml \
  logs --tail=200 cube-audio

curl --fail --show-error http://127.0.0.1:8088/avs/ready
```

不要在 wheelhouse 校验失败后改用 `pip install` 临时访问公网；那会使最终镜像失去固定依赖和可复现证据。也不要在 VPN 模式中把应用改为监听 `0.0.0.0` 或添加 `8088:8088` 端口映射。

## 4. 镜像内的离线 Python 安装顺序

Docker 构建中的 Python 部分必须按以下语义执行：

```bash
python -m pip install \
  --no-index \
  --find-links=wheelhouse/linux-x86_64-cp311 \
  --require-hashes \
  -r wheelhouse/linux-x86_64-cp311/requirements-build.lock.txt

python -m pip install \
  --no-index \
  --find-links=wheelhouse/linux-x86_64-cp311 \
  --require-hashes \
  -r wheelhouse/linux-x86_64-cp311/requirements-runtime.lock.txt

python -m pip install \
  --no-cache-dir \
  --no-index \
  --find-links=wheelhouse/linux-x86_64-cp311 \
  --no-deps \
  --no-build-isolation \
  .
python -m pip check
```

顺序不能颠倒：先安装构建工具及其闭包，再安装固定运行依赖，最后在关闭 build isolation 且禁止依赖解析的情况下安装本工程。测试锁只在测试/验收环境中追加，不应为了运行生产服务而安装：

```bash
python -m pip install \
  --no-index \
  --find-links=wheelhouse/linux-x86_64-cp311 \
  --require-hashes \
  -r wheelhouse/linux-x86_64-cp311/requirements-test.lock.txt
```

如果这一阶段仍出现访问 `pypi.org`、企业 Python 镜像或其他索引的日志，说明离线合同没有生效；如果在 `--no-index` 下报告 `No matching distribution found`，说明 wheelhouse、锁文件或目标平台不一致，均应停止构建。

## 5. 校验和验收标准

### wheelhouse 成功

- `setup-wheelhouse.sh` 正常退出，并明确报告 ZIP 与内层 `SHA256SUMS` 均通过；
- 下载资产恰为 `39,876,072` 字节，SHA-256 恰为 `eb21ffc682652a16bc0148154d39ba989cb81dc4aff8f3b6c883dc6de8d6dee2`；
- 固定目录和三个锁文件存在；
- Docker 的 Python 安装层使用 `--no-index`、`--require-hashes`，且无需 Python 包索引；
- 镜像内 `python -m pip check` 返回成功；
- 不出现缺 wheel、哈希不匹配、第三方依赖从 sdist 临时编译或访问包索引的行为；工程本体仍按上面的固定本地源码步骤安装。

### 服务成功

- Compose `config --quiet`、`build` 和 `up -d` 都返回 0；
- `docker compose ps` 显示实例运行并最终为 healthy；
- 宿主机无访问码请求 `http://127.0.0.1:8088/avs/ready` 返回 ready；
- ready 数据中的 ASR 与声纹模型 SHA-256 与模型清单一致；
- 后续经 HTTPS/WSS 反向代理完成 ASR、登记、identify、联合识别和实时麦克风验收。

### 必须判定失败

- Release URL 不存在、下载不完整、ZIP 大小或 SHA-256 不匹配；
- 内层 `SHA256SUMS` 任意一项失败、文件缺失或出现未签收的替换文件；
- wheelhouse 平台不是 Linux x86_64 CPython 3.11；
- pip 尝试联网、解析到锁文件之外的版本或 `pip check` 失败；
- Docker 构建成功但容器反复重启、unhealthy，或 `/avs/ready` 不是 ready；
- 模型校验失败。模型和 wheelhouse 是两套独立门禁，不能互相替代。

## 6. 它不等于“整机完全离线”

wheelhouse 只覆盖 Python 构建、运行和测试依赖。当前 Docker 路线仍可能需要网络来获得：

- `python:3.11.15-slim-bookworm` 基础镜像；
- Debian `apt` 元数据及 `ca-certificates`、`ffmpeg`、`libsndfile1` 和传递系统包；
- 首次下载的模型 Release；
- Git 仓库本身；
- HTTPS 证书、反向代理软件及其系统更新。

因此，当前交付应表述为“Python 依赖可在 Docker 构建中离线、固定哈希安装”，而不是“服务器可完全断网从零部署”。真正的完全离线部署还需预先保存并校验基础镜像、准备受控 Debian 包源或已验收的预构建镜像、离线携带模型与源码，并在断网空环境重新执行完整验收。
