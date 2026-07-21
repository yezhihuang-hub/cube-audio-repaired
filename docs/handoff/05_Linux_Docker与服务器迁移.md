# Linux、Docker 与服务器迁移

## 1. 建议服务器结构

```text
远程浏览器 --HTTPS/WSS--> Caddy/Nginx --127.0.0.1:8088--> 单个 cube-audio 实例
                                                        |-- 只读模型目录
                                                        `-- 可写 artifacts/日志/声纹库
```

远程浏览器麦克风必须运行在可信 HTTPS 安全上下文。当前临时访问码只适合受控试点，不是企业账号、权限、审计或公网安全体系。

## 2. Linux CPU 直接部署

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl unzip ffmpeg libsndfile1 python3.11-venv

git clone https://github.com/yezhihuang-hub/cube-audio-repaired.git
cd cube-audio-repaired
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[test]'
cp .env.example .env
./setup-models.sh
.venv/bin/python scripts/verify_models.py

.venv/bin/python -m uvicorn main:app \
  --app-dir src \
  --env-file .env \
  --host 127.0.0.1 \
  --port 8088
```

`setup-models.sh` 会先校验 Release ZIP 的固定大小与 SHA-256，再用仓库内的安全解包器兼容 Windows/ZIP 两种路径分隔符，拒绝绝对路径、目录穿越、重复归一化路径、符号链接和加密成员；解包后仍须通过六个模型文件和 manifest 的逐项校验。Ubuntu 24.04 默认只有 Python 3.12，不符合本项目 `<3.12` 合同，应直接使用下方 Docker 路线，不要临时混入未经验收的第三方 Python PPA。

正式服务交给 systemd 或容器管理，不要依赖交互终端。部署前把 `VOICEPRINT_STORE_PATH`、`LOG_DIR` 指向受控持久化磁盘。

## 3. Docker CPU

权威入口是仓库根 `Dockerfile`。模型不烘焙进镜像，运行时只读挂载；artifacts 独立可写持久化。

```bash
docker build -t cube-audio-repaired:0.4.0 .
mkdir -p deploy-artifacts/logs
export CUBE_LAN_ACCESS_CODE="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"

docker run -d \
  --name cube-audio-repaired \
  --restart unless-stopped \
  --user "$(id -u):$(id -g)" \
  -p 127.0.0.1:8088:8088 \
  --env-file .env \
  -e APP_HOST=0.0.0.0 \
  -e CUBE_LAN_ACCESS_CODE="$CUBE_LAN_ACCESS_CODE" \
  -e AVS_MODEL_CONFIG__MODEL_PATH=/opt/cube-audio/models \
  -e VOICEPRINT_STORE_PATH=/opt/cube-audio/artifacts/voiceprints.json \
  -e LOG_DIR=/opt/cube-audio/artifacts/logs \
  -v "$PWD/assets/models/extracted:/opt/cube-audio/models:ro" \
  -v "$PWD/deploy-artifacts:/opt/cube-audio/artifacts" \
  cube-audio-repaired:0.4.0
```

也可在仓库根先注入必需变量，再启动 compose：

```bash
export HOST_UID="$(id -u)"
export HOST_GID="$(id -g)"
export CUBE_LAN_ACCESS_CODE="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
mkdir -p deploy-artifacts/logs
docker compose -f docs/handoff/docker-compose.server.example.yml up -d --build
```

只启动一个应用 worker：当前 JSON 声纹库不是多进程事务数据库。当前 Dockerfile 在线安装 Python 依赖；完全断网构建没有随本仓库提供或验收。

服务器产品验收脚本会从进程环境读取 `CUBE_LAN_ACCESS_CODE`，并同时用于 HTTP 请求头和 WebSocket 首帧。验收 JSON/JSONL 不保存访问码原文。运行验收的终端必须注入与容器相同的值，不能通过关闭容器访问保护来绕过验收。

### 3.1 VPN 作为信任边界，不使用应用访问码

当组织明确把 VPN 身份与网络隔离作为访问边界、并接受“VPN 内所有用户都能登记和删除声纹”的权限模型时，可使用 Linux 专用的 `docker-compose.vpn.example.yml`。该模式不把 8088 暴露到任何物理网卡：容器使用 host network，但 Uvicorn 只绑定宿主回环地址 `127.0.0.1:8088`；唯一远程入口必须是宿主的 HTTPS/WSS 反向代理。不能把 `APP_HOST` 改成 `0.0.0.0`，也不能增加 `ports: 8088:8088`。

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
  up -d --build
```

Linux host networking 没有独立容器 IP，`ports` 映射不会生效，因此该 Compose 文件故意完全不声明 `ports`，并删除全部 Linux capabilities、禁止提权。启动后，服务器本机应能直接访问 `http://127.0.0.1:8088/avs/ready`，其他机器不应能访问 `http://服务器IP:8088`。反向代理必须安装在宿主机；若反代也放进容器，它同样必须使用 host network，否则其中的 `127.0.0.1` 会指向反代容器自身。反向代理的 443 入口必须只允许 VPN 网段或 VPN 网卡，并使用客户端信任的证书。VPN 模式不等于账号、角色、审计或细粒度声纹授权；需要这些能力时应恢复应用认证或接入组织统一身份系统。

## 4. 反向代理

Caddy 最小示意：

```caddyfile
audio.example.com {
    reverse_proxy 127.0.0.1:8088
}
```

Nginx 必须保留 WebSocket upgrade：

```nginx
location / {
    proxy_pass http://127.0.0.1:8088;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_set_header Host $host;
    proxy_read_timeout 1800s;
    client_max_body_size 1024m;
}
```

同时配置 TLS、来源防火墙、请求限速、日志脱敏、声纹访问授权和备份。仅把 Uvicorn 改成 `0.0.0.0` 不等于完成公网部署。

浏览器实时麦克风依赖 `getUserMedia()`，远程地址必须是可信 HTTPS 安全上下文；VPN 内的普通 HTTP IP 地址不会因为“在内网”就自动成为安全上下文。`http://127.0.0.1`/`localhost` 只适用于浏览器与服务位于同一台设备或 SSH 隧道的测试场景。

## 5. 迁移后验收

1. `scripts/verify_models.py` 六项全部通过；
2. `pip check` 通过；
3. `/avs/ready` 为 ready，ASR/声纹 SHA 与清单一致；
4. 仓库示例 WAV 普通 ASR 有文本；静音为 `no_speech=true`；
5. 登记、identify、联合命名输出通过；
6. WebSocket 在 stop 前至少返回一个命名 `segment`；
7. 重启后声纹库仍存在，模型挂载只读，artifacts 可写；
8. HTTPS/WSS 远程浏览器可授权麦克风；
9. 备份、恢复和回滚实际演练一次。

## 6. 当前证据边界

Windows CPU 的真实本机/LAN、HTTP、WebSocket 和模型链路已经实测。制作机没有 Docker/Podman，所以根 Dockerfile 是已审计的迁移路线，不应写成“已经在本机成功构建镜像”。接收方服务器仍必须执行上面的容器 smoke 并保存 image ID、health 和模型 SHA。
