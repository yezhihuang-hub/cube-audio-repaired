# syntax=docker/dockerfile:1

# Multi-architecture tag: Docker resolves the native amd64/arm64 manifest.
# Formal release automation may override PYTHON_IMAGE with a verified
# architecture-specific digest.
ARG PYTHON_IMAGE=python:3.11.15-slim-bookworm
FROM ${PYTHON_IMAGE}

ARG DEBIAN_MIRROR=https://mirrors.aliyun.com
ARG PYPI_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    APP_MODULE=main:app \
    APP_HOST=0.0.0.0 \
    APP_PORT=8088 \
    CUBE_ALLOW_INSECURE_LAN=false \
    AVS_MODEL_CONFIG__MODEL_PATH=/opt/cube-audio/models \
    AVS_MODEL_CONFIG__DISABLE_UPDATE=true \
    LOG_DIR=/opt/cube-audio/artifacts/logs \
    VOICEPRINT_STORE_PATH=/opt/cube-audio/artifacts/voiceprints.json \
    SHERPA_PROVIDER=cpu \
    QWEN3_ASR_BACKEND=sherpa-onnx \
    SHERPA_QWEN3_ASR_MODEL_PATH=/opt/cube-audio/models/sherpa-onnx-qwen3-asr-0.6B-fp32/model_0.6B \
    SHERPA_QWEN3_ENCODER_FILE=encoder.onnx \
    SHERPA_QWEN3_DECODER_FILE=decoder.onnx \
    SHERPA_QWEN3_MAX_TOTAL_LEN=512 \
    QWEN3_ASR_BATCH_SIZE=1 \
    QWEN3_ASR_MAX_NEW_TOKENS=256

RUN sed -i "s|http://deb.debian.org|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/cube-audio

COPY pyproject.toml README.md ./
COPY src/main.py ./src/main.py
COPY src/audio/ ./src/audio/

# The image build needs package-network access. Runtime is fully offline: the
# Qwen3 and speaker ONNX files are bind-mounted read-only by Compose.
RUN python -m pip install --no-cache-dir \
        --index-url "${PYPI_INDEX_URL}" . \
    && python -m pip check \
    && groupadd --system cube-audio \
    && useradd --system --gid cube-audio --home-dir /opt/cube-audio --no-create-home cube-audio \
    && mkdir -p /opt/cube-audio/models /opt/cube-audio/artifacts/logs \
    && chown -R cube-audio:cube-audio /opt/cube-audio/artifacts

USER cube-audio:cube-audio

EXPOSE 8088

HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=5 \
  CMD python -c "import os, urllib.request; request = urllib.request.Request('http://127.0.0.1:' + os.environ.get('APP_PORT', '8088') + '/avs/ready', headers={'X-Cube-Access-Code': os.environ.get('CUBE_LAN_ACCESS_CODE', '')}); urllib.request.urlopen(request, timeout=3).read()" || exit 1

CMD ["sh", "-c", "case \"${APP_HOST}\" in localhost|127.*|::1|'[::1]') ;; *) if [ -z \"${CUBE_LAN_ACCESS_CODE:-}\" ] && [ \"${CUBE_ALLOW_INSECURE_LAN:-false}\" != \"true\" ]; then echo 'Refusing no-code non-loopback startup: set CUBE_ALLOW_INSECURE_LAN=true only on a trusted LAN/VPN.' >&2; exit 64; fi ;; esac; exec python -m uvicorn \"${APP_MODULE}\" --host \"${APP_HOST}\" --port \"${APP_PORT}\""]
