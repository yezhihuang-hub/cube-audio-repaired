# syntax=docker/dockerfile:1

# Linux/amd64 manifest digest for python:3.11.15-slim-bookworm.
ARG PYTHON_IMAGE=python:3.11.15-slim-bookworm@sha256:28255a3ace7eb4c48bc1b57b90af29e1bc82b4fd6c60614a8e3dce61b87ff941
FROM ${PYTHON_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    APP_MODULE=main:app \
    APP_HOST=0.0.0.0 \
    APP_PORT=8088 \
    AVS_MODEL_CONFIG__MODEL_PATH=/opt/cube-audio/models \
    AVS_MODEL_CONFIG__DISABLE_UPDATE=true \
    LOG_DIR=/opt/cube-audio/artifacts/logs \
    VOICEPRINT_STORE_PATH=/opt/cube-audio/artifacts/voiceprints.json \
    SHERPA_PROVIDER=cpu

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/cube-audio

COPY pyproject.toml README.md ./
COPY src/main.py ./src/main.py
COPY src/audio/ ./src/audio/
COPY wheelhouse/linux-x86_64-cp311/ /opt/cube-audio/wheelhouse/

RUN --network=none cd /opt/cube-audio/wheelhouse \
    && sha256sum --strict -c SHA256SUMS \
    && python -m pip install --no-cache-dir \
        --no-index --find-links=/opt/cube-audio/wheelhouse \
        --require-hashes --requirement /opt/cube-audio/wheelhouse/requirements-build.lock.txt \
    && python -m pip install --no-cache-dir \
        --no-index --find-links=/opt/cube-audio/wheelhouse \
        --require-hashes --requirement /opt/cube-audio/wheelhouse/requirements-runtime.lock.txt \
    && cd /opt/cube-audio \
    && python -m pip install --no-cache-dir \
        --no-index --find-links=/opt/cube-audio/wheelhouse \
        --no-build-isolation --no-deps . \
    && python -m pip check \
    && groupadd --system cube-audio \
    && useradd --system --gid cube-audio --home-dir /opt/cube-audio --no-create-home cube-audio \
    && mkdir -p /opt/cube-audio/models /opt/cube-audio/artifacts/logs \
    && chown -R cube-audio:cube-audio /opt/cube-audio/artifacts

USER cube-audio:cube-audio

EXPOSE 8088

HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=5 \
  CMD python -c "import os, urllib.request; request = urllib.request.Request('http://127.0.0.1:' + os.environ.get('APP_PORT', '8088') + '/avs/ready', headers={'X-Cube-Access-Code': os.environ.get('CUBE_LAN_ACCESS_CODE', '')}); urllib.request.urlopen(request, timeout=3).read()" || exit 1

CMD ["sh", "-c", "case \"${APP_HOST}\" in localhost|127.*|::1|'[::1]') ;; *) if [ -z \"${CUBE_LAN_ACCESS_CODE:-}\" ]; then echo 'Refusing non-loopback Docker startup: set CUBE_LAN_ACCESS_CODE to a strong runtime secret.' >&2; exit 64; fi ;; esac; exec python -m uvicorn \"${APP_MODULE}\" --host \"${APP_HOST}\" --port \"${APP_PORT}\""]
