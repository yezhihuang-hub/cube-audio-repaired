#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASSET_NAME="cube-audio-models-fp32-v1.zip"
RELEASE_URL="https://github.com/yezhihuang-hub/cube-audio-repaired/releases/download/models-fp32-v1/${ASSET_NAME}"
EXPECTED_BYTES="1148396221"
EXPECTED_SHA256="5c6e41d3bccdb4cae4e9643665f8702387277b11a78e3f634e7d21e8a1e69fea"
TARGET="$PROJECT_ROOT/assets/models/extracted"
TEMPORARY_ROOT=""
MODEL_SOURCE_ROOT="${MODEL_SOURCE_ROOT:-}"
SHERPA_SOURCE_DIR="${SHERPA_QWEN3_ASR_SOURCE_DIR:-${QWEN3_ASR_SOURCE_DIR:-}}"
if [[ -z "$SHERPA_SOURCE_DIR" && -n "$MODEL_SOURCE_ROOT" ]]; then
  SHERPA_SOURCE_DIR="$MODEL_SOURCE_ROOT"
fi
LOCAL_FILES_ONLY="${SHERPA_QWEN3_ASR_LOCAL_FILES_ONLY:-${QWEN3_ASR_LOCAL_FILES_ONLY:-0}}"

# Paraformer and its punctuation model are no longer installed.  Sherpa-ONNX
# remains responsible for diarization, VAD, and speaker embeddings.
BASE_MODEL_SPECS=(
  "sherpa-onnx-pyannote-segmentation-3-0/model.onnx|5992913|220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079"
  "3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx|116058710|19547e85b6c14ec44b8add4e7cb9ce353c7e995d4f1c9ffd408176ac3a2d6895"
  "silero_vad.onnx|643854|9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6"
)

cleanup() {
  [[ -n "$TEMPORARY_ROOT" ]] || return 0
  case "$TEMPORARY_ROOT" in
    /tmp/cube-audio-models.*|${TMPDIR:-/tmp}/cube-audio-models.*)
      rm -rf -- "$TEMPORARY_ROOT"
      ;;
    *)
      echo "Refusing to clean unexpected temporary path: $TEMPORARY_ROOT" >&2
      ;;
  esac
}
trap cleanup EXIT

file_is_valid() {
  local path="$1"
  local expected_bytes="$2"
  local expected_sha256="$3"
  [[ -f "$path" ]] || return 1
  [[ "$(stat -c '%s' "$path")" == "$expected_bytes" ]] || return 1
  echo "$expected_sha256  $path" | sha256sum -c --status
}

base_models_are_valid() {
  local spec relative expected_bytes expected_sha256
  for spec in "${BASE_MODEL_SPECS[@]}"; do
    IFS='|' read -r relative expected_bytes expected_sha256 <<<"$spec"
    file_is_valid "$TARGET/$relative" "$expected_bytes" "$expected_sha256" \
      || return 1
  done
}

install_base_models_from_source() {
  local source_root="$1"
  [[ -d "$source_root" ]] || {
    echo "MODEL_SOURCE_ROOT does not exist: $source_root" >&2
    return 1
  }

  local spec relative expected_file_bytes expected_file_sha256
  local source_file target_file temporary
  for spec in "${BASE_MODEL_SPECS[@]}"; do
    IFS='|' read -r relative expected_file_bytes expected_file_sha256 <<<"$spec"
    source_file="$source_root/$relative"
    target_file="$TARGET/$relative"
    file_is_valid "$source_file" "$expected_file_bytes" "$expected_file_sha256" \
      || {
        echo "Source model failed verification: $source_file" >&2
        return 1
      }
    mkdir -p "$(dirname "$target_file")"
    temporary="$(dirname "$target_file")/.$(basename "$target_file").copying"
    rm -f -- "$temporary"
    cp -- "$source_file" "$temporary"
    file_is_valid "$temporary" "$expected_file_bytes" "$expected_file_sha256" \
      || {
        rm -f -- "$temporary"
        echo "Copied model failed verification: $temporary" >&2
        return 1
      }
    mv -f -- "$temporary" "$target_file"
    file_is_valid "$target_file" "$expected_file_bytes" "$expected_file_sha256" \
      || {
        echo "Installed model failed verification: $target_file" >&2
        return 1
      }
    echo "verified  $target_file"
  done
}

install_base_models() {
  local archive expanded source
  TEMPORARY_ROOT="$(mktemp -d -t cube-audio-models.XXXXXXXX)"

  archive="$TEMPORARY_ROOT/$ASSET_NAME"
  if [[ -n "${MODEL_ARCHIVE:-}" ]]; then
    [[ -f "$MODEL_ARCHIVE" ]] || {
      echo "MODEL_ARCHIVE does not exist: $MODEL_ARCHIVE" >&2
      return 1
    }
    cp -- "$MODEL_ARCHIVE" "$archive"
  else
    curl -fL --proto '=https' --proto-redir '=https' \
      --retry 5 --retry-delay 2 --continue-at - \
      -o "$archive" "$RELEASE_URL"
  fi

  local actual_bytes
  actual_bytes="$(stat -c '%s' "$archive")"
  [[ "$actual_bytes" == "$EXPECTED_BYTES" ]] || {
    echo "Model archive size mismatch: expected $EXPECTED_BYTES, got $actual_bytes" >&2
    return 1
  }
  echo "$EXPECTED_SHA256  $archive" | sha256sum -c -

  expanded="$TEMPORARY_ROOT/expanded"
  mkdir -p "$expanded"
  python3 "$PROJECT_ROOT/scripts/extract_model_archive.py" "$archive" "$expanded"
  source="$expanded/assets/models/extracted"

  local spec relative expected_file_bytes expected_file_sha256 source_file target_file
  for spec in "${BASE_MODEL_SPECS[@]}"; do
    IFS='|' read -r relative expected_file_bytes expected_file_sha256 <<<"$spec"
    source_file="$source/$relative"
    target_file="$TARGET/$relative"
    file_is_valid "$source_file" "$expected_file_bytes" "$expected_file_sha256" \
      || {
        echo "Source model failed verification: $source_file" >&2
        return 1
      }
    mkdir -p "$(dirname "$target_file")"
    cp -f -- "$source_file" "$target_file"
    file_is_valid "$target_file" "$expected_file_bytes" "$expected_file_sha256" \
      || {
        echo "Installed model failed verification: $target_file" >&2
        return 1
      }
    echo "verified  $target_file"
  done
}

cd "$PROJECT_ROOT"
mkdir -p "$TARGET"

if [[ "${FORCE_MODEL_SETUP:-0}" == "1" ]] || ! base_models_are_valid; then
  if [[ -n "$MODEL_SOURCE_ROOT" ]]; then
    install_base_models_from_source "$MODEL_SOURCE_ROOT"
  elif [[ "$LOCAL_FILES_ONLY" == "1" && -z "${MODEL_ARCHIVE:-}" ]]; then
    echo "Base models are missing or invalid and local-files-only forbids downloading them." >&2
    exit 1
  else
    install_base_models
  fi
else
  echo "Sherpa diarization/VAD/speaker models are already installed."
fi

qwen_args=(
  "$PROJECT_ROOT/scripts/download_qwen3_asr_model.py"
  "--model-root"
  "$TARGET/sherpa-onnx-qwen3-asr-0.6B-fp32/model_0.6B"
)
if [[ -n "$SHERPA_SOURCE_DIR" ]]; then
  qwen_args+=("--source-dir" "$SHERPA_SOURCE_DIR")
elif [[ "$LOCAL_FILES_ONLY" == "1" ]]; then
  qwen_args+=("--local-files-only")
fi
if [[ "${FORCE_MODEL_SETUP:-0}" == "1" ]]; then
  qwen_args+=("--force")
fi
python3 "${qwen_args[@]}"

for spec in "${BASE_MODEL_SPECS[@]}"; do
  IFS='|' read -r relative expected_bytes expected_sha256 <<<"$spec"
  file_is_valid "$TARGET/$relative" "$expected_bytes" "$expected_sha256" \
    || {
      echo "Final model verification failed: $TARGET/$relative" >&2
      exit 1
    }
done

python3 "$PROJECT_ROOT/scripts/verify_models.py" --model-root "$TARGET"
echo "Sherpa Qwen3-ASR FP32 + diarization + speaker runtime models are ready."
