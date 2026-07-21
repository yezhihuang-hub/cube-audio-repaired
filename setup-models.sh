#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASSET_NAME="cube-audio-models-fp32-v1.zip"
RELEASE_URL="https://github.com/yezhihuang-hub/cube-audio-repaired/releases/download/models-fp32-v1/${ASSET_NAME}"
EXPECTED_BYTES="1148396221"
EXPECTED_SHA256="5c6e41d3bccdb4cae4e9643665f8702387277b11a78e3f634e7d21e8a1e69fea"

cd "$PROJECT_ROOT"
if python3 scripts/verify_models.py >/dev/null 2>&1; then
  echo "The exact full-precision model chain is already installed."
  exit 0
fi

TEMPORARY_ROOT="$(mktemp -d -t cube-audio-models.XXXXXXXX)"
cleanup() {
  case "$TEMPORARY_ROOT" in
    /tmp/cube-audio-models.*|${TMPDIR:-/tmp}/cube-audio-models.*) rm -rf -- "$TEMPORARY_ROOT" ;;
    *) echo "Refusing to clean unexpected temporary path: $TEMPORARY_ROOT" >&2 ;;
  esac
}
trap cleanup EXIT

ARCHIVE="$TEMPORARY_ROOT/$ASSET_NAME"
if [[ -n "${MODEL_ARCHIVE:-}" ]]; then
  cp -- "$MODEL_ARCHIVE" "$ARCHIVE"
else
  curl -fL --retry 3 --retry-delay 2 -o "$ARCHIVE" "$RELEASE_URL"
fi

ACTUAL_BYTES="$(stat -c '%s' "$ARCHIVE")"
[[ "$ACTUAL_BYTES" == "$EXPECTED_BYTES" ]] || {
  echo "Model archive size mismatch: expected $EXPECTED_BYTES, got $ACTUAL_BYTES" >&2
  exit 1
}
echo "$EXPECTED_SHA256  $ARCHIVE" | sha256sum -c -

EXPANDED="$TEMPORARY_ROOT/expanded"
mkdir -p "$EXPANDED"
python3 scripts/extract_model_archive.py "$ARCHIVE" "$EXPANDED"
python3 scripts/verify_models.py --model-root "$EXPANDED/assets/models/extracted"

SOURCE="$EXPANDED/assets/models/extracted"
TARGET="$PROJECT_ROOT/assets/models/extracted"
mkdir -p \
  "$TARGET/sherpa-onnx-paraformer-zh-2024-03-09" \
  "$TARGET/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12" \
  "$TARGET/sherpa-onnx-pyannote-segmentation-3-0"
cp -f -- "$SOURCE/MODEL_MANIFEST.json" "$TARGET/MODEL_MANIFEST.json"
cp -f -- "$SOURCE/sherpa-onnx-paraformer-zh-2024-03-09/model.onnx" "$TARGET/sherpa-onnx-paraformer-zh-2024-03-09/model.onnx"
cp -f -- "$SOURCE/sherpa-onnx-paraformer-zh-2024-03-09/tokens.txt" "$TARGET/sherpa-onnx-paraformer-zh-2024-03-09/tokens.txt"
cp -f -- "$SOURCE/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12/model.onnx" "$TARGET/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12/model.onnx"
cp -f -- "$SOURCE/sherpa-onnx-pyannote-segmentation-3-0/model.onnx" "$TARGET/sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
cp -f -- "$SOURCE/3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx" "$TARGET/3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx"
cp -f -- "$SOURCE/silero_vad.onnx" "$TARGET/silero_vad.onnx"

python3 scripts/verify_models.py
echo "Model Release asset installed and verified."
