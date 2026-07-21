#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WHEELHOUSE_VARIANT="linux-x86_64-cp311"
ASSET_NAME="cube-audio-wheelhouse-${WHEELHOUSE_VARIANT}-v1.zip"

# The public Release asset is pinned by both exact size and SHA-256. A local
# archive may replace the download source, but never these verification values.
RELEASE_URL="https://github.com/yezhihuang-hub/cube-audio-repaired/releases/download/wheelhouse-linux-cp311-v1/cube-audio-wheelhouse-linux-x86_64-cp311-v1.zip"
EXPECTED_ARCHIVE_BYTES="39876072"
EXPECTED_ARCHIVE_SHA256="eb21ffc682652a16bc0148154d39ba989cb81dc4aff8f3b6c883dc6de8d6dee2"
LOCAL_ARCHIVE="${WHEELHOUSE_ARCHIVE:-}"
EXPECTED_MANIFEST_BYTES="4015"
EXPECTED_MANIFEST_SHA256="480baa64c38f0c5df3e2aedd6d97a083dc5575429b80ae7a42a84a3443c700e7"
EXPECTED_MANIFEST_ENTRIES="38"
WHEELHOUSE_ROOT="$PROJECT_ROOT/wheelhouse"
TARGET="$WHEELHOUSE_ROOT/$WHEELHOUSE_VARIANT"
TEMPORARY_ROOT=""
STAGED=""

fail() {
  echo "setup-wheelhouse.sh: $*" >&2
  exit 1
}

cleanup() {
  if [[ -n "$STAGED" && -d "$STAGED" ]]; then
    case "$STAGED" in
      "$WHEELHOUSE_ROOT"/."$WHEELHOUSE_VARIANT".install.*)
        rm -rf -- "$STAGED"
        ;;
      *)
        echo "Refusing to clean unexpected staging path: $STAGED" >&2
        ;;
    esac
  fi
  if [[ -n "$TEMPORARY_ROOT" && -d "$TEMPORARY_ROOT" ]]; then
    case "$TEMPORARY_ROOT" in
      /tmp/cube-audio-wheelhouse.*|${TMPDIR:-/tmp}/cube-audio-wheelhouse.*)
        rm -rf -- "$TEMPORARY_ROOT"
        ;;
      *)
        echo "Refusing to clean unexpected temporary path: $TEMPORARY_ROOT" >&2
        ;;
    esac
  fi
}
trap cleanup EXIT

verify_wheelhouse() {
  local candidate="$1"
  [[ -d "$candidate" ]] || return 1
  local manifest="$candidate/SHA256SUMS"
  [[ -f "$manifest" && ! -L "$manifest" ]] || return 1
  local actual_manifest_bytes
  actual_manifest_bytes="$(stat -c '%s' "$manifest")" || return 1
  if [[ "$actual_manifest_bytes" != "$EXPECTED_MANIFEST_BYTES" ]]; then
    echo "SHA256SUMS size mismatch: expected $EXPECTED_MANIFEST_BYTES, got $actual_manifest_bytes" >&2
    return 1
  fi
  printf '%s  %s\n' "$EXPECTED_MANIFEST_SHA256" "$manifest" | \
    sha256sum --strict -c - || return 1

  python3 - "$candidate" "$EXPECTED_MANIFEST_ENTRIES" <<'PY' || return 1
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
expected_manifest_entries = int(sys.argv[2])
required_files = {
    "README.md",
    "requirements-build.lock.txt",
    "requirements-runtime.lock.txt",
    "requirements-test.lock.txt",
    "SHA256SUMS",
}

all_paths = list(root.rglob("*"))
if any(path.is_symlink() for path in all_paths):
    raise SystemExit("wheelhouse must not contain symbolic links")
if any(path.is_dir() for path in all_paths):
    raise SystemExit("wheelhouse files must be flat because pip --find-links is not recursive")
if any(not path.is_file() for path in all_paths):
    raise SystemExit("wheelhouse contains a non-regular filesystem entry")

actual_files = {path.relative_to(root).as_posix() for path in all_paths}
missing = sorted(required_files - actual_files)
if missing:
    raise SystemExit(f"wheelhouse is missing required files: {missing}")
if not any(name.endswith(".whl") for name in actual_files):
    raise SystemExit("wheelhouse does not contain any wheel files")
for lock_name in (
    "requirements-build.lock.txt",
    "requirements-runtime.lock.txt",
    "requirements-test.lock.txt",
):
    if (root / lock_name).stat().st_size == 0:
        raise SystemExit(f"wheelhouse lock file is empty: {lock_name}")

manifest_path = root / "SHA256SUMS"
entry_pattern = re.compile(r"^([0-9a-fA-F]{64})  ([^/\\\r\n]+)$")
manifest_files = set()
manifest_lines = manifest_path.read_text(encoding="utf-8").splitlines()
if len(manifest_lines) != expected_manifest_entries:
    raise SystemExit(
        f"SHA256SUMS entry count mismatch: expected {expected_manifest_entries}, "
        f"got {len(manifest_lines)}"
    )
for line_number, line in enumerate(manifest_lines, 1):
    match = entry_pattern.fullmatch(line)
    if match is None:
        raise SystemExit(f"invalid SHA256SUMS line {line_number}")
    name = match.group(2)
    if name == "SHA256SUMS" or name in manifest_files:
        raise SystemExit(f"invalid or duplicate SHA256SUMS entry: {name}")
    manifest_files.add(name)

expected_manifest_files = actual_files - {"SHA256SUMS"}
if manifest_files != expected_manifest_files:
    missing_entries = sorted(expected_manifest_files - manifest_files)
    unexpected_entries = sorted(manifest_files - expected_manifest_files)
    raise SystemExit(
        f"SHA256SUMS file set mismatch; missing={missing_entries}, unexpected={unexpected_entries}"
    )
PY

  (cd "$candidate" && sha256sum --strict -c SHA256SUMS) || return 1
}

for required_command in python3 sha256sum stat mktemp; do
  command -v "$required_command" >/dev/null 2>&1 || fail "$required_command is required"
done

if [[ -e "$TARGET" ]]; then
  if verify_wheelhouse "$TARGET"; then
    echo "The exact verified $WHEELHOUSE_VARIANT wheelhouse is already installed."
    exit 0
  fi
  fail "existing $TARGET is incomplete or damaged; move it aside and run this script again"
fi

[[ "$EXPECTED_ARCHIVE_BYTES" =~ ^[1-9][0-9]*$ ]] || fail \
  "invalid pinned wheelhouse archive size"
[[ "$EXPECTED_ARCHIVE_SHA256" =~ ^[0-9a-fA-F]{64}$ ]] || fail \
  "invalid pinned wheelhouse archive SHA-256"
EXPECTED_ARCHIVE_SHA256="${EXPECTED_ARCHIVE_SHA256,,}"

if [[ -n "$LOCAL_ARCHIVE" ]]; then
  [[ -f "$LOCAL_ARCHIVE" ]] || fail "WHEELHOUSE_ARCHIVE is not a regular file: $LOCAL_ARCHIVE"
else
  [[ "$RELEASE_URL" == https://* ]] || fail "the wheelhouse Release URL must use HTTPS"
  command -v curl >/dev/null 2>&1 || fail "curl is required to download the wheelhouse Release asset"
fi

TEMPORARY_ROOT="$(mktemp -d -t cube-audio-wheelhouse.XXXXXXXX)"
ARCHIVE="$TEMPORARY_ROOT/$ASSET_NAME"
if [[ -n "$LOCAL_ARCHIVE" ]]; then
  cp -- "$LOCAL_ARCHIVE" "$ARCHIVE"
else
  curl --fail --location --retry 3 --retry-delay 2 --retry-all-errors \
    --proto '=https' --proto-redir '=https' \
    --output "$ARCHIVE" "$RELEASE_URL"
fi

ACTUAL_ARCHIVE_BYTES="$(stat -c '%s' "$ARCHIVE")"
[[ "$ACTUAL_ARCHIVE_BYTES" == "$EXPECTED_ARCHIVE_BYTES" ]] || fail \
  "wheelhouse archive size mismatch: expected $EXPECTED_ARCHIVE_BYTES, got $ACTUAL_ARCHIVE_BYTES"
printf '%s  %s\n' "$EXPECTED_ARCHIVE_SHA256" "$ARCHIVE" | sha256sum --strict -c -

EXPANDED="$TEMPORARY_ROOT/expanded"
mkdir -p "$EXPANDED"
python3 "$PROJECT_ROOT/scripts/extract_model_archive.py" "$ARCHIVE" "$EXPANDED"

SOURCE="$EXPANDED/$WHEELHOUSE_VARIANT"
[[ -d "$SOURCE" ]] || fail "archive does not contain $WHEELHOUSE_VARIANT/"
verify_wheelhouse "$SOURCE" || fail "extracted wheelhouse failed its file-set or SHA256SUMS verification"

mkdir -p "$WHEELHOUSE_ROOT"
[[ ! -e "$TARGET" ]] || fail \
  "another process created $TARGET; verify it before retrying"
STAGED="$(mktemp -d "$WHEELHOUSE_ROOT/.${WHEELHOUSE_VARIANT}.install.XXXXXXXX")"
cp -a -- "$SOURCE/." "$STAGED/"
verify_wheelhouse "$STAGED" || fail "staged wheelhouse failed verification"
[[ ! -e "$TARGET" ]] || fail \
  "another process created $TARGET; verify it before retrying"
mv -T -- "$STAGED" "$TARGET"
STAGED=""

echo "Verified wheelhouse installed at $TARGET"
echo "Docker can now build Python dependencies with RUN --network=none."
