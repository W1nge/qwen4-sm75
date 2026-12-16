#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
MAX_CTX="${MAX_CTX:-262144}"
ARCH="${ARCH:-auto}"

IS_DEMO=0
for arg in "$@"; do
    if [[ "$arg" == "--ui-demo" ]]; then
        IS_DEMO=1
        break
    fi
done

if [[ "$IS_DEMO" -eq 0 && ! -x "./qwen4-sm75" ]]; then
    echo "[start_linux] ./qwen4-sm75 not found, building automatically (ARCH=${ARCH})..."
    bash scripts/build_linux.sh "$ARCH"
fi

echo "============================================================================"
echo " Qwen4-35B-A3B Engine + Live Monitor Console"
echo " Console  : http://127.0.0.1:${PORT}/"
echo " Endpoint : http://127.0.0.1:${PORT}/v1/chat/completions"
if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
    echo " Headless : ssh -L ${PORT}:127.0.0.1:${PORT} <user>@<host>  then open Console URL"
fi
echo "============================================================================"

exec "$PYTHON_BIN" server.py \
    --host "$HOST" \
    --port "$PORT" \
    --kv-q8 \
    --max-ctx "$MAX_CTX" \
    --draft hybrid \
    --draft-cap 8 \
    --cursor-cap 16 \
    --draft-conf 0.35 \
    "$@"
