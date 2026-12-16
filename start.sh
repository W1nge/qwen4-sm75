#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
ARCH="${ARCH:-auto}"
CACHE_DIR="${CACHE_DIR:-$ROOT/.sm75cache}"

GGUF_PATH=""
DRAFT_PACK=""
TOKENIZER_PATH=""
MAX_CTX=""
QSA_SPARSE=""
KV_FLAG=""
PREFER_LOSSLESS=0
NO_DFLASH2=0
DOWNLOAD_MODELS=0
MIRROR="hf-mirror"
MODELS_DIR="$ROOT/models"
RUN_MODE="serve"
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: ./start.sh [options] [extra server.py flags...]

Qwen4-35B-A3B V20 Omni-Silicon Engine (Turing / Ampere / Ada / Hopper / Blackwell)
Auto-VRAM Planner automatically adapts to 12 GB - 80 GB GPUs with zero configuration.

Options:
  --gguf <path>         Path to Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
                        (auto-discovered from ./models/ or qwen4_config.json if omitted)
  --draft-pack <path>   Path to DFlash2 DF2P .pack (auto-discovered from ./models/)
  --tokenizer <path>    Path to tokenizer.json (defaults to ./models/tokenizer.json)
  --cache <dir>         Persistent .sm75cache directory (default: ./.sm75cache)
  --port <port>         HTTP / Web Console port (default: 8080)
  --host <addr>         Bind address (default: 0.0.0.0)
  --max-ctx <int>       Context window override (default: Auto-VRAM optimal)
  --prefer-lossless     On 12 GB GPUs, force Lossless + CPU cold offload
  --dense-kv            Disable Quest sparse decode (100% exact dense attention)
  --ctx-512k            Enable 512K context via Q4_0 KV (--kv-q4 --max-ctx 524288)
  --no-dflash2          Disable DFlash2 drafter (Bare T=1 / Suffix Cursor)
  --download-models     Download official GGUF (+DFlash2) via CLI before starting
  --mirror <name>       Download source: hf-mirror (default) | huggingface
  --models-dir <dir>    Target directory for --download-models (default: ./models)
  --no-ui               Do not auto-open browser on desktop Linux
  --selftest            Run full CUDA kernel 0-ULP self-test (--kernel-selftest)
  --bench               Run 256-token bit-exact parity check + CUDA Graph profiler
  --ui-demo             Launch zero-GPU Web Console preview
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)         usage; exit 0 ;;
        --gguf)            GGUF_PATH="$2"; shift 2 ;;
        --draft-pack)      DRAFT_PACK="$2"; shift 2 ;;
        --tokenizer)       TOKENIZER_PATH="$2"; shift 2 ;;
        --cache)           CACHE_DIR="$2"; shift 2 ;;
        --port)            PORT="$2"; shift 2 ;;
        --host)            HOST="$2"; shift 2 ;;
        --max-ctx)         MAX_CTX="$2"; shift 2 ;;
        --prefer-lossless) PREFER_LOSSLESS=1; shift ;;
        --dense-kv)        QSA_SPARSE="0"; shift ;;
        --ctx-512k)        KV_FLAG="--kv-q4"; MAX_CTX="524288"; shift ;;
        --no-dflash2)      NO_DFLASH2=1; shift ;;
        --download-models) DOWNLOAD_MODELS=1; shift ;;
        --mirror)          MIRROR="$2"; shift 2 ;;
        --models-dir)      MODELS_DIR="$2"; shift 2 ;;
        --selftest)        RUN_MODE="selftest"; shift ;;
        --bench)           RUN_MODE="bench"; shift ;;
        --ui-demo)         RUN_MODE="demo"; shift ;;
        *)                 EXTRA_ARGS+=("$1"); shift ;;
    esac
done

# 1. Check Python dependencies (tokenizers, numpy)
if ! "$PYTHON_BIN" -c "import tokenizers, numpy" >/dev/null 2>&1; then
    echo "[start.sh] Installing Python dependencies (tokenizers, numpy)..."
    "$PYTHON_BIN" -m pip install -r requirements.txt || {
        echo "[start.sh] ERROR: Please run: $PYTHON_BIN -m pip install -r requirements.txt" >&2
        exit 1
    }
fi

if [[ "$RUN_MODE" == "demo" ]]; then
    echo "============================================================================"
    echo " Qwen4-35B-A3B V20 Monitor Console (Zero-GPU UI Demo)"
    echo " Console  : http://127.0.0.1:${PORT}/"
    echo "============================================================================"
    exec "$PYTHON_BIN" server.py --ui-demo --host "$HOST" --port "$PORT" "${EXTRA_ARGS[@]}"
fi

# 2. Locate or auto-build native CUDA engine binary
ENGINE_BIN=""
if [[ -x "./qwen4-omni-fat" ]]; then
    ENGINE_BIN="./qwen4-omni-fat"
elif [[ -x "./qwen4-sm75" ]]; then
    ENGINE_BIN="./qwen4-sm75"
else
    echo "[start.sh] Engine binary not found; compiling natively (ARCH=${ARCH})..."
    bash scripts/build_linux.sh "$ARCH"
    ENGINE_BIN="./qwen4-sm75"
fi

# 3. Direct CLI self-test / benchmark modes
if [[ "$RUN_MODE" == "selftest" || "$RUN_MODE" == "bench" ]]; then
    if [[ -z "$GGUF_PATH" && -d "$ROOT/models" ]]; then
        GGUF_PATH="$(find "$ROOT/models" -maxdepth 2 -type f -name '*00001-of-00002.gguf' | head -n1 || true)"
    fi
    if [[ -z "$GGUF_PATH" || ! -f "$GGUF_PATH" ]]; then
        echo "[start.sh] ERROR: GGUF model not found. Pass --gguf <path> or place shards in ./models/." >&2
        exit 1
    fi
    if [[ "$NO_DFLASH2" -eq 0 && -z "$DRAFT_PACK" && -d "$ROOT/models" ]]; then
        DRAFT_PACK="$(find "$ROOT/models" -maxdepth 2 -type f -name '*.pack' | head -n1 || true)"
    fi
    mkdir -p "$CACHE_DIR"
    if [[ "$RUN_MODE" == "selftest" ]]; then
        echo "[start.sh] Running full 0-ULP CUDA kernel self-test..."
        exec "$ENGINE_BIN" --gguf "$GGUF_PATH" --kv-q8 --max-ctx 4096 --cache "$CACHE_DIR" --no-dflash2 --kernel-selftest
    fi
    BENCH_CTX="${MAX_CTX:-0}"
    BENCH_ARGS=("$ENGINE_BIN" --gguf "$GGUF_PATH" --max-ctx "$BENCH_CTX" --cache "$CACHE_DIR")
    [[ -n "$KV_FLAG" ]] && BENCH_ARGS+=("$KV_FLAG")
    [[ -n "$QSA_SPARSE" ]] && BENCH_ARGS+=(--qsa-sparse "$QSA_SPARSE")
    [[ "$PREFER_LOSSLESS" -eq 1 ]] && BENCH_ARGS+=(--prefer-lossless)
    if [[ "$NO_DFLASH2" -eq 1 || -z "$DRAFT_PACK" ]]; then
        BENCH_ARGS+=(--no-dflash2 --draft none)
    else
        BENCH_ARGS+=(--draft-pack "$DRAFT_PACK" --draft hybrid --parity-check)
    fi
    echo "[start.sh] Running 256-token parity check..."
    "${BENCH_ARGS[@]}" --max-tokens 256
    echo "[start.sh] Running CUDA Graph stage profiler..."
    if [[ "$NO_DFLASH2" -eq 1 || -z "$DRAFT_PACK" ]]; then
        exec "$ENGINE_BIN" --gguf "$GGUF_PATH" --max-ctx "$BENCH_CTX" --cache "$CACHE_DIR" --no-dflash2 --profile
    else
        exec "$ENGINE_BIN" --gguf "$GGUF_PATH" --max-ctx "$BENCH_CTX" --cache "$CACHE_DIR" --draft-pack "$DRAFT_PACK" --profile
    fi
fi

# 4. Launch server.py + Web Console (with Setup Wizard when models not yet present)
CMD=(
    "$PYTHON_BIN" server.py
    --engine "$ENGINE_BIN"
    --host "$HOST"
    --port "$PORT"
    --cache "$CACHE_DIR"
)
[[ -n "$GGUF_PATH" ]]      && CMD+=(--gguf "$GGUF_PATH")
[[ -n "$DRAFT_PACK" ]]     && CMD+=(--draft-pack "$DRAFT_PACK")
[[ -n "$TOKENIZER_PATH" ]] && CMD+=(--tokenizer "$TOKENIZER_PATH")
[[ -n "$MAX_CTX" ]]        && CMD+=(--max-ctx "$MAX_CTX")
[[ -n "$KV_FLAG" ]]        && CMD+=("$KV_FLAG")
[[ -n "$QSA_SPARSE" ]]     && CMD+=(--qsa-sparse "$QSA_SPARSE")
[[ "$PREFER_LOSSLESS" -eq 1 ]] && CMD+=(--prefer-lossless)
[[ "$NO_DFLASH2" -eq 1 ]]      && CMD+=(--no-dflash2)
if [[ "$DOWNLOAD_MODELS" -eq 1 ]]; then
    CMD+=(--download-models --mirror "$MIRROR" --models-dir "$MODELS_DIR")
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    CMD+=("${EXTRA_ARGS[@]}")
fi

echo "============================================================================"
echo " Qwen4-35B-A3B V20 Omni-Silicon Engine (12 GB - 80 GB Auto-VRAM)"
echo " Binary   : ${ENGINE_BIN}"
echo " Cache    : ${CACHE_DIR}"
echo " Console  : http://127.0.0.1:${PORT}/"
echo " Endpoint : http://127.0.0.1:${PORT}/v1/chat/completions"
if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
    echo " Headless : ssh -L ${PORT}:127.0.0.1:${PORT} <user>@<host>  then open Console URL"
fi
echo "============================================================================"

exec "${CMD[@]}"
