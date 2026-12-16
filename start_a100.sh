#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
ARCH="${ARCH:-auto}"
CACHE_DIR="${CACHE_DIR:-$ROOT/.cache_a100}"

KV_FLAG="--kv-q8"
MAX_CTX="262144"
QSA_SPARSE="101"
PREFIX_CACHE_MB="4096"
DRAFT_MODE="hybrid"
GGUF_PATH=""
DRAFT_PACK=""
TOKENIZER_PATH=""
NO_DFLASH2=0
RUN_MODE="serve"
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: ./start_a100.sh [options] [extra server.py flags...]

Default preset (A100 40G/80G & PG199 32G, 100% Lossless UD-IQ4_XS):
  262,144 ctx | Q8_0 HBM2e KV (2.66 GiB) | Quest Dual-32t Sparse (K_top=101)
  Hybrid DFlash2 + Suffix Cursor | 4 GiB Host-RAM Prefix Cache | Web Monitor UI

Options:
  --gguf <path>         Path to Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
                        (auto-discovered from ./models/ if omitted)
  --draft-pack <path>   Path to DFlash2 DF2P .pack (Strata-compatible)
                        (auto-discovered from ./models/ if omitted)
  --tokenizer <path>    Path to tokenizer.json (defaults to ./models/tokenizer.json)
  --cache <dir>         Persistent repacked GPU weight cache (default: ./.cache_a100)
  --port <port>         HTTP/Web UI port (default: 8080)
  --host <addr>         Bind address (default: 0.0.0.0)
  --max-ctx <int>       Context window override (default: 262144)
  --dense-kv            Disable Quest sparse decode (100% exact dense Q8_0 attention)
  --ctx-512k            Enable 512K context via Q4_0 KV (--kv-q4 --max-ctx 524288)
  --no-dflash2          Disable DFlash2 drafter (Bare T=1 / Suffix Cursor)
  --no-ui               Do not auto-open browser on desktop Linux
  --selftest            Run GPU kernel numerical self-test (--kernel-selftest) and exit
  --bench               Run 256-token bit-exact parity check + stage profiler and exit
  --ui-demo             Launch zero-GPU web monitor preview
  -h, --help            Show this help

Examples:
  ./start_a100.sh --gguf /data/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
                  --draft-pack /data/qwen4-dflash2-q4-selector.pack
  ./start_a100.sh --gguf /data/Qwen4-...-00001-of-00002.gguf --dense-kv
  ./start_a100.sh --gguf /data/Qwen4-...-00001-of-00002.gguf --selftest
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --gguf)
            GGUF_PATH="$2"; shift 2
            ;;
        --draft-pack)
            DRAFT_PACK="$2"; shift 2
            ;;
        --tokenizer)
            TOKENIZER_PATH="$2"; shift 2
            ;;
        --cache)
            CACHE_DIR="$2"; shift 2
            ;;
        --port)
            PORT="$2"; shift 2
            ;;
        --host)
            HOST="$2"; shift 2
            ;;
        --max-ctx)
            MAX_CTX="$2"; shift 2
            ;;
        --draft)
            DRAFT_MODE="$2"; shift 2
            ;;
        --qsa-sparse)
            QSA_SPARSE="$2"; shift 2
            ;;
        --dense-kv)
            QSA_SPARSE="0"; shift
            ;;
        --ctx-512k)
            KV_FLAG="--kv-q4"
            MAX_CTX="524288"
            shift
            ;;
        --no-dflash2)
            NO_DFLASH2=1
            shift
            ;;
        --selftest)
            RUN_MODE="selftest"; shift
            ;;
        --bench)
            RUN_MODE="bench"; shift
            ;;
        --ui-demo)
            RUN_MODE="demo"; shift
            ;;
        *)
            EXTRA_ARGS+=("$1"); shift
            ;;
    esac
done

if [[ "$RUN_MODE" == "demo" ]]; then
    echo "============================================================================"
    echo " Qwen4-35B-A3B A100 Monitor Console (Zero-GPU UI Demo)"
    echo " Console  : http://127.0.0.1:${PORT}/"
    echo "============================================================================"
    exec "$PYTHON_BIN" server.py --ui-demo --host "$HOST" --port "$PORT" "${EXTRA_ARGS[@]}"
fi

# Auto-build native CUDA binary (auto-detects sm_80 on A100 / PG199)
if [[ ! -x "./qwen4-sm75" ]]; then
    echo "[start_a100] Building ./qwen4-sm75 (ARCH=${ARCH})..."
    bash scripts/build_linux.sh "$ARCH"
fi

# Auto-discover GGUF & DFlash2 .pack under ./models/ if not passed explicitly
if [[ -z "$GGUF_PATH" && -d "$ROOT/models" ]]; then
    GGUF_PATH="$(find "$ROOT/models" -maxdepth 2 -type f -name '*00001-of-00002.gguf' | head -n1 || true)"
    if [[ -z "$GGUF_PATH" ]]; then
        GGUF_PATH="$(find "$ROOT/models" -maxdepth 2 -type f -name '*.gguf' ! -name '*00002-of-00002.gguf' | head -n1 || true)"
    fi
fi

if [[ -z "$GGUF_PATH" || ! -f "$GGUF_PATH" ]]; then
    echo "[start_a100] ERROR: GGUF model not found." >&2
    echo "  Pass --gguf /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" >&2
    echo "  or place both GGUF shards inside $ROOT/models/." >&2
    exit 1
fi

if [[ "$NO_DFLASH2" -eq 0 && -z "$DRAFT_PACK" && -d "$ROOT/models" ]]; then
    DRAFT_PACK="$(find "$ROOT/models" -maxdepth 2 -type f -name '*.pack' | head -n1 || true)"
fi

if [[ "$NO_DFLASH2" -eq 0 && -z "$DRAFT_PACK" ]]; then
    echo "[start_a100] NOTE: No --draft-pack provided; starting without DFlash2 (Suffix Cursor / Bare T=1)."
    echo "             Pass --draft-pack /path/to/qwen4-dflash2-q4-selector.pack for 350-500 t/s Hybrid decode."
    NO_DFLASH2=1
    if [[ "$DRAFT_MODE" == "hybrid" || "$DRAFT_MODE" == "dflash2" ]]; then
        DRAFT_MODE="cursor"
    fi
fi

mkdir -p "$CACHE_DIR"

if [[ "$RUN_MODE" == "selftest" ]]; then
    echo "[start_a100] Running full CUDA kernel numerical self-test..."
    exec ./qwen4-sm75 --gguf "$GGUF_PATH" "$KV_FLAG" --max-ctx 4096 --cache "$CACHE_DIR" --no-dflash2 --kernel-selftest
fi

if [[ "$RUN_MODE" == "bench" ]]; then
    BENCH_ARGS=(./qwen4-sm75 --gguf "$GGUF_PATH" "$KV_FLAG" --max-ctx "$MAX_CTX" --qsa-sparse "$QSA_SPARSE" --cache "$CACHE_DIR")
    if [[ "$NO_DFLASH2" -eq 1 ]]; then
        BENCH_ARGS+=(--no-dflash2 --draft none)
    else
        BENCH_ARGS+=(--draft-pack "$DRAFT_PACK" --draft hybrid --parity-check)
    fi
    echo "[start_a100] Running 256-token parity check..."
    "${BENCH_ARGS[@]}" --max-tokens 256
    echo "[start_a100] Running CUDA Graph stage profiler..."
    if [[ "$NO_DFLASH2" -eq 1 ]]; then
        exec ./qwen4-sm75 --gguf "$GGUF_PATH" "$KV_FLAG" --max-ctx "$MAX_CTX" --cache "$CACHE_DIR" --no-dflash2 --profile
    else
        exec ./qwen4-sm75 --gguf "$GGUF_PATH" "$KV_FLAG" --max-ctx "$MAX_CTX" --cache "$CACHE_DIR" --draft-pack "$DRAFT_PACK" --profile
    fi
fi

# Verify Python tokenizers dependency before starting HTTP server
if ! "$PYTHON_BIN" -c "import tokenizers" >/dev/null 2>&1; then
    echo "[start_a100] ERROR: Python package 'tokenizers' is not installed." >&2
    echo "  Run: $PYTHON_BIN -m pip install -r requirements.txt" >&2
    exit 1
fi

CMD=(
    "$PYTHON_BIN" server.py
    --host "$HOST"
    --port "$PORT"
    --gguf "$GGUF_PATH"
    "$KV_FLAG"
    --max-ctx "$MAX_CTX"
    --qsa-sparse "$QSA_SPARSE"
    --prefix-cache-mb "$PREFIX_CACHE_MB"
    --draft "$DRAFT_MODE"
    --draft-cap 8
    --cursor-cap 16
    --draft-conf 0.35
    --cache "$CACHE_DIR"
)

if [[ "$NO_DFLASH2" -eq 1 ]]; then
    CMD+=(--no-dflash2)
else
    CMD+=(--draft-pack "$DRAFT_PACK")
fi

if [[ -n "$TOKENIZER_PATH" ]]; then
    CMD+=(--tokenizer "$TOKENIZER_PATH")
fi

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    CMD+=("${EXTRA_ARGS[@]}")
fi

echo "============================================================================"
echo " Qwen4-35B-A3B Engine — Ampere A100 / PG199 (100% Lossless UD-IQ4_XS)"
echo " Context  : ${MAX_CTX} tokens (${KV_FLAG}, QSA sparse K_top=${QSA_SPARSE})"
echo " Draft    : ${DRAFT_MODE} (DFlash2 pack: ${DRAFT_PACK:-disabled})"
echo " Cache    : ${CACHE_DIR}"
echo " Console  : http://127.0.0.1:${PORT}/"
echo " Endpoint : http://127.0.0.1:${PORT}/v1/chat/completions"
if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
    echo " Headless : ssh -L ${PORT}:127.0.0.1:${PORT} <user>@<host>  then open Console URL"
fi
echo "============================================================================"

exec "${CMD[@]}"
