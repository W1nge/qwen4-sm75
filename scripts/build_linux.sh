#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

NVCC="${NVCC:-nvcc}"
CUOBJDUMP="${CUOBJDUMP:-cuobjdump}"
OUT="${OUT:-qwen4-sm75}"
OBJ_DIR="${OBJ_DIR:-build/linux_obj}"

# Detect GPU architecture if ARCH is not explicitly set (e.g. ARCH=sm_80, ARCH=sm_75, ARCH=fat)
ARCH="${ARCH:-${1:-auto}}"
if [[ "$ARCH" == "auto" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.[:space:]')"
        if [[ -n "$CC" ]]; then
            ARCH="sm_${CC}"
        else
            ARCH="sm_80"
        fi
    else
        ARCH="sm_80"
    fi
fi

if [[ "$ARCH" == "fat" ]]; then
    GENCODE_FLAGS=(-gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89)
    echo "[build_linux] Building fat binary (sm_75/80/86/89) -> $OUT"
else
    GENCODE_FLAGS=("-arch=${ARCH}")
    echo "[build_linux] Building for ${ARCH} -> $OUT"
fi

HOST_ARCH_FLAG="-march=native"
if [[ "$(uname -m)" != "x86_64" ]]; then
    HOST_ARCH_FLAG=""
fi

mkdir -p "$OBJ_DIR"

CPP_SRCS=(
    src/gguf.cpp
    src/repack.cpp
    src/ple_ram.cpp
    src/cpu_moe.cpp
    src/tiered_kv.cpp
    src/main.cpp
)
CU_SRCS=(
    src/sm75_gemm.cu
    src/qwen4_ops.cu
    src/dflash2_sm75.cu
    src/engine.cu
)

PIDS=()
LOGS=()
CU_OBJS=()
ALL_OBJS=()

echo "[build_linux] Compiling ${#CPP_SRCS[@]} C++ + ${#CU_SRCS[@]} CUDA units in parallel..."

for s in "${CPP_SRCS[@]}"; do
    b="$(basename "${s%.*}")"
    o="$OBJ_DIR/${b}.o"
    l="$OBJ_DIR/${b}.log"
    ALL_OBJS+=("$o")
    LOGS+=("$l")
    "$NVCC" -O3 -std=c++17 -Xcompiler "-O3 ${HOST_ARCH_FLAG} -pthread" -c "$s" -o "$o" >"$l" 2>&1 &
    PIDS+=($!)
done

for s in "${CU_SRCS[@]}"; do
    b="$(basename "${s%.*}")"
    o="$OBJ_DIR/${b}.o"
    l="$OBJ_DIR/${b}.log"
    ALL_OBJS+=("$o")
    CU_OBJS+=("$o")
    LOGS+=("$l")
    "$NVCC" -O3 --use_fast_math -std=c++17 "${GENCODE_FLAGS[@]}" -Xptxas -v -diag-suppress 177,550 \
        -Xcompiler "-O3 ${HOST_ARCH_FLAG} -pthread" -c "$s" -o "$o" >"$l" 2>&1 &
    PIDS+=($!)
done

FAILED=0
for idx in "${!PIDS[@]}"; do
    if ! wait "${PIDS[$idx]}"; then
        echo "[build_linux] FAILED: see ${LOGS[$idx]}" >&2
        tail -n 40 "${LOGS[$idx]}" >&2 || true
        FAILED=1
    fi
done
if [[ "$FAILED" -ne 0 ]]; then
    exit 1
fi

SPILLS=0
for s in "${CU_SRCS[@]}"; do
    b="$(basename "${s%.*}")"
    l="$OBJ_DIR/${b}.log"
    c="$(grep -Ec '[1-9][0-9]* bytes spill' "$l" || true)"
    if [[ "$c" -gt 0 ]]; then
        echo "[build_linux] WARNING: $c register spill(s) in $s:" >&2
        grep -E -B2 -A1 '[1-9][0-9]* bytes spill' "$l" >&2 || true
        SPILLS=$((SPILLS + c))
    fi
done

echo "[build_linux] Linking $OUT..."
"$NVCC" "${GENCODE_FLAGS[@]}" "${ALL_OBJS[@]}" -Xcompiler "-pthread" -lpthread -o "$OUT"

STACKS=0
if command -v "$CUOBJDUMP" >/dev/null 2>&1; then
    STACKS="$("$CUOBJDUMP" --dump-resource-usage "$OUT" | grep -Ec 'STACK:[1-9]' || true)"
fi

echo "[build_linux] OK | ARCH=${ARCH} | OUT=${OUT} | NONZERO_SPILLS=${SPILLS} | NONZERO_STACKS=${STACKS}"
if [[ "$SPILLS" -gt 0 || "$STACKS" -gt 0 ]]; then
    echo "[build_linux] NOTE: non-zero spills/stacks detected for ${ARCH}; check logs in ${OBJ_DIR}/" >&2
fi
