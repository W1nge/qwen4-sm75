#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

NVCC="${NVCC:-nvcc}"
CUOBJDUMP="${CUOBJDUMP:-cuobjdump}"
OUT="${OUT:-qwen4-sm75}"
ALLOW_SPILLS="${ALLOW_SPILLS:-0}"

# Detect CUDA version for dynamic Fatbin gencode list
NVCC_VER="$("$NVCC" --version 2>&1 | grep -Eo 'release [0-9]+\.[0-9]+' | head -n1 | awk '{print $2}' || echo '12.4')"
CUDA_MAJ="${NVCC_VER%%.*}"
CUDA_MIN="${NVCC_VER#*.}"

# Detect GPU architecture if ARCH is not explicitly set (e.g. ARCH=sm_80, ARCH=sm_75, ARCH=fat)
ARCH="${ARCH:-${1:-auto}}"
if [[ "$ARCH" == "auto" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.[:space:]')"
        if [[ -n "$CC" ]]; then
            if [[ "$CC" -ge 100 && ( "$CUDA_MAJ" -lt 12 || ( "$CUDA_MAJ" -eq 12 && "$CUDA_MIN" -lt 8 ) ) ]]; then
                echo "[build_linux] Note: sm_${CC} requires CUDA 12.8+ (found ${NVCC_VER}); targeting compute_89 PTX JIT" >&2
                ARCH="sm_89"
            else
                ARCH="sm_${CC}"
            fi
        else
            ARCH="sm_80"
        fi
    else
        ARCH="sm_80"
    fi
fi

GENCODE_FLAGS=()
ARCH_LIST=()
if [[ "$ARCH" == "fat" ]]; then
    ARCH_LIST=(sm_75 sm_80 sm_86 sm_89)
    PTX_FALLBACK="compute_89"
    if [[ "$CUDA_MAJ" -gt 12 || ( "$CUDA_MAJ" -eq 12 && "$CUDA_MIN" -ge 8 ) ]]; then
        ARCH_LIST+=(sm_90 sm_120)
        PTX_FALLBACK="compute_120"
    fi
    for a in "${ARCH_LIST[@]}"; do
        cc="${a#sm_}"
        GENCODE_FLAGS+=(-gencode "arch=compute_${cc},code=sm_${cc}")
    done
    GENCODE_FLAGS+=(-gencode "arch=${PTX_FALLBACK},code=${PTX_FALLBACK}")
    OBJ_DIR="${OBJ_DIR:-build/linux_obj_fat}"
    echo "[build_linux] Building FATBIN (${ARCH_LIST[*]} + ${PTX_FALLBACK} PTX | CUDA ${NVCC_VER}) -> $OUT"
else
    IFS=',' read -r -a ARCH_LIST <<< "$ARCH"
    if [[ "${#ARCH_LIST[@]}" -eq 1 ]]; then
        GENCODE_FLAGS=("-arch=${ARCH_LIST[0]}")
    else
        for a in "${ARCH_LIST[@]}"; do
            cc="${a#sm_}"
            GENCODE_FLAGS+=(-gencode "arch=compute_${cc},code=sm_${cc}")
        done
    fi
    OBJ_DIR="${OBJ_DIR:-build/linux_obj_${ARCH//,/_}}"
    echo "[build_linux] Building for ${ARCH} (CUDA ${NVCC_VER}) -> $OUT"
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

NVCC_THREADS=()
if [[ "${#ARCH_LIST[@]}" -gt 1 ]]; then
    NVCC_THREADS=(--threads 4)
fi

for s in "${CU_SRCS[@]}"; do
    b="$(basename "${s%.*}")"
    o="$OBJ_DIR/${b}.o"
    l="$OBJ_DIR/${b}.log"
    ALL_OBJS+=("$o")
    LOGS+=("$l")
    "$NVCC" -O3 --use_fast_math -std=c++17 ${NVCC_THREADS[@]+"${NVCC_THREADS[@]}"} "${GENCODE_FLAGS[@]}" -Xptxas -v -diag-suppress 177,550 \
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
        echo "[build_linux] SPILL DETECTED ($c) in $s:" >&2
        grep -E -B2 -A1 '[1-9][0-9]* bytes spill' "$l" >&2 || true
        SPILLS=$((SPILLS + c))
    fi
done

echo "[build_linux] Linking $OUT..."
"$NVCC" "${GENCODE_FLAGS[@]}" "${ALL_OBJS[@]}" -Xcompiler "-pthread" -lpthread -o "$OUT"

STACKS=0
if command -v "$CUOBJDUMP" >/dev/null 2>&1; then
    STACKS="$("$CUOBJDUMP" --dump-resource-usage "$OUT" | grep -Ec 'STACK:[1-9]' || true)"
    if [[ "$STACKS" -gt 0 ]]; then
        echo "[build_linux] STACK FRAME DETECTED ($STACKS) in $OUT:" >&2
        "$CUOBJDUMP" --dump-resource-usage "$OUT" | grep -E -B1 'STACK:[1-9]' | head -n 40 >&2 || true
    fi
fi

if [[ "$ALLOW_SPILLS" != "1" && ( "$SPILLS" -gt 0 || "$STACKS" -gt 0 ) ]]; then
    echo "[build_linux] ZERO-SPILL/STACK GATE FAILED | ARCH=${ARCH} | OUT=${OUT} | NONZERO_SPILLS=${SPILLS} | NONZERO_STACKS=${STACKS}" >&2
    exit 2
fi
echo "[build_linux] OK | ARCH=${ARCH} | OUT=${OUT} | NONZERO_SPILLS=${SPILLS} | NONZERO_STACKS=${STACKS}"
