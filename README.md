# `qwen4-sm75`: First-Principles SM75 CUDA Inference Engine for Qwen4-35B-A3B

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v18.0--solaris-amber.svg)](bench/results_v18_solaris.json)
[![CUDA SM75](https://img.shields.io/badge/CUDA-Turing%20SM75%20(RTX%202080%20Ti%2022GB)-cyan.svg)](#hardware--architecture)

A ground-up, zero-framework C++/CUDA inference engine built specifically for **Qwen4-35B-A3B MoE** (`40` layers: `30` GDN + `10` QSA, `HC=4`, `D=2048`, `I_MOE=512`, `256` routed experts, `248,320` vocab, `10.73 GiB` PLE + `DFlash2` speculative drafter) on a **single NVIDIA Turing SM75 GPU (RTX 2080 Ti 22GB)** + host DDR4 RAM.

Every kernel, quantization layout, Tensor Core pipeline, CUDA Graph, tiered KV scheduler, and speculative tree verifier is engineered directly from first-principles TU102 hardware physics (`68` SMs, `563.8 GB/s` sustained GDDR6, `215.2 TOPS` IMMA-I8, `107.6 TFLOPS` HMMA-F16, `5.5 MB` L2, `64 KB` L1 / `32 KB` SMEM carveout) under six strict release gates: **`0` register spills, `0` stack frames (`cuobjdump`), `100%` kernel self-test pass, `40/40` bit-exact `none == hybrid` parity (`0` diffs), `40/40` `gt50 = 0` (zero `>50 ms` frame stalls), and `32/32` `100%` long-context recall up to `262,144` tokens**.

---

## Highlights — V18 ("Project Solaris", Tag `v18.0-solaris`)

All numbers below come verbatim from [`bench/results_v18_solaris.json`](bench/results_v18_solaris.json) on a single **RTX 2080 Ti 22GB + Intel Raptor Lake 20C/28T**:

- **262K Full-Window Prefill at `4,567 t/s` (`57.1 s`) Crazy / `3,884 t/s` (`67.1 s`, `65.4 s` clean-card) Lossless**:
  - **Short-chunk `PF816` Stage** breaks **`6,086.9 tok/s` (`134.06 ms`)** in Crazy and **`5,479.7 tok/s` (`148.91 ms`)** in Lossless.
  - **200K Track II (`--pf-sparse 200`) Stage**: **`5,310.2 tok/s`** (Crazy) / **`4,846.0 tok/s`** (Lossless).
  - **260.8K Full-Window Cold Prefill (Track II)**: **`57.1 s` (`4,566.8 tok/s`)** in Crazy (100% GPU-resident KV, `0` PCIe DMA, `3.34 GiB` VRAM still free!) and **`67.1 s` (`3,883.8 tok/s`; `65.4 s` / `3,986.3 tok/s` on idle GPU)** in Lossless (`cold_ram = 0%`, 100% weight-lossless `UD-IQ4_XS`!).
- **Up to `522.5 tok/s` Long-Context Decode & `443.3 tok/s` at Full 260.8K Window (`0` diffs, `gt50 = 0`)**:
  - **Crazy `101.3K` 3-Hop Track I Exact**: **`522.53 tok/s`** (`gap = 16.6 ms`, `0` diffs, `4/4` recall).
  - **Crazy `260.8K` Full-Window Track II**: **`443.25 tok/s`** (`gap = 17.1 ms`, `0` diffs, `3/3` recall).
  - **Crazy Short 4-Domain Mean (`262K` ctx)**: **`378.0 tok/s`** (`EN 315.3 / ZH 330.9 / Py 440.1 / JSON 425.7`).
  - **Lossless `4.1K → 260.8K` (`cold_ram = 0%`)**: **`281.6 → 218.7–265.4 tok/s`** Hybrid (`134.0 → 116.0–117.6 tok/s` Bare `none`), **`40/40` `0` diffs**, **`40/40` `gt50 = 0`**, peak temp **`74 °C`**.
- **Zero Perplexity Degradation & Tight Prefill-NLL**:
  - 7,210-token 6-domain exact 248K-vocab PPL: **Lossless `2.908933`**, **Crazy `3.185071`**.
  - 7,209-token `PF816` vs `T=16` Prefill-NLL drift: **Lossless `+0.001091`**, **Crazy `-0.001120`** (both well within `< 0.003`).
- **Two Long-Context Tracks — 100% Accuracy (`32/32` across Task A 3-Needle, Task B 3-Hop Chain, Task C 20-Event Global Aggregation)**:
  - **Track I (Exact Dense)**: Exact attention over all tokens (`4.1K → 260.8K`), zero approximation.
  - **Track II (`--pf-sparse 200`)**: Dual-32t INT8 Quest block-sparse prefill & zero-sync GPU-native decode graph (`101K → 261K`), maintaining `100%` recall even on 20-event global aggregation across 261K tokens.

---

## Nine-Generation Evolution (`V10 → V18 Solaris`)

| Metric (Single RTX 2080 Ti 22GB) | V10 | V12 | V13 | V15 | V16 | V17 Hyperion | **V18 Solaris** | Gain vs V10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lossless 7.2K Exact PPL (`248K` vocab) | `2.912288` | `2.910629` | `2.910629` | `2.908933` | `2.908933` | `2.908933` | **`2.908933`** | `-0.0034` |
| Crazy 7.2K Exact PPL (`248K` vocab) | `3.212593` | `3.202009` | `3.202009` | `3.185071` | `3.185071` | `3.185071` | **`3.185071`** | `-0.0275` |
| Crazy `PF816` Stage (`pos=816`) | — | — | — | — | `5,342.3` | `5,877.9` | **`6,086.9 t/s`** | `+13.9%` vs V16 |
| Crazy Short 4-Domain Mean (`HYB`) | `292.1` | `313.4` | `341.6` | `362.0` | `364.7` | `375.4` | **`378.0 t/s`** | **`+29.4%`** |
| Lossless `260.8K` Track II Prefill | — | `2,331.2` | `2,720.1` | `3,263.9` | `3,342.0` | `3,853.8` | **`3,883.8 t/s`** (`67.1 s` / `65.4 s` idle) | **`+66.6%`** vs V12 |
| Crazy `260.8K` Track II Prefill | — | — | — | — | `4,110.1` | `4,417.3` | **`4,566.8 t/s`** (`57.1 s`) | `+11.1%` vs V16 |
| Crazy `101.3K` 3-Hop Decode (`HYB`) | `281.3` | — | `378.6` | `488.5` | `504.5` | `517.4` | **`522.5 t/s`** | **`+85.7%`** |
| Crazy `260.8K` Full-Window Decode (`HYB`) | — | — | `318.1` | `354.1` | `413.8` | `425.0` | **`443.3 t/s`** | **`+39.4%`** vs V13 |

---

## Verified 4K → 262K Scaling Results (`bench/results_v18_solaris.json`)

> **Transparency Note**: The V18 40-run capture ran alongside active desktop GPU load (`15%–39%` GPU, `1.1–1.3 GiB` VRAM); `L_260k_track1` hit one transient desktop preemption (`70.1 t/s`). All 40 runs are reported verbatim without filtering or interpolation, and all 6/6 Hard Gates passed (`40/40` `0` diffs, `40/40` `gt50 = 0`, `32/32` 100% accuracy).

### Lossless 262K (`UD-IQ4_XS`, `cold_ram = 0%`, 676-Slot Tiered LRU KV + Zero-Bubble DMA)

| Context / Task | Track | Prefill (`tok/s`) | PP Time | `NONE` (`tok/s`) | `HYBRID` (`tok/s`) | `HYB` Max Gap | Parity | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `4.1K` Task A (3-Needle) | Track I Exact | `4,392.9` | `0.9 s` | `133.99` | `281.59` | `19.9 ms` | `0` | `3/3` |
| `48.7K` Task A / B / C | Track I Exact | `3,855.9 / 3,835.8 / 3,792.9` | `12.6–12.9 s` | `127.9–129.0` | `281.2 / 293.5 / 318.2` | `22.0–22.8 ms` | `0` | `100%` |
| `101.3K` Task A / B / C | Track I Exact | `3,153.0 / 3,137.4 / 3,125.7` | `32.1–32.5 s` | `124.8–125.1` | `283.2 / 273.9 / 322.7` | `24.1–25.5 ms` | `0` | `100%` |
| `202.5K` Task A (3-Needle) | Track I Exact | `2,357.7` | `85.9 s` | `120.13` | `239.33` | `29.9 ms` | `0` | `3/3` |
| `101.3K` Task A / B / C | Track II `Sp200` | `3,998.9 / 3,971.3 / 3,970.5` | `25.3–25.6 s` | `124.2–124.4` | `242.8 / 279.1 / 318.6` | `23.1–25.8 ms` | `0` | `100%` |
| `202.5K` Task A (3-Needle) | Track II `Sp200` | `3,907.0` | `51.8 s` | `119.98` | `237.79` | `27.2 ms` | `0` | `3/3` |
| **`260.8K` Task A / B / C** | **Track II `Sp200`** | **`3,883.8` / `3,669.3` / `3,651.1`** | **`67.1–71.5 s`** | **`114.3–117.6`** | **`218.7 / 265.4 / 253.3`** | **`28.5–36.7 ms`** | **`0`** | **`100%`** |

### Crazy 262K (`H_32` FWHT + Hot-40% `IQ3_S` / Cold-60% `IQ2_S`, 100% GPU KV, `0` PCIe DMA)

| Context / Task | Track | Prefill (`tok/s`) | PP Time | `NONE` (`tok/s`) | `HYBRID` (`tok/s`) | `HYB` Max Gap | Parity | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `4.1K` Task A (3-Needle) | Track I Exact | `4,940.1` | `0.8 s` | `175.16` | `321.40` | `15.2 ms` | `0` | `3/3` |
| `48.7K` Task A / B / C | Track I Exact | `4,238.8 / 4,232.6 / 4,219.6` | `11.5–11.6 s` | `169.1–170.5` | `408.4 / 453.9 / 426.2` | `14.5–16.1 ms` | `0` | `100%` |
| `101.3K` Task A / B / C | Track I Exact | `3,459.7 / 3,406.4 / 3,420.2` | `29.3–29.7 s` | `163.4–166.0` | `350.4 /` **`522.5`** `/ 399.3` | `16.4–16.7 ms` | `0` | `100%` |
| `202.5K` Task A (3-Needle) | Track I Exact | `2,539.8` | `79.8 s` | `162.80` | `433.48` | `17.0 ms` | `0` | `3/3` |
| `260.8K` Task A (3-Needle) | Track I Exact | `2,193.2` | `118.9 s` | `156.33` | `371.25` | `17.6 ms` | `0` | `3/3` |
| `101.3K` Task A / B / C | Track II `Sp200` | `4,473.6 /` **`4,681.5`** `/ 4,631.7` | **`21.6–22.7 s`** | `167.5–171.5` | `355.0 / 475.1 / 445.1` | `16.1–22.2 ms` | `0` | `100%` |
| `202.5K` Task A (3-Needle) | Track II `Sp200` | `4,557.3` | `44.4 s` | `166.74` | `419.90` | `16.6 ms` | `0` | `3/3` |
| **`260.8K` Task A / B / C** | **Track II `Sp200`** | **`4,566.8`** `/ 4,261.1 / 4,365.8` | **`57.1–61.2 s`** | **`154.1–162.3`** | **`443.3`** `/ 389.7 / 398.0` | **`17.0–19.5 ms`** | **`0`** | **`100%`** |

---

## Hardware & Architecture

### Core Microarchitectural Pillars (V1 → V18)

1. **SM75 Tensor Core GEMM & Quantization Engine (`src/sm75_gemm.cu`, `src/repack.cpp`)**
   - Native Turing `mma.sync.aligned.m8n8k16` (`IMMA-I8`) and `mma.sync.aligned.m16n8k8` (`HMMA-F16`) kernels with zero register spills and zero stack frames across `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_XS`, `IQ3_S`, and `IQ2_S`.
   - **`Q8_SB256` Superblock Activations**: Fused `HC_up + HC_mix + Q8_SB256` (`256×24`), `T_tile=48` (`2 CTAs/SM`) `MoE_GU` with dedicated 48-token Split-T queue, `128×48` exact-wave dense prefill (`GDN_out`, `QSA_out`, `SharedEx`), and zero-SMEM `PRMT` LUT decoders.
   - **Online 5-Instruction `H_32` Walsh-Hadamard Transform (`--moe-fwht`)**: Orthogonal 32-point butterfly (`__shfl_xor_sync`) suppressing channel outliers by `5.66×` for Hessian-ranked Hot-40% `IQ3_S` / Cold-60% `IQ2_S` (`2.3125 bpw`) MoE in `--crazy` mode, with `.sm75cache` binary repacking cache (`~12–15 s` warm load).
   - **68-SM PTX Acquire-Release Mega-HC** (`T=1..3`) + high-occupancy fused `HC` (`T=4..16`) + zero-copy Core-152K LM Head & GPU Tree-Walk Argmax.

2. **Hybrid GDN + QSA Attention Engine (`src/qwen4_ops.cu`, `src/tiered_kv.cpp`)**
   - **GDN Linear Recurrence**: Chunkwise WY prefill (`k_gdn_wy_prep` 256t `2 CTAs/SM`, `k_gdn_wy_norm_quant_sb256`) + FP32 / scaled-FP16 recurrent decode with exact binary-tree state matching across `T=1..16`.
   - **QSA Attention**: `0-ULP` register double-buffered `K+V` prefetch across all verify widths `T=1/2/4/8/16` (including `SWAP_XZ`, cutting `QSA_SP135 @ 200K` to `0.43 / 0.44 / 0.58 / 1.26 ms`), `HMMA.1688.F16` + `IMMA` prefill (`nw=12`, exact FP16 subnormal skip), and Dual-32t INT8 Quest block-sparse radix Top-K selector (`--pf-sparse 200`, `--qsa-sparse`).
   - **Tiered 262K Zero-Bubble KV Pool (`src/tiered_kv.cpp`)**: Keeps 100% of Lossless `UD-IQ4_XS` weights (`18.90 GiB`) permanently GPU-resident (`cold_ram = 0%`) while streaming distant 64-token KV blocks via 676-slot GPU hot pool, per-layer deferred D2H flush (`0` sync stalls), 32-block double-buffered micro-batch H2D, and `O(640)` single-pass LRU eviction.

3. **Sub-Millisecond SM75 DFlash2 Speculative Tree + 262K Suffix Cursor (`src/dflash2_sm75.cu`, `src/suffix_cursor.hpp`, `src/main.cpp`)**
   - `~1.0 ms` CUDA-Graph INT8 Tensor Core DFlash2 drafter paired with zero-latency CPU suffix-match & edit cursor.
   - Unified Wide-Tree (`T <= 16`) + 4-slot Mid-Chain Pivot Competition + Leaf-Node 4..6-gram Suffix Grafting + silicon-anchored latency controller.
   - Exact Lossless Leviathan/Chen stochastic speculative rejection sampling (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `seed`) + `<think>`-aware Host-RAM Multi-Turn Prefix Cache (`--prefix-cache-mb`).

4. **Host-RAM PLE & Optional AVX-VNNI Heterogeneous Co-Execution (`src/ple_ram.cpp`, `src/cpu_moe.cpp`)**
   - `VirtualAlloc` RAM-resident `10.73 GiB` PLE `IQ4_NL` table (`0.005–0.055 ms` gather).
   - Optional hybrid CPU `AVX-VNNI` (`vpdpbusd`) cold-expert co-execution (`--cold-exp-ram`) synchronized inside an unbroken CUDA Graph via a single-poller pinned spin-mailbox.

---

## Requirements & Build

### Hardware & Toolchain
- **GPU**: NVIDIA Turing SM75 (`RTX 2080 Ti 22GB` tested; `>= 22 GB` VRAM recommended for 262K Lossless `cold_ram = 0%`, `>= 16 GB` for short-context `--crazy`)
- **CPU / RAM**: x86-64 with AVX2 (optional AVX-VNNI) and `>= 32 GiB` host RAM (for 10.73 GiB RAM-resident PLE + 262K tiered KV host pool)
- **Compiler**: Windows MSVC BuildTools (`vcvars64.bat`) + CUDA Toolkit `12.4+` (`nvcc -arch=sm_75`)
- **Python (optional, for server & benchmarks)**: Python `3.10+` with `tokenizers` (`pip install tokenizers`)

### Model Weights (Not Included in Repository)
Supply your local paths via CLI flags (`--trunk`, `--ple`, `--draft-pack`, `--tokenizer`):
- `trunk40.gguf` — Qwen4-35B-A3B `UD-IQ4_XS` 40-layer trunk weights
- `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` — PLE table shard
- `qwen4-dflash2-q4-selector.pack` — DFlash2 speculative drafter weights (optional; pass `--draft none` to run bare target model)
- `qwen4_v10.imat` — Pre-calibrated Hessian & routing-mass importance matrix (**included** in repo root, `560 KiB`)

### Build from Source

Edit the `vcvars64.bat` and `nvcc.exe` paths in [`build.cmd`](build.cmd) (or [`scripts/check_build.ps1`](scripts/check_build.ps1)) to match your local MSVC / CUDA installation, then run:

```cmd
:: Standard release build
build.cmd

:: Strict zero-spill verification build (-Xptxas -v; exits non-zero if any kernel spills!)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\check_build.ps1
```

---

## Quick Start

### 1. OpenAI-Compatible HTTP / SSE Server (`server.py`)

Exposes `/health`, `/v1/models`, `/v1/chat/completions`, and `/v1/completions` with streaming SSE, `<think>` `reasoning_content` separation, full sampling controls (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `seed`), and automatic Host-RAM Prefix Cache:

```cmd
:: Lossless 262K (Track II --pf-sparse 200, 100% weight-lossless, cold_ram=0%)
python server.py --trunk <path\to\trunk40.gguf> --ple <path\to\ple.gguf> --draft-pack <path\to\df2.pack> --tokenizer <path\to\tokenizer.json> --kv-q8 --pf-sparse 200 --max-ctx 262144 --cache cache --port 8080

:: Crazy 262K (100% GPU KV, 0 PCIe DMA, 4,567 t/s PP / up to 522 t/s HYB!)
python server.py --crazy --trunk <path\to\trunk40.gguf> --ple <path\to\ple.gguf> --draft-pack <path\to\df2.pack> --tokenizer <path\to\tokenizer.json> --kv-q8 --pf-sparse 200 --max-ctx 262144 --cache cache --port 8080
```

### 2. Direct CLI & Self-Verification

```cmd
:: Run built-in SM75 kernel self-tests (bit-exact / tolerance check on all fused kernels)
qwen4-sm75.exe --kv-q8 --max-ctx 4096 --cache-dir cache --kernel-selftest
qwen4-sm75.exe --crazy --kv-q8 --max-ctx 4096 --cache-dir cache --kernel-selftest

:: Hardware CUDA-Graph & Prefill-816 stage profiling
qwen4-sm75.exe --crazy --kv-q8 --max-ctx 262144 --cache-dir cache --profile
qwen4-sm75.exe --crazy --kv-q8 --tiered-kv 0 --cache-dir cache --profile-prefill 816

:: Exact full-248,320-vocab Perplexity evaluation (7,210 tokens, 6 domains)
qwen4-sm75.exe --kv-q8 --tiered-kv 0 --cache-dir cache --eval-ppl bench\ppl_corpus_v10.csv
qwen4-sm75.exe --crazy --kv-q8 --tiered-kv 0 --cache-dir cache --eval-ppl bench\ppl_corpus_v10.csv

:: Bit-exact greedy parity check (none == hybrid)
qwen4-sm75.exe --crazy --kv-q8 --cache-dir cache --draft hybrid --parity-check --max-tokens 128

:: Full 40-run V18 Solaris 4K -> 262K verification suite
python bench\bench_v18_solaris.py
```

---

## Directory Layout

| Path | Description |
|---|---|
| `src/sm75_gemm.cu`, `src/sm75_gemm.cuh` | SM75 IMMA-I8 / HMMA-F16 GEMM, `Q8_SB256` fused `HC` / `MoE_GU` / `MoE_DN` / dense prefill, online `H_32` FWHT, zero-SMEM `PRMT` `IQ4_XS`/`IQ3_S`/`IQ2_S` decoders, 68-SM Mega-HC, Core-152K LM Head & Tree-Walk Argmax |
| `src/qwen4_ops.cu`, `src/qwen4_ops.cuh` | `0-ULP` K+V prefetch QSA Verify (`T=1..16`), `HMMA`/`IMMA` QSA Prefill, Dual-32t Quest Radix Top-K, Chunkwise WY GDN Prefill & Decode, `k_eval_nll_rows`, `k_logits_top128_stats` |
| `src/engine.cu`, `src/engine.hpp` | 40-layer orchestrator, CUDA Graph capture/replay (full & 11-segment tiered), `Prefill-816` pipeline, `.sm75cache`, `--profile`, `--kernel-selftest`, `--eval-ppl`, stochastic `commit_stochastic` |
| `src/tiered_kv.cpp`, `src/tiered_kv.hpp` | 262K 676-slot GPU hot KV pool, per-layer deferred D2H flush, 32-block double-buffered H2D micro-batching, `O(640)` LRU eviction |
| `src/dflash2_sm75.cu`, `src/dflash2_sm75.hpp` | Sub-ms SM75 INT8 Tensor Core DFlash2 drafter, tree candidate generator, epoch-remapped ring snapshots, bigram selector scores |
| `src/suffix_cursor.hpp` | Zero-latency CPU suffix-match, sticky edit-cursor, multi-branch root & leaf-node grafting |
| `src/repack.cpp`, `src/sm75_types.hpp` | Multi-threaded SM75 16×32 tile repacker, offline `H_32` FWHT, Hessian `imatrix` `IQ3_S`/`IQ2_S` quantization |
| `src/ple_ram.cpp`, `src/ple_ram.hpp` | 100% RAM-resident `10.73 GiB` PLE `IQ4_NL` table & embedding gatherer |
| `src/cpu_moe.cpp`, `src/cpu_moe.hpp` | Optional AVX-VNNI hybrid CPU+GPU cold-expert co-execution engine |
| `src/gguf.cpp`, `src/gguf.hpp` | Standalone GGUF v3 parser & GGML reference dequantizer |
| `src/main.cpp` | CLI, persistent `--serve` worker, Host-RAM `<think>`-aware Prefix Cache LRU, adaptive Wide-Tree / Pivot optimizer, Leviathan/Chen rejection sampler |
| `server.py` | OpenAI-compatible HTTP/SSE server |
| `qwen4_v10.imat`, `qwen4_v7.imat` | Pre-calibrated multi-domain Hessian & routing-mass importance matrices |
| `scripts/` | `check_build.ps1` (strict zero-spill compiler gate) & `build_fast.ps1` |
| `bench/` | Multi-domain PPL corpora (`ppl_corpus_v10.csv`), calibration scripts, and complete benchmark suites & raw JSON records (`results_v4.json` → `results_v18_solaris.json`) |
| `tests/` | Unit tests for SM75 GEMM & DFlash2 kernels |

---

## License

This project is released under the **MIT License** — see [`LICENSE`](LICENSE) for full details.
