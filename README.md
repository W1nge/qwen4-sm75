# `qwen4-sm75`: First-Principles SM75 CUDA Inference Engine for Qwen4-35B-A3B

A ground-up standalone C++/CUDA inference engine built specifically for **Qwen4-35B-A3B** (`UD-IQ4_XS` + `PLE` + `DFlash2`) on **NVIDIA Turing SM75 (RTX 2080 Ti 22GB)** + host RAM, engineered directly from first-principles hardware memory-bandwidth (`563.8 GB/s` GDDR6 wall) and INT8/FP16 Tensor Core (`107 TOPS`) limits.

---

## First-Principles Breakthroughs (v9.5 CPU+GPU Heterogeneous Lossless 262K + v9 "Project Flatline")

### v9.5 — CPU+GPU AVX-VNNI Parallel Cold-Expert Co-Execution (Lossless 262K ≈ All-GPU Speed!)

Eliminates the PCIe 3.0 UVA bottleneck (`~9–11 GB/s`) that previously slowed Track I Lossless 262K to `60–85 tok/s` Bare / `107–133 tok/s` Hybrid / `570–925 tok/s` Prefill, replacing it with **local CPU VEX `AVX-VNNI` (`vpdpbusd`) + `F16C` on Dual-Channel DDR4-3866 (`47.20 GB/s`, `5×` faster than PCIe 3.0)** running **in parallel with GPU hot experts inside a single unbroken CUDA Graph** (`0 bytes spill`, enabled automatically with `--cold-exp-ram`, legacy UVA available via `--no-cpu-moe`):

- **Pinned Spin-Mailbox + Single-Poller GPU L2 Broadcast (`src/cpu_moe.hpp`, `src/cpu_moe.cpp`, `src/sm75_gemm.cu`)**:
  - Fuses the `T=1` CPU cold-expert kick directly inside `k_router_topk_fused_t1`'s `sm_last` block (**`382` CUDA Graph nodes — identical to All-GPU Lossless!**), and uses a VRAM `GpuCpuSync` single-poller (`atomicMax` + `st.release.gpu`) so only **1 thread across 128 blocks** polls PCIe while the remaining 127 blocks wait in GPU L2 cache (**zero PCIe read storm**).
  - Fuses `k_moe_cpu_wait_scatter` with 16-byte `ld.global.cv.v4.f32` (`float4`) coalesced PCIe reads (`4×` fewer PCIe transactions, `-40` graph nodes on `T=2..8`), and enables full `T <= 8` DFlash2 verification!
- **Split-Topology Hybrid CPU Pool (`8P` Decode / `8P + 8E` Prefill) + Zero-Spill L1-Tiled AVX-VNNI**:
  - **Decode (`T=1..8`)**: Strictly **8 pinned physical P-cores @ max Turbo** (`E`-cores stay asleep at `0W`), 256-bit `hsum4_256` (1 cross-lane op vs 4), zero-padding `4,416 B` `CpuGuTile4` & `1,216 B` `CpuDnTile4`, and 64B cache-line-isolated `CpuDnBlk` (zero false sharing).
  - **Prefill (`T=256`)**: `PrefillGuard` wakes **`8P + 8E = 16` physical cores** (leaving 4 E-cores free for Windows/CUDA) with `1×`-unpack L1-tiled multi-token kernels, fine-grained `m <= 6` LPT descending work-stealing, and a P-core tail guard (final tasks reserved for P-cores -> zero E-core tail stragglers).
- **Verified Head-to-Head Results vs All-GPU Lossless (`bench/results_v9.json`, `PPL = 1.9036`, `diffs = 0`, `gt50 = 0`, `0 bytes spill`)**:
  - **4K (`4,014t`)**: **v9.5 (`cold=14%`) `PP 1,734.6 / NONE 128.46 / HYB 232.96 t/s`** vs **All-GPU Lossless (`≤52K` max!) `PP 1,889.3 / NONE 134.92 / HYB 222.95 t/s`** (**`95.2%` Bare, `104.5%` Hybrid — BEATS All-GPU!, `91.8%` Prefill, `+84–88%` over legacy GPU-UVA!**).
  - **48.8K (`48,846t`)**: **v9.5 (`cold=16%`, `594–707 MiB` VRAM free) `PP 1,389.4 / NONE 112.35 / HYB 173.51 t/s`** (`cold=14%` `HYB 176.60 t/s`) vs **All-GPU Lossless (`52K` max, OOMs at `100K+`!) `PP 1,602.6 / NONE 117.66 / HYB 173.77 t/s`** (**`95.5%` Bare, `99.9–101.6%` Hybrid — MATCHES/BEATS All-GPU!**).
  - **102K → 204K → 261.2K** *(All-GPU OOM!)*: **`PP 1,142 → 906 → 831 t/s`**, **`NONE 95.9 → 82.3 → 75.6 t/s`**, **`HYB 160.4 → 165.7 → 148.7 t/s`**, **`3/3` needles at every length** (`cold=16%` keeps `406–611 MiB` VRAM free & **`gt50 = 0`** across all 5 lengths!).

---

## First-Principles Breakthroughs (v9 "Project Flatline": 0→262K `Q8_0` Track I Lossless & Track II Crazy Flatline)

Building directly on v8 "Project Zenith", **v9 "Project Flatline"** attacks every remaining long-context bottleneck up to **`262,144` tokens** (`--kv-q8`, `0 bytes spill` across all SM75 PTX kernels, **`45/45` Multi-Needle recall**, **`15/15` `diffs = 0`**, **`15/15` `gt50 = 0`**):

1. **Shared 68-SM `Q8_0` IMMA/DP4A Verify (`k_qsa_imma_verify`) + Pure Full-Rate `HMMA.1688.F16` Prefill (`k_qsa_hmma_f16_prefill`)**
   - `k_qsa_imma_verify<T_W, NSPLITS=136>`: saturates all 68 SMs (`2` blocks/SM = `16` warps/SM at `T=5..8` in `29,984 B <= 32 KB` SMEM, coalesced `out_stage[8][256]` epilogue transpose, **0 spills**). Cuts `QSA_verify(10x) @ 200K` slope to **`0.0194 ms/K` @ `T=1` (99.5% of RTX 2080 Ti `563.8 GB/s` GDDR6 peak!)** and **`0.030 ms/K` @ `T=8` (`3.34×` flatter than v8's `0.1012 ms/K`)** — pushing 100% exact dense Crazy `Q8_0` Bare decode at `204K` from `65.2 → 100.4 tok/s (+54.0%)` and `261K` to `88.4 / 162.6 tok/s`!
   - `k_qsa_hmma_f16_prefill<4, KV_FMT>`: pure `107.6 TFLOPS` `HMMA.1688.F16` for **both** `Q@K^T` and `P@V` with 100% register-pinned FP16 Q (`32` regs) + in-place `half2` O (`32` regs) with exact 0-ULP power-of-2 renorm (`25 KB` SMEM, `64 KB` L1, **0 spills**), plus `float4` coalesced GDN prefill (`-17%` `GDN_rec`): cuts 10-layer `QSA_attn @ 200K` by **`-37%`** and lifts `204K` cold prefill from `844.5 → 1,054.3 tok/s (+24.8%)`!

2. **Track I — Zero-Weight-Loss 262K Lossless via Cold-Expert UVA Pinning (`--cold-exp-ram 18 --full-draft-head`)**
   - Solves the `-1.58 GiB` VRAM deficit that previously prevented 100% weight-lossless `UD-IQ4_XS` from running past ~64K on 22 GB VRAM — with **ZERO weight quantization loss (`PPL = 1.9038`, `diff_vs_gpu_ref = 0` bit-exact against all-GPU Lossless!)**.
   - Ranks experts per layer via `qwen4_v7.imat` (`exp_wsum`) and maps only the coldest `18%` (`47/256` experts = **`1.79%` routing mass**) into `cudaHostAllocMapped` zero-copy UVA pinned host RAM using existing 64-bit `d_exp_off` offsets (100% CUDA-Graph compatible, `0` spills, `T <= 6` cap keeps `gt50 = 0` and `744–963 MiB` VRAM free all the way to **`261,237` tokens** at `60.3 tok/s` Bare / `107.2 tok/s` Hybrid, **15/15 needles, `diffs = 0`**!).

3. **Track II — 10-Layer 68-SM Radix Quest Block-Sparse Flatline (`--qsa-sparse 101`)**
   - Maintains lightweight FP16 per-64-token-block K Min/Max envelopes (`80.0 MiB` VRAM @ 262K, `< 0.35 ms` prefill build, `< 1.5 µs` decode fast-exit).
   - Every 16 tokens (page-synchronized across `T=1` and `T=2..16` for **strict `diffs = 0`**), runs a **68-SM parallel L2-normalized per-head cosine scorer (`128` CTAs) + 4-pass deterministic Radix Histogram Top-K selector (`0.62 ms` for all 10 layers @ 260K — `28×` faster than 2-SM serial scan!)**, selecting `K_sink=2 + K_top=101 + K_local=32 + 1 tail = 136 blocks` (exact `1.00` block/split single-wave saturation on all 64/64 positions!).
   - **Result — A True Horizontal Decode Flatline from `48.8K` to `261.2K`**:
     - Bare `none`: **`161.8 → 166.2 → 160.4 → 162.0 tok/s`** (**`0.000 ms/K` slope**, **`+146%` over v8 at 204K**, `gap = 6.8–11.1 ms`, `gt50 = 0`)!
     - Speculative `hybrid`: **`273.1 → 315.8 → 248.5 → 264.9 tok/s`** (**`+91.6%` over v8 at 204K**, `gt50 = 0`)!
     - **`15/15` Multi-Needle Exact Recall (4K–261K)**, **`diffs = 0`**, **`3,838 MiB` VRAM free**, **65 °C peak**!

### Verified 0 → 262K `Q8_0` Scaling Table (`bench/results_v9.json` vs `bench/results_v8.json`, ALL `3/3` Needles, `diffs = 0`, `gt50 = 0`)

| Context (`Q8_0` KV) | **v8 Crazy** Bare / Hyb / PP | **v9 Crazy Dense** Bare / Hyb / PP | **v9 Crazy Flatline (`--qsa-sparse 101`)** Bare / Hyb / PP | **v9 Lossless 262K (`--cold-exp-ram 18`)** Bare / Hyb / PP |
|---|---:|---:|---:|---:|
| **4.0K** (`4,014t`) | ~175 / ~390 / 2,081 | **172.5 / 394.2 / 2,080** | **172.1 / 398.5 / 2,088** | **69.9 / 132.8 / 925** |
| **48.8K** (`48,846t`) | 131.3 / 227.0 / 1,668 | **147.6 / 236.9 / 1,793** | **161.8 / 273.1 / 1,417** | **85.2 / 112.2 / 783** |
| **102.0K** (`101,958t`) | 96.7 / 249.2 / 1,222 | **124.3 / 299.4 / 1,377** | **166.2 / 315.8 / 1,461** | **76.5 / 126.6 / 705** |
| **204.1K** (`204,068t`) | 65.2 / 129.7 / 845 | **100.4 / 152.1 / 1,054** | **160.4 / 248.5 / 993** | **65.8 / 115.5 / 570** |
| **261.2K** (`261,237t`) | *(untested / ~55)* | **88.4 / 162.6 / 855** | **162.0 / 264.9 / 904** | **60.3 / 107.2 / 601** |
| **Exact 248K PPL** | 2.0814 (FP16) | **2.0954 (`Q8_0`)** | **2.0954 (`Q8_0`)** | **1.9038 (`Q8_0`, `diff_vs_gpu=0`)** |

---

## First-Principles Breakthroughs (v8 "Project Zenith": Lossless v8 + `--turbo` + FWHT-IQ2_S `--crazy`)

1. **100% GPU-Resident 10,240 Experts (ZERO CPU Expert Sync) + RAM-Resident 10.73 GiB PLE Table**
   - Keeps all 10,240 routed experts (**16.56 GiB** in Lossless/Turbo, or **10.70 GiB** in v8 `--crazy` via online `H_32` FWHT + `imatrix`-guided 15% `IQ3_S` / 85% `IQ2_S`) + dense/LM head + DFlash2 + scratch 100% resident on a single 22 GB RTX 2080 Ti (**zero CPU expert offloads**).
   - Pins the entire 10.73 GiB PLE `IQ4_NL` table + 333 MiB `token_embd` in host DDR4 RAM (`VirtualAlloc`), cutting per-round PLE+embedding gather to **`0.005–0.055 ms`** (`gt50 = 0`, `gt100 = 0` across all standard, 5.5k Web Piano, and 48K–204K runs).

2. **Track I — 100% Bit-Exact Zero-Target-Loss Architecture (`diffs = 0` vs `UD-IQ4_XS`, Benefits ALL Modes)**
   - **Pillar 1 — Single-Pass `HMMA.1688.F32` Long-Context QSA Verify + Fast `PREFILL_T = 256` TC Prefill**:
     - Fixed-64-Grid `k_qsa_flash2_hmma_verify` executes completed 64-token KV blocks via single-pass `ldmatrix.m8n8.x4/.trans` + Turing `HMMA.1688.F32` (1× KV read across all `T = 2..16` speculative tokens, **0 bytes spill** across FP16/Q8_0/Q4_0 KV!) and the trailing `< 64`-token tail in exact FP32, giving **bit-exact `T=1 == T=2..16` parity (`diffs = 0`)** and boosting 48K/100K speculative decode to **`227–249 tok/s` (`gt50 = 0`, 2.6×–2.9× over v7)**!
     - `PREFILL_T = 256` double-buffered CUDA Graph prefill (`NW=8` `k_sm75_tc_prefill`, 16-token MoE loop tiling, 8-col-block `k_gdn_prefill_norm_quant` with exact per-token scaled FP16 roundtrip parity, pinned-Q `k_qsa_flash2_hmma_prefill`) pushes **4K prefill to `1,848–2,081 tok/s`**, **48K to `1,668 tok/s` (`29.3 s`)**, **102K to `1,222 tok/s` (`83.5 s`)**, **204K to `845 tok/s` (`241.6 s`)**, and **357K (`--kv-q4`) to `596 tok/s` (`598.9 s`)**.
   - **Pillar 2 — Zero-Spin PTX 6.0+ Acquire-Release Mega-HC (`coop_hc_mode = 1`) + Zero-Regression Hybrid Thresholds**:
     - 68-SM grid-synchronized Mega-HC cuts `T=1` CUDA Graph nodes from `543 → 382`; honest A/B profiling confirmed separate high-occupancy HC remains faster at `T >= 4` (`10.521 ms` vs `11.048 ms`), so `coop_hc_mode = 1` (`T <= 3` mega, `T >= 4` separate) stays default.
     - Calibrated `hybrid` cursor guards (`cal_cur >= 0.35/0.40/0.45`) eliminate false cursor-graft regressions across all 6 standard workloads (`Lossless` 6-WL mean `338.5 → 344.6 tok/s`, `Turbo` `384.6 → 396.7 tok/s`, `0` diffs).
   - **Pillar 4 — Host-RAM Multi-Turn Prefix KV + GDN + PLE + DFlash2 Ring LRU Cache (`--prefix-cache-mb`)**:
     - Snapshots GDN states/convs, PLE history, exact `[0..pos-1]` QSA KV (`FP16`/`Q8_0`/`Q4_0`), and epoch-remapped DFlash2 ring buffers in host RAM (default `2048 MiB` in `--serve`, `0` in CLI).
     - Automatically splits Checkpoint #1 right before Qwen4's trailing `<think>` token (`248068`), delivering **99.9%+ prefix cache hits** even when OpenAI clients strip `<think>...</think>` between turns: cuts **48.8K multi-turn Turn-2 TTFT from `30.09 s → 150.1 ms` (`200.5×` faster, `diffs = 0`, 100% needle retrieval)** and exact repeat to **`81.8 ms` (`368.6×` faster, `diffs = 0`)**.
   - **Pillar 5 — Full Stochastic Sampling + Exact Lossless Leviathan/Chen Speculative Rejection Sampling**:
     - Zero-spill GPU `k_logits_top128_stats` extracts exact Top-128 + exact full-248,320-vocab partition function `Z` + per-row exact `repetition_penalty` in `< 0.05 ms`, with lazy `15.2 MiB` allocation (**`0` VRAM and `0%` overhead in greedy mode**!).
     - Exports bigram-conditioned selector scores `d_sel_sc_[7][16]` from DFlash2 for exact temperature-matched Leviathan/Chen rejection sampling (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `seed`): delivers **`2.03×–2.20×` exact lossless speculative speedup at `temp = 0.7` (`169.0 → 343.5 tok/s`, `gt50 = 0`)**, **`0` diffs** on deterministic `rep_penalty = 1.15`, and **100% same-seed reproducibility (`det_d = 0`)**.

3. **Track II — Hardware-Wall-Breaking `--crazy` v8 (`FWHT-32 + 85% IQ2_S`, Pareto-Dominates v7!)**
   - **Pillar 3 — Online 5-Instruction `H_32` Walsh-Hadamard Transform (`--moe-fwht`) + 15% `IQ3_S` / 85% `IQ2_S` MoE**:
     - Applies orthogonal 32-point Walsh-Hadamard butterfly (`__shfl_xor_sync` masks `1,2,4,8,16`, `* rsqrt(32)`) on FFN `act_d_` and routed SwiGLU `dn_x` (offline-matched during repacking, persisted in `.sm75cache` v2), crushing `99×` channel outliers by `5.66×` and enabling **85% of mid-32 experts to run at `2.3125 bpw` `IQ2_S`** (**`10.70 GiB` MoE total — `-1.05 GiB` vs v7, `-5.86 GiB` vs Lossless, `7.25 GiB` free VRAM @ 8K!**).
     - Verified via exact full-248,320-vocab `--eval-ppl`: **`crazy_v8` achieves `PPL = 2.0814 (+9.45%)` — strictly LOWER perplexity than `crazy_v7` (`2.0975, +10.29%`)** while using `1.05 GiB` LESS VRAM and running faster!
     - Legacy presets remain intact via `--crazy-v7` and `--crazy-v6`.
   - **True Filled Extreme Long-Context on RTX 2080 Ti 22GB**:
     - **`204,045` real non-repetitive tokens (`--kv-q8 --max-ctx 262144`)**: `844.5 tok/s` prefill, **`129.7 tok/s` hybrid decode (`diffs = 0, gt50 = 0`)**, **`3/3` needles**, **`4,466 MiB` VRAM free**!
     - **`357,183` real non-repetitive tokens (`--kv-q4 --max-ctx 524288`)**: `596.4 tok/s` prefill, **`84.2 tok/s` hybrid decode (`diffs = 0`)**, **`3/3` needles**, **`4,049 MiB` VRAM free**!

---

## Verified Benchmarks — v8 (RTX 2080 Ti 22GB, `0 bytes spill`, Peak Temp ≤ 76 °C)

All numbers below come verbatim from [`bench/results_v8.json`](bench/results_v8.json) (`parity_diffs = 0` across every single workload from 256 tokens up to 357,183 tokens!).

### 1. Exact Full-248,320-Vocab Perplexity & MoE Footprint (`bench/ppl_corpus_v8.csv`, 2,268 tokens)

| Preset | MoE Format | MoE VRAM | Exact PPL (`248k` vocab) | ΔPPL vs Lossless | Bare `T=1` (8K) |
|---|---|---:|---:|---:|---:|
| **Lossless v8** (default) | 40L `IQ4_XS` / `Q4_K` (Top-8) | 16.56 GiB | **1.9017** | **+0.00%** | 138.6 tok/s |
| **`--turbo` v8** | 40L `IQ4_XS` / `Q4_K` (Top-7) + `Q4K` Dense/HC/LM | 16.56 GiB | **1.9781** | **+4.02%** | 166.5 tok/s |
| `--crazy-v7` (legacy) | Mid-32 50% `IQ3_S` / 50% `IQ2_S` (no FWHT) | 11.75 GiB | 2.0975 | +10.29% | 184.0 tok/s |
| **`--crazy` v8 (Zenith)** | **Mid-32 `H_32 FWHT` + 15% `IQ3_S` / 85% `IQ2_S`** | **10.70 GiB** | **2.0814** | **+9.45%** | **188.3 tok/s** |

### 2. Standard 6-Workload & 5.5K Web Piano Head-to-Head (`diffs = 0`, `gt50 = 0` on ALL!)

| Workload | **Lossless v8** Bare / `df2` / `hyb` | **`--turbo` v8** Bare / `df2` / `hyb` | **`--crazy` v8** Bare / `df2` / `hyb` |
|---|---:|---:|---:|
| **`edit_routes_a`** (768t) | 138.5 / 551.4 / **703.4** | 169.5 / 641.2 / **767.2** | **190.3 / 748.9 / 923.2** |
| **`count_a`** (800t) | 139.3 / 502.9 / **563.0** | 170.5 / 637.0 / **633.1** | **191.3 / 662.8 / 658.1** |
| **`story_a`** (512t) | 138.4 / 178.8 / **176.7** | 170.1 / 209.9 / **208.7** | **187.7 / 236.0 / 239.2** |
| **`en_free`** (256t) | 138.2 / 196.3 / **193.5** | 164.9 / 230.6 / **228.8** | **186.5 / 228.2 / 228.8** |
| **`zh_free`** (256t) | 138.8 / 205.7 / **201.9** | 163.6 / 242.8 / **243.6** | **186.7 / 255.1 / 251.9** |
| **`py_code`** (384t) | 138.6 / 228.3 / **228.8** | 160.4 / 293.4 / **299.0** | **187.6 / 306.6 / 308.0** |
| **6-Workload Mean** | **138.6** / 310.6 / **344.6** | **166.5** / 375.8 / **396.7** | **188.3** / 406.3 / **434.9** |
| **5.5K Web Piano (`think`)** | 135.7 / 269.0 / **265.5** | 166.0 / 327.4 / **323.6** | **186.4 / 503.2 / 614.6** (`8.95 s`) |
| **Complete EOS Web Piano** | **328.7 tok/s** (`12,468t, V8=OK, 7/7`) | **368.9 tok/s** (`19,423t, 7/7`) | **453.3 tok/s** (`6,303t in 13.9s, V8=OK, 7/7`) |
| **4K Prefill TTFT (`3,991t`)** | **2.16 s (`1,848.3 tok/s`)** | **2.15 s (`1,855.4 tok/s`)** | **1.92 s (`2,080.8 tok/s`)** |
| **Python `LRUTTLCache` unittest** | — | **PASS (`2,118t @ 436.1 tok/s`)** | **PASS (`1,280t @ 437.3 tok/s`)** |

### 3. Real Non-Repetitive Long-Context Stress Suite (`--crazy` v8, 48K → 102K → 204K → **357K**!)

| Real Filled Prompt (`--crazy` v8) | `max_ctx` | KV Format | Cold Prefill TTFT (`tok/s`) | Bare `none` | `dflash2` (`d`) | **`hybrid` (`d`, `gt50`)** | 3-Needle Depth (15/50/85%) | VRAM Free |
|---|---:|---|---:|---:|---:|---:|---|---:|
| **48.8K Non-Rep** (256t decode) | 65,536 | `Q8_0` | **29.28 s (`1,668.3 t/s`)** | **131.2 t/s** | **239.8** (`0`) | **227.0 t/s** (`0`, `0`) | **3/3 EXACT** | **6,648 MiB** |
| **102.0K Non-Rep** (256t decode) | 131,072 | `Q8_0` | **83.46 s (`1,221.6 t/s`)** | **96.7 t/s** | **216.0** (`0`) | **249.2 t/s** (`0`, `0`) | **3/3 EXACT** | **5,972 MiB** |
| **204.0K Non-Rep (True Filled!)** | 262,144 | `Q8_0` | **241.63 s (`844.5 t/s`)** | **65.2 t/s** | — | **129.7 t/s** (`0`, `0`) | **3/3 EXACT** | **4,466 MiB** |
| **357.2K Non-Rep (True Filled!)** | 524,288 | `Q4_0` | **598.92 s (`596.4 t/s`)** | **39.2 t/s** | — | **84.2 t/s** (`0`, `7`) | **3/3 EXACT** | **4,049 MiB** |

### 4. Multi-Turn Host-RAM Prefix Cache, Stochastic Sampling, `.sm75cache` v2 & Live `server.py`

- **48.8K OpenAI Multi-Turn Prefix Cache (`--prefix-cache-mb 2048`)**: Turn-1 Cold `30.13 s` → Turn-1 Repeat **`81.8 ms` (`368.6×`, `diffs = 0`)** → Turn-2 (`<think>` stripped, `hit = 48,805 / 48,848`) **`150.1 ms` vs `30.09 s` cold (`200.5×` faster, `diffs = 0`, 100% needles)**!
- **Stochastic Sampling (`temp = 0.7, top_p = 0.9, min_p = 0.05`)**: Python code `none = 169.0 → dflash2 = 335.9 → hybrid = 343.5 tok/s` (**`2.03×`** exact lossless Leviathan/Chen rejection sampling, `gt50 = 0`); Story `same_seed_diffs = 0`, `diff_seed_diffs = 192`; `Greedy + rep_penalty = 1.15` **`diffs = 0`**.
- **`.sm75cache` v2 (`--cache`)**: `crazy_v8` cold `111.61 s` → warm **`16.64 s` (`6.71×` faster, `cache_diffs = 0`)**.
- **Live 128K `server.py` Smoke Test**: Turn-1 streaming SSE (`temp = 0.7`) @ `183.7 tok/s` → Turn-2 multi-turn **`prefix_hit = 804 / 843` (`pp = 54.9 ms`, `407.8 tok/s`)**.

---

## Quick Start

### One-Click OpenAI-Compatible API Server (Recommended)
Double-click any launcher (serves `http://127.0.0.1:8080/v1/chat/completions`, streaming SSE + `<think>` `reasoning_content` + full OpenAI sampling `temperature`/`top_p`/`top_k`/`min_p`/`repetition_penalty`/`seed` + automatic 2 GiB Host-RAM Prefix Cache):
- **`Start-Qwen4-SM75.cmd`** — **100% Lossless v8** (`UD-IQ4_XS` + `T=256` Prefill + Single-Pass HMMA QSA + Mega-HC + Hybrid DFlash2, bit-exact)
- **`Start-Qwen4-SM75-Turbo.cmd`** — **Curated `--turbo` v8** (`Q4K` Dense/HC/LM + Core-152k + Scaled FP16 GDN + Top-7 MoE, `--max-ctx 8192`)
- **`Start-Qwen4-SM75-Crazy.cmd`** — **Zenith `--crazy` v8** (`H_32` FWHT + 15% `IQ3_S` / 85% `IQ2_S` mid-32 + 8 protected 4-bit edge layers + `--kv-q8` + `--prefix-cache-mb 2048` + `--max-ctx 65536`; scales up to `262144` with `--kv-q8` or `524288` with `--kv-q4`; pass `--cache cache` for `~17 s` warm startup!)
- **`Start-Qwen4-SM75-W4A8.cmd`** — Legacy `--w4a8` launcher

### CLI Usage
```cmd
:: 100% Lossless v8 (bit-exact UD-IQ4_XS)
qwen4-sm75.exe --draft hybrid --max-tokens 256 --prompt-ids "248045,846,198,..."

:: Crazy v9 Flatline (262K Q8_0 + 68-SM Radix Quest Sparse: 162 t/s Bare / 249-316 t/s Hybrid @ 48K-261K!)
qwen4-sm75.exe --crazy --kv-q8 --qsa-sparse 101 --cache cache --max-ctx 262144 --draft hybrid --max-tokens 512 --prompt-ids "..."

:: Crazy v9 Exact Dense Q8_0 (262K, 100.4 t/s Bare @ 204K, 88.4 / 162.6 t/s @ 261K, 0 sparse approx)
qwen4-sm75.exe --crazy --kv-q8 --cache cache --max-ctx 262144 --draft hybrid --max-tokens 512 --prompt-ids "..."

:: Track I Lossless v9 262K (0 weight loss, diff_vs_gpu=0, 60-85 t/s Bare / 107-133 t/s Hybrid @ 4K-261K!)
qwen4-sm75.exe --kv-q8 --max-ctx 262144 --cold-exp-ram 18 --full-draft-head --cache cache --draft hybrid --max-tokens 512 --prompt-ids "..."

:: 512K Extreme Context on RTX 2080 Ti 22GB (--kv-q4, verified 357K filled w/ 4.0 GiB still free!)
qwen4-sm75.exe --crazy --kv-q4 --cache cache --max-ctx 524288 --draft hybrid --max-tokens 512 --prompt-ids "..."

:: Stochastic Sampling + Exact Lossless Speculative Rejection Sampling
qwen4-sm75.exe --crazy --kv-q8 --temp 0.7 --top-p 0.9 --min-p 0.05 --seed 42 --draft hybrid --max-tokens 256 --prompt-ids "..."

:: Exact Full-248,320-Vocab Perplexity Evaluation
qwen4-sm75.exe --crazy --eval-ppl bench\ppl_corpus_v8.csv

:: Legacy v7 / v6 Presets & Custom FWHT / Hot-Fraction Controls
qwen4-sm75.exe --crazy-v7 --kv-q8 --draft hybrid --max-tokens 256
qwen4-sm75.exe --crazy --hot-frac 0.30 --moe-fwht --draft hybrid --max-tokens 256

:: Verify 100% internal bit-exact parity (none == dflash2/hybrid)
qwen4-sm75.exe --crazy --kv-q8 --cache cache --draft hybrid --parity-check --max-tokens 128

:: Rebuild from source (MSVC BuildTools + Portable CUDA 12.4)
build.cmd
```

---

## Directory Layout

- `src/gguf.hpp`, `src/gguf.cpp` — GGUF v3 reader & GGML dequantization reference
- `src/sm75_types.hpp`, `src/repack.cpp` — Multi-threaded SM75 16×32 tile repacker with offline `H_32` FWHT (`fwht32_inplace`) + Hessian-weighted `imatrix` `IQ3_S` / `IQ2_S` (`2.3125 bpw`)
- `src/sm75_gemm.cuh`, `src/sm75_gemm.cu` — Online 5-insn warp `H_32` FWHT in HC/MoE kernels, `NW=8` `PREFILL_T=256` TC GEMM, 16-token loop-tiled MoE prefill, zero-SMEM `PRMT` `IQ4_XS`/`IQ3_S`/`IQ2_S` decoders, 68-SM PTX acquire-release Mega-HC, Core-152k LM Head + Tree-Walk Argmax
- `src/qwen4_ops.cuh`, `src/qwen4_ops.cu` — Single-pass Fixed-64-Grid `HMMA.1688.F32` + FP32-tail QSA verify (`0` spills), pinned-Q `HMMA.1688.F32` QSA prefill, 8-cb `T=256` GDN prefill with exact per-token scaled FP16 parity, `k_eval_nll_rows` exact full-vocab PPL kernel, and zero-spill `k_logits_top128_stats` GPU Top-128 + `Z` + per-row `rep_penalty` extractor
- `src/ple_ram.hpp`, `src/ple_ram.cpp` — 100% RAM-resident 10.73 GiB PLE table (`gather_tree`) & 333 MiB embedding gatherer
- `src/dflash2_sm75.hpp`, `src/dflash2_sm75.cu` — Sub-1.02 ms Graph-GPU SM75 INT8 TC DFlash2 drafter with `Df2RingSnapshot` epoch-remapping save/restore and `d_sel_sc_` bigram-conditioned score export for lossless stochastic rejection sampling
- `src/suffix_cursor.hpp` — Zero-latency CPU suffix-match + sticky edit-cursor + `draft_from_tail` grafting drafter
- `src/engine.hpp`, `src/engine.cu` — Full 40-layer engine with `PREFILL_T=256` double-buffered CUDA Graph prefill, `.sm75cache` v2 (`fwht_flags`), `eval_ppl`, `EngineStateSnapshot` save/restore, and lazy stochastic CUDA Graphs + `commit_stochastic`
- `src/main.cpp` — CLI, persistent `--serve` worker (`GEN`, `SAMPLE`, `CLEAR_CACHE`), `<think>`-boundary Host-RAM `PrefixCache` LRU, calibrated Wide-Tree + Mid-Chain Pivot optimizer, and exact Leviathan/Chen rejection sampler
- `qwen4_v7.imat` — Pre-calibrated 560 KiB multi-domain Hessian & routing-mass importance matrix (`6,167` tokens)
- `server.py` — OpenAI-compatible HTTP/SSE server (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`) with full sampling params & automatic multi-turn Prefix Cache
- `bench/` — Calibration, PPL corpus, & full benchmark suites (`ppl_corpus_v8.csv`, `bench_v8.py`, `results_v8.json`, plus historical `results_v7.json`..`results_lossless_v2.json`)
