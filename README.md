# `qwen4-sm75` — V20 Omni-Silicon: First-Principles Full-Architecture CUDA Engine for Qwen4-35B-A3B

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v20.2--omni--agent-blue.svg)](https://github.com/W1nge/qwen4-sm75/releases)
[![CUDA Multi-Arch](https://img.shields.io/badge/CUDA-Turing%20SM75%20%7C%20Ampere%20SM80%2F86%20%7C%20Ada%20SM89%20%7C%20Hopper%2FBlackwell-cyan.svg)](#12-gb80-gb-全显卡自动适配与实测成绩单)
[![Zero DLL Deps](https://img.shields.io/badge/Windows-Zero%20CUDA%20Toolkit%20Required-brightgreen.svg)](#小白-3-步极速上手零门槛开箱)

一套从硅片物理极限从零编写的独立 C++/CUDA 推理引擎，专为 **Qwen4-35B-A3B MoE**（`40` 层：`30` GDN + `10` QSA，`HC=4`，`256` 专家，`248,320` 词表，`10.73 GiB` PLE + `DFlash2` 投机草稿模型）打造。

**V20.2 ("Project Omni-Agent") 全面覆盖 NVIDIA Turing / Ampere / Ada / Hopper / Blackwell 全架构（RTX 20 / 30 / 40 / 50 系 & A100 / PG199），支持 12 GB ~ 80 GB 显存零参数开箱即用，原生直连 Claude Code 与 OpenAI Agent 生态**：
- **Windows 便携包零依赖**：静态链接全部 CUDA Runtime 与 CRT（仅依赖 `KERNEL32.dll` + `nvcuda.dll`），**无需安装 CUDA Toolkit、cuBLAS 或 Visual Studio**，有 NVIDIA 驱动即可双击运行；
- **Claude Code 原生直连 & 双协议 Agent 栈**：内置 **1:1 对齐 GGUF 官方 Qwen4 模板 + 防控制符注入分词**、原生 `<tool_call>` Schema 感知解析器、**原生 Anthropic `/v1/messages` (+ `/count_tokens`)** 与完整 **OpenAI `/v1/chat/completions` Tool Calling**，无需任何第三方反代中转；
- **全场景真·Prefix Cache（含 22 GB Tiered KV 262K）**：支持 Host-RAM 0-diff 分层 KV + Quest Dual-32t 包络快照恢复（5K+ 跨页热预填提速 **60×**，多轮 Agent 工具调用命中率 **95%–99.9%**）；
- **内置 Web 监视台 + 零门槛首次配置向导**：首次启动自动检测本机显卡并推荐档位，支持**国内镜像 (`hf-mirror.com`) / HuggingFace 断点续传一键下载**、自动打包 DFlash2 加速模型、实时吞吐示波器、流式对话测试；
- **严苛零妥协门禁**：**4 架构 Fatbin + CUDA 12.4 / 13.0 全量 `0` 寄存器溢出 & `0` 局部栈帧**、双模全 40 层核自测 **`100% ALL PASS`**、**`0` Diff Bit-Exact 投机 & 随机采样校验**、262K 满窗 `100%` 长文召回。

---

## 小白 3 步极速上手（零门槛开箱）

### Windows 用户（RTX 20 / 30 / 40 / 50 系，12 GB–32 GB，免装 CUDA / VS）
1. 前往 [GitHub Releases](https://github.com/W1nge/qwen4-sm75/releases) 下载 **`qwen4-omni-v20-windows-x64.zip`** 并解压到任意英文路径（例如 `D:\qwen4\`）。
2. 双击 **`Start-Qwen4.cmd`**（自动探测 Python 并补齐 `tokenizers` / `numpy`，自动弹出浏览器进入 Web 监视台）。
3. 在浏览器顶部的**「首次模型配置向导」**中：
   - **没有本地权重**：选 `国内镜像 (hf-mirror.com)`，确认保存盘有 `>= 34 GiB` 空余空间，点**「一键下载模型并自动启动」**（支持暂停与断点续传，下完自动打包 DFlash2 并启动引擎）；
   - **已有本地 GGUF**：展开「已有本地权重？」填入 `*-00001-of-00002.gguf`（自动识别同目录 `00002` PLE 分片）和可选 `.pack` 路径，点**「保存并启动引擎」**即可开聊！

### Linux / 云端服务器用户（A100 / RTX 3090 / 4090 / PG199）
```bash
# 1. 下载 Release 源码包（或 git clone https://github.com/W1nge/qwen4-sm75.git）
tar -xzf qwen4-omni-v20-linux-src.tar.gz && cd qwen4-omni-v20-linux-src

# 2. 一行启动（自动检测本机 sm_75/80/86/89/90/120 原生零溢出编译 + 启动 Web 监视台 & OpenAI API）
./start.sh

# 也可无桌面命令行一键拉取官方权重并启动（国内自动走 hf-mirror，海外加 --mirror huggingface）：
./start.sh --download-models --mirror huggingface
```
无桌面云端服务器可通过 SSH 端口转发在本机浏览器打开 Web 监视台：`ssh -L 8080:127.0.0.1:8080 <user>@<host>`，访问 `http://127.0.0.1:8080/`。

### 接入 Claude Code（零中转原生 Anthropic API 直连）
`server.py` 原生实现了 Anthropic `/v1/messages` 与 `/v1/messages/count_tokens` 端点、Qwen4 官方 `<tool_call>` 工具调用解析、思考块 `signature` 回传与自动采样护栏（客户端省略 `top_p`/`top_k` 时自动补全官方 `0.95 / 20`）。**无需任何中转代理**，直接运行：
```powershell
# Windows PowerShell
$env:ANTHROPIC_BASE_URL="http://127.0.0.1:8080"
$env:ANTHROPIC_AUTH_TOKEN="sk-local"
$env:ANTHROPIC_MODEL="qwen4-35b-a3b-sm75"
claude
```
```bash
# Linux / macOS Bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8080"
export ANTHROPIC_AUTH_TOKEN="sk-local"
export ANTHROPIC_MODEL="qwen4-35b-a3b-sm75"
claude
```

### 接入第三方客户端（OpenAI Compatible API）
| 配置项 | 值 |
|---|---|
| **Base URL** | `http://127.0.0.1:8080/v1` |
| **API Key** | `sk-local`（任意非空字符串） |
| **Model ID** | `qwen4-35b-a3b-sm75` |
| **支持特性** | SSE 流式输出、`<think>` 独立 `reasoning_content`、原生 `tools` / `tool_calls`、全场景 Host-RAM 前缀缓存（含 22 GB Tiered KV 262K、`prompt_tokens_details.cached_tokens`）、完整采样参数与官方 `xhigh / high / low / off` 推理强度 |
| **已验证客户端** | Claude Code (原生直连) · Cherry Studio · OpenWebUI · Cursor · Cline · OpenCode · Python `openai` SDK |

---

## 12 GB–80 GB 全显卡自动适配与实测成绩单

V20 **Auto-VRAM Planner** 在启动时自动探测本机显存、宿主内存、CPU AVX-VNNI 指令集与真实 SASS 架构，零参数自动匹配最优方案（显式 CLI 参数始终优先）：

| 显卡档位（代表型号） | Auto-VRAM 档位 | 自动策略（零参数） | 实测显存占用 | Bare `T=1` | **Hybrid + DFlash2** | 预填吞吐 (`PF`) | 校验门禁 |
|---|---|---|---:|---:|---:|---:|:---:|
| **A100-SXM4 40G / 80G** (`sm_80`, 108 SM, **真卡实测**) | `32GB+-FullGPU` (`PTX=SM80-WideMMA`) | **100% GPU Lossless** + 262K Q8_0 KV (`0 PCIe DMA`) | `21.6 GiB` (余 `17.9 GiB`) | **`171.8 t/s`** (`5.50 ms` Graph) | **`765.1 tok/s`**\* (结构化 `acc=8.79`；4 域推算 `340–550 t/s`) | **`8,043.5 t/s`** (`PF200K T2 6,884 t/s`) | **`0 Spill/Stack`, `256/256 0 diff`** |
| **A100-SXM4 40G Crazy** (`--crazy`, **真卡实测**) | `32GB+-FullGPU` (`PTX=SM80-WideMMA`) | `H_32` FWHT + MixIQ3/IQ2 + 262K GPU KV | `16.8 GiB` (余 `22.7 GiB`) | **`190.7 t/s`** (`4.96 ms` Graph) | **`727.1 tok/s`**\* (结构化 `acc=6.38`；4 域推算 `380–580 t/s`) | **`8,676.8 t/s`** (`PF200K T2 7,358 t/s`) | **`0 Spill/Stack`, `256/256 0 diff`** |
| **RTX 3090 / 4090 24G** (`sm_86 / sm_89`) | `24GB-FullGPU` (`WideMMA` + `136-CTA`) | **100% GPU Lossless** + 262K Q8_0 KV | `~21.6 GiB` | 预计 `145–190 t/s` | 预计 `350–600+ tok/s` | 预计 `6,500–9,000 t/s` | 4-Arch Fatbin `0 Spill/Stack` |
| **RTX 2080 Ti 22G** (`sm_75`, 68 SM, **真卡实测**) | `22GB-Golden` (`PTX=SM75-Turing`) | **Lossless (`cold_ram=0%`)** + 262K 分层零气泡 KV | `21.7 GiB` | **`138.7 t/s`** (`7.11 ms` Graph) | **`275.3 t/s` 短文 / `334.7 t/s` 101K** | **`5,345.7 t/s`** (`261K T2 65.6 s`) | **`0 Spill/Stack`, `40/40 0 diff`, PPL `2.904783`** |
| **RTX 2080 Ti 22G Crazy** (`--crazy`, **真卡实测**) | `22GB-Golden` (`PTX=SM75-Turing`) | `H_32` FWHT + MixIQ3/IQ2 + 262K 100% GPU KV | `18.4 GiB` (余 `3.6 GiB`) | **`180.8 t/s`** (`5.12 ms` Graph) | **`382.0 t/s` 短文 / `532.8 t/s` 101K / `463.0 t/s` 260.8K** | **`5,982.3 t/s`** (`260.8K T2 55.0 s`) | **`0 Spill/Stack`, `40/40 0 diff`, PPL `3.185071`** |
| **16 GB 显卡** (4080 / 5070 Ti / 5080 / 4060 Ti 16G, **虚拟显存实测**) | `16GB-HybridCold` | **100% Lossless** + `cold_ram=32%` (仅 `5.11%` 路由质量) CPU AVX-VNNI + 64K Q8_0 KV | **`13.42 GiB`** (`+0.40G` DF2) | **`93.9–104.8 t/s`** | **`226.9–228.2 tok/s`** (`acc=3.43–3.94`) | 热缓存 `49–85 ms` | **`128/128 0 diff`, 0 OOM** |
| **12 GB 显卡** (3060 / 4070 / 3080 Ti 12G, **虚拟显存实测**) | `12GB-Adaptive` | AVX-VNNI (`>=24G` RAM) 自动 **Lossless** + `cold_ram=56%` + `ple=mmap` + **共享 248K Q6_K 草稿词表**；旧 CPU / 16G RAM 自动回落 `IQ3S-Adaptive` | **`9.41 GiB`** (`+0.23G` DF2) | **`56.3–66.8 t/s`** (`IQ3S 44.3`) | **`140.4–147.2 tok/s`** (`IQ3S 81.9`) | `DF2 0.45 s` 加载 | **`64/64 0 diff`, 0 OOM** |

> **实测透明度说明**：A100 成绩采自真实 `NVIDIA A100-SXM4-40GB`（Colab Pro, CUDA 13.0, `sm_80` 原生编译, `PTX=SM80-WideMMA`）；\*注：表中 `765.1 / 727.1 tok/s` 为内置结构化 `--parity-check` 提示词（`Count from 1 to 20.`，`avg_acc=8.79 / 6.38`）实测峰值，结合同卡实测 CUDA Graph 耗时（Lossless `T1=5.50 / T4=7.28 / T8=8.74 ms`，`Draft=1.04 ms`），在常规 4 域开放对话（`avg_acc≈2.8–4.5`）下的预期吞吐约为 **`340–550 tok/s`**。RTX 2080 Ti 成绩采自本地 40-Run 262K 完整验收套件；12 GB / 16 GB 成绩通过 `--vram-cap-gb 12 / 16` 在 RTX 2080 Ti + Intel Raptor Lake 20C/28T 上实测验证，所有测试均要求 `diffs = 0`（100% Bit-Exact）。

---

## 十一代硅片演进总览（`V10 → V19 Zenith → V20 Omni-Silicon`）

| 指标（单卡 RTX 2080 Ti 22GB / A100-40G） | V10 | V13 | V16 | V18 Solaris | V19 Zenith | **V20 Omni-Silicon (`sm_75` / `sm_80`)** |
|---|---:|---:|---:|---:|---:|---:|
| Lossless 7.2K 精确 PPL (`248K` 词表) | `2.912288` | `2.910629` | `2.908933` | `2.908933` | **`2.904783`** | **`2.904783` (`0-ULP` 锁定)** |
| Crazy 7.2K 精确 PPL (`248K` 词表) | `3.212593` | `3.202009` | `3.185071` | `3.185071` | **`3.185071`** | **`3.185071` (`0-ULP` 锁定)** |
| Crazy `PF816 / PF1296` Wall 预填 | — | — | `5,342` (Stage) | `5,796.5` | `5,899.8` | **`5,982.3` (`sm_75`) / `8,676.8 t/s` (`A100 sm_80`)** |
| Lossless `PF816 / PF1296` Wall 预填 | — | — | — | `5,190` | `5,218.1` | **`5,345.7` (`sm_75`) / `8,043.5 t/s` (`A100 sm_80`)** |
| Crazy `260.8K` 满窗 Track II 预填 | — | — | `63.5 s` | `57.1 s` | **`55.0 s`** (`4,750 t/s`) | **`55.0 s` (`sm_75`) / `7,358 t/s` (`A100 200K`)** |
| Crazy `101.3K` / `260.8K` 解码 `HYB` | `281.3` / — | `378.6` / `318.1` | `504.5` / `413.8` | `522.5` / `443.3` | **`532.8`** / `460.1` | **`532.8` / `463.0 t/s` (`sm_75`) · `727.1 t/s` (`A100`)** |
| Lossless `262K` 解码 `HYB` | — | — | — | `265.4` | **`279.4`** (`334.7 @ 101K`) | **`275.3` 短文 (`sm_75`) · `765.1 t/s` (`A100 262K`)** |

---

## 核心微架构技术栈

1. **全架构双轨 Tensor Core 抽象层（`src/arch_mma.cuh`, `src/sm75_gemm.cu`）**
   - `sm_80+`（Ampere / Ada / Hopper / Blackwell）发射单条原生 **`mma.sync.aligned.m16n8k32.s8`** 与 **`m16n8k16.f16`**（指令数减半）+ 4 个核心预填核启用 **`cp.async.cg.shared.global`** 16B L2→SMEM 旁路异步双缓冲；
   - `sm_75`（Turing）零开销保持原生 `m16n8k16 / m16n8k8` + `0-ULP` `128×24` `nt`-split Wide-M `HC_down` + `Q8_SB256` 超级块融合激活 + 在线 5 指令 `H_32` Walsh-Hadamard 旋转（`--moe-fwht`）；
   - 跨 CUDA 12.4 与 CUDA 13.0 全量保持 `0` 寄存器溢出与 `0` 局部栈帧。

2. **通用 SM 波次调度器（覆盖 `28..170` SMs：`src/sm75_gemm.cu`, `src/qwen4_ops.cu`, `src/dflash2_sm75.cu`）**
   - 统一原子门控 `sm75_use_hc136_tier()`（`>= 76` SMs + 运行期占用率校验）在 `68 ↔ 136 CTA` 间同步切换 `Mega-HC / HC_down / Router`，保证 `T=1..16` `0-ULP` 比特一致；
   - GDN Chunkwise WY 模板化 `CB_PER_HEAD = 2 / 4`（`>= 96` SMs 自动 128-CTA 填满 A100 / 4090 / 5090）；QSA 覆盖 `34/41/54/64/68/82/108/128` 全波次；DFlash2 动态网格 `clamp(sm*4, 112, 680)`。

3. **Auto-VRAM Planner + 无锁异构 CPU AVX-VNNI 协同（`src/vram_planner.hpp`, `src/cpu_moe.cpp`, `src/tiered_kv.cpp`）**
   - 通过 `cudaFuncGetAttributes` 真实探测运行期 SASS vs PTX-JIT 路径，自动规划 12 GB–80 GB 显存预算、冷专家卸载比例（全局 imatrix 分配上限 `75%`）、可用内存 `ple=mmap` 防抖动守卫与 12 GB 共享 248K Q6_K 草稿词表；
   - `CpuColdMoeEngine` 采用 **64-bit 单字原子无锁 Opt-In 闸门 (`pf_e_gate_`)** + Dekker `seq_cst` 唤醒协议，即使宿主机后台满载也绝不触发 Windows 调度停顿。

4. **亚毫秒级 DFlash2 宽树投机解码 + 262K 零同步 Quest 稀疏（`src/dflash2_sm75.cu`, `src/suffix_cursor.hpp`, `src/main.cpp`）**
   - `~1.0 ms` CUDA-Graph INT8 Tensor Core DFlash2 草稿模型 + 零延迟 CPU 后缀游标 + 4 槽中链枢轴竞争 + Leviathan/Chen 精确无损随机投机拒绝采样 + `<think>` 感知 Host-RAM 多轮前缀缓存。

---

## 开发者源码编译与验证指令

### Windows（MSVC BuildTools + CUDA Toolkit 12.4+）
`scripts/build_fast.ps1` 与 `build.cmd` 自动通过 `CUDA_PATH` / `PATH` / `vswhere.exe` 探测编译器，零硬编码路径：
```powershell
# 1. 编译单架构原生零溢出二进制（例如 RTX 2080 Ti sm_75 / RTX 3090 sm_86 / RTX 4090 sm_89）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build_fast.ps1 -Arch sm_75 -Out qwen4-sm75.exe

# 2. 编译 4 架构通用零依赖 Fatbin（sm_75,80,86,89 + compute_89 PTX；CUDA 12.8+ 自动含 sm_90,120）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build_fast.ps1 -Clean -Fat -Out qwen4-omni-fat.exe

# 3. 打包公开发行 ZIP + Linux 源码 TAR.GZ + SHA256SUMS.txt（内置零泄露/零 CRLF/零多余 DLL 硬门禁）
python scripts\package_release.py --tokenizer <path\to\tokenizer.json>
```

### Linux（GCC + CUDA Toolkit 12.4+ / 13.0+）
```bash
# 自动探测本机 GPU 架构并执行 0-Spill / 0-Stack 硬门禁编译
make ARCH=auto           # 或: make ARCH=fat / make ARCH=sm_80 / make ARCH=sm_86 / make ARCH=sm_89

# 运行全 40 层 0-ULP 内核自测与 262K Bit-Exact 验收
./start.sh --gguf /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --selftest
./start.sh --gguf /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --draft-pack /path/to/dflash2.pack --bench

# 本地虚拟显存测试（模拟 12 GB / 16 GB 显卡）
./qwen4-sm75 --vram-cap-gb 12 --gguf /path/to/model-00001-of-00002.gguf --parity-check
./qwen4-sm75 --vram-cap-gb 16 --gguf /path/to/model-00001-of-00002.gguf --parity-check
```

---

## 目录结构

| 路径 | 说明 |
|---|---|
| `Start-Qwen4.cmd` / `start.sh` | Windows 双击统一入口 / Linux 全架构一键编译与启动脚本 |
| `server.py` · `web/console.html` | OpenAI 兼容 HTTP/SSE 服务、实时遥测监视台、首次模型配置向导与断点续传下载器 |
| `src/arch_mma.cuh` | Turing / Ampere / Ada / Hopper+ 双轨宽 MMA 与 `cp.async.cg` 抽象层 |
| `src/vram_planner.hpp` | V20 Auto-VRAM Planner（12 GB–80 GB 6 档规划、真实 SASS 探测、AVX-VNNI 与内存守卫） |
| `src/sm75_gemm.cu` · `src/qwen4_ops.cu` | 全架构 IMMA/HMMA GEMM、GDN WY、QSA Verify/Prefill、Quest Radix Top-K、0-Spill 算子库 |
| `src/dflash2_sm75.cu` · `src/suffix_cursor.hpp` | 亚毫秒级 DFlash2 投机草稿模型与 CPU 后缀游标 |
| `src/engine.cu` · `src/tiered_kv.cpp` · `src/cpu_moe.cpp` | 40 层执行编排、CUDA Graph、262K 分层零气泡 KV、无锁 `pf_e_gate_` AVX-VNNI 冷专家协同 |
| `src/repack.cpp` · `src/ple_ram.cpp` · `src/gguf.cpp` · `src/main.cpp` | GGUF v3 解析、离线 FWHT/imatrix 重排、PLE 内存常驻表、CLI 与 `--serve` 工作进程 |
| `scripts/` | `build_fast.ps1`、`build_linux.sh`、`package_release.py`、`dflash2_pack.py`、`check_build.ps1` |
| `qwen4_v10.imat` | 预校准多域 Hessian & 路由质量重要性矩阵（已内置，`560 KiB`） |
| `bench/` | V4 → V19 完整基准脚本、6 域 PPL 语料与原始 JSON 实测档案 |

---

## License

This project is released under the **MIT License** — see [`LICENSE`](LICENSE) for full details.
