# Qwen4-35B-A3B CUDA Engine — A100 / PG199 Edition (100% Lossless `UD-IQ4_XS`)

零外部推理框架、从第一性原理手写的 C++/CUDA Qwen4-35B-A3B 推理引擎（Ampere `sm_80` + Turing `sm_75` 双架构 **`0` register spill / `0` stack frame**），内置 OpenAI 兼容流式 API 与实时 Web 监视台。

- **零转换直读标准 Unsloth 2-shard GGUF**（`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` + 自动识别 `00002-of-00002.gguf` PLE 分片），`128/128` bit-exact。
- **100% 权重无损**（`UD-IQ4_XS` 原权），`10.73 GiB` PLE 全常驻主机内存（`0 GiB` 显存占用）。
- **100% HBM2e 驻留 262K Q8_0 KV**（仅 `2.66 GiB`，PG199 32GB / A100 40GB+ 全显存运行，零 PCIe DMA 搬运）。
- **108-SM Ampere 波次对齐**：自动探测 GPU SM 数，A100 / PG199 上自动启用 `prefill_chunk=1296` 整数波次与全路径 CUDA Graph。
- **开箱即用 Web 监视台**：启动即提供实时吞吐波形、DFlash2 接受率、Draft/Verify 耗时拆解、显存/功耗/温度遥测、全上下文流式对话测试（支持 `<think>` 与完整采样参数）以及 OpenAI API 接入代码。

---

## A100-SXM4-40GB 实测成绩（100% Lossless `UD-IQ4_XS`）

| 场景 | Bare T=1 裸跑 | Hybrid (DFlash2 + Cursor) | Prefill 吞吐 (`T=1296`) | 校验 |
|---|---:|---:|---:|---|
| 短文本 4 域均值 (`en / zh / py / json`) | `180.4 tok/s`（峰 `182.7`） | **`377.7 tok/s`**（峰 **`501.2`**） | `7,808 tok/s` (`pos=0`) | `diffs=0` |
| `16K` 上下文 | `173.0 tok/s` | **`391.3 tok/s`** | `6,718 tok/s` (`2.4 s`) | `diffs=0` |
| `64K` 上下文 | `168.9 tok/s` | **`344.2 tok/s`** | `5,492 tok/s` (`11.9 s`) | `diffs=0` |
| `128K` 上下文 | `164.2 tok/s` | **`384.0 tok/s`** | `4,382 tok/s` | `diffs=0` |
| `260K` 满窗上下文 | `164.2 tok/s` | **`376.8 tok/s`** | `3,131 tok/s` (`83.1 s`) | `diffs=0` |

### PG199 32GB / A100 40GB 显存预算（262K 满窗无损）

| 组件 | 位置 | 占用 |
|---|---|---:|
| 重排后 `UD-IQ4_XS` 权重（100% 无损） | GPU HBM2e | `18.49 GiB` |
| 262K Q8_0 KV Cache（10 层 QSA） | GPU HBM2e | `2.66 GiB` |
| DFlash2 草稿模型（Core-152K Q4K Head） | GPU HBM2e | `0.41 GiB` |
| CUDA Graph 与临时缓冲 | GPU HBM2e | `~0.55 GiB` |
| **GPU 显存总计** | **HBM2e** | **`~22.1 GiB`（32GB 卡余 `~9.9 GiB`）** |
| PLE 词嵌入表（40 层） | Host RAM | `10.73 GiB`（不占显存） |

---

## 快速上手（3 分钟启动）

### 1. 环境准备

- Linux x86_64 + CUDA Toolkit（`nvcc` >= 11.8，推荐 12.x）+ NVIDIA 驱动
- Python >= 3.9，安装最小依赖：

```bash
pip install -r requirements.txt
```

> 仓库已自带 `models/tokenizer.json`（Qwen4 分词器），无需额外寻找分词文件。

### 2. 准备模型权重

1. **主模型（必需）**：Unsloth 标准 2-shard `UD-IQ4_XS` GGUF（需两个分片位于同一目录）：
   - `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
   - `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`
2. **DFlash2 草稿模型（强烈推荐，直接兼容 Strata 的 `DF2P` `.pack` 文件）**：
   - 如已有 Strata 的 `qwen4-dflash2-q4-selector.pack`，直接通过 `--draft-pack` 传入即可。
   - 如只有 HuggingFace 的 `model.safetensors` + `config.json`，用内置纯 NumPy 工具 5 秒打包：
     ```bash
     python3 scripts/dflash2_pack.py /path/to/model.safetensors /path/to/config.json \
         models/qwen4-dflash2-q4-selector.pack --q4_0 --q4_0-selector
     ```

### 3. 一键编译并启动引擎 + Web 监视台

```bash
chmod +x start_a100.sh scripts/build_linux.sh

./start_a100.sh \
  --gguf /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --draft-pack /path/to/qwen4-dflash2-q4-selector.pack
```

首次运行会自动调用 `scripts/build_linux.sh auto` 并行编译（自动识别 `sm_80` 并输出 `NONZERO_SPILLS=0 | NONZERO_STACKS=0`），并把重排权重缓存至 `./.cache_a100`（首次冷加载 ~20s，后续热启动仅 ~4s）。

启动后：
- **Web 监视台 & 流式对话测试**：`http://127.0.0.1:8080/`
- **OpenAI 兼容 API**：`http://127.0.0.1:8080/v1/chat/completions`（`model="qwen4-35b-a3b-sm75"`）
- **远程无桌面服务器**：在本地执行端口转发即可在本地浏览器打开监视台：
  ```bash
  ssh -L 8080:127.0.0.1:8080 <user>@<your-a100-host>
  ```

> 也可以把 GGUF 两个分片和 `.pack` 直接放入 `models/` 目录，然后无参运行 `./start_a100.sh` 自动识别。

---

## 常用预设与校验命令

```bash
# 1. 100% Exact Dense Q8_0 注意力（关闭 Quest 稀疏，完全无近似）
./start_a100.sh --gguf "$GGUF" --draft-pack "$PACK" --dense-kv

# 2. 512K 超长上下文模式（Q4_0 KV，32GB PG199 依然全显存驻留）
./start_a100.sh --gguf "$GGUF" --draft-pack "$PACK" --ctx-512k

# 3. 无 DFlash2 草稿包时，直接裸跑 / Suffix Cursor
./start_a100.sh --gguf "$GGUF" --no-dflash2

# 4. 全部 CUDA 内核 0-ULP 精度自检（验证 A100/PG199 环境零异常）
./start_a100.sh --gguf "$GGUF" --selftest

# 5. 一键跑 256-token 100% Bit-Exact 校验 (diffs=0) + 逐层 CUDA Graph Profiling
./start_a100.sh --gguf "$GGUF" --draft-pack "$PACK" --bench

# 6. 零显存快速预览监视台界面
./start_a100.sh --ui-demo --port 8080
```

### 手动编译选项

```bash
make                  # 自动探测当前 GPU 架构（A100/PG199 自动为 sm_80）
make ARCH=sm_80       # 显式指定 Ampere sm_80
make ARCH=fat         # 多架构合并包（sm_75 + sm_80 + sm_86 + sm_89）
```
