"""
v7 Pillar 5 Self-Calibrated imatrix Generator for qwen4-sm75.
Collects lossless Hessian diagonals (h_gu[40][2048], h_dn[40][512]) and
per-expert routed weight mass (exp_wsum[40][256]) across ~3,500 curated
multi-domain tokens (Python, C++/CUDA, JS/HTML/CSS, Math, Systems, Chinese,
and Long-Context reasoning) in ~30 seconds via Pillar 1 T=128 TC Prefill.
"""
import argparse
import pathlib
import subprocess
import tempfile
import time
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXE = ROOT / "qwen4-sm75.exe"
TOK_PATH = pathlib.Path(r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase2-compact\chat-baseline\tokenizer\tokenizer.json")
DEFAULT_OUT = ROOT / "qwen4_v7.imat"

SAMPLES = [
    # 1. Python data structures, algorithms, typing, and unit testing
    """<|im_start|>system
You are an expert software engineer.<|im_end|>
<|im_start|>user
Implement a thread-safe weighted token bucket rate limiter and a radix tree router in Python with clean typing and edge-case handling.<|im_end|>
<|im_start|>assistant
<think>
Let's design both components cleanly with O(1) amortized updates and deterministic monotonic timestamps.
</think>

```python
from __future__ import annotations
from dataclasses import dataclass, field
import threading
import time
from typing import Dict, Generic, Optional, Tuple, TypeVar

T = TypeVar("T")

class TokenBucket:
    def __init__(self, rate_per_sec: float, burst: float, clock=time.monotonic) -> None:
        if rate_per_sec <= 0.0 or burst <= 0.0:
            raise ValueError("rate_per_sec and burst must be positive")
        self._rate = float(rate_per_sec)
        self._burst = float(burst)
        self._tokens = float(burst)
        self._clock = clock
        self._last = float(clock())
        self._lock = threading.Lock()

    def _refill(self, now: float) -> None:
        dt = max(0.0, now - self._last)
        if dt > 0.0:
            self._tokens = min(self._burst, self._tokens + dt * self._rate)
            self._last = now

    def allow(self, cost: float = 1.0) -> Tuple[bool, float]:
        if cost < 0.0:
            raise ValueError("cost cannot be negative")
        with self._lock:
            now = float(self._clock())
            self._refill(now)
            if self._tokens >= cost:
                self._tokens -= cost
                return True, 0.0
            wait_s = (cost - self._tokens) / self._rate
            return False, wait_s

@dataclass
class _Node(Generic[T]):
    prefix: str = ""
    value: Optional[T] = None
    children: Dict[str, "_Node[T]"] = field(default_factory=dict)

class RadixRouter(Generic[T]):
    def __init__(self) -> None:
        self._root: _Node[T] = _Node()

    def insert(self, path: str, value: T) -> None:
        node = self._root
        rem = path
        while rem:
            key = rem[0]
            child = node.children.get(key)
            if child is None:
                node.children[key] = _Node(prefix=rem, value=value)
                return
            i = 0
            lim = min(len(rem), len(child.prefix))
            while i < lim and rem[i] == child.prefix[i]:
                i += 1
            if i < len(child.prefix):
                split = _Node(prefix=child.prefix[i:], value=child.value, children=child.children)
                child.prefix = child.prefix[:i]
                child.value = None
                child.children = {split.prefix[0]: split}
            rem = rem[i:]
            node = child
        node.value = value

    def lookup(self, path: str) -> Optional[T]:
        node = self._root
        rem = path
        while rem:
            child = node.children.get(rem[0])
            if child is None or not rem.startswith(child.prefix):
                return None
            rem = rem[len(child.prefix):]
            node = child
        return node.value
```
<|im_end|>""",

    # 2. C++17 & CUDA GPU systems programming (coalescing, warp reductions, lock-free barriers)
    """<|im_start|>system
You are a GPU kernel architect.<|im_end|>
<|im_start|>user
Explain memory coalescing, warp shuffle reductions, and PTX acquire-release semantics in CUDA for Turing SM75 GPUs, with complete kernel code.<|im_end|>
<|im_start|>assistant
<think>
Cover 128-byte L2 cache sectors, __shfl_xor_sync butterfly sums, and PTX 6.0+ fence.acq_rel.gpu + ld.acquire.gpu + st.release.gpu.
</think>

On NVIDIA Turing (SM75), global memory transactions are serviced in 32-byte sectors grouped into 128-byte L1/L2 cache lines. When 32 threads in a warp load contiguous 4-byte words (`float` or `uint32_t`), the memory controller merges all 32 accesses into a single 128-byte transaction, maximizing effective GDDR6 bandwidth.

```cpp
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void grid_sync_acq_rel(int32_t* arrived, int32_t* gen, int n_blocks) {
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t g = 0;
        asm volatile("ld.acquire.gpu.s32 %0, [%1];\n" : "=r"(g) : "l"(gen) : "memory");
        int32_t prev = 0;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(prev) : "l"(arrived) : "memory");
        if (prev == n_blocks - 1) {
            *arrived = 0;
            asm volatile("st.release.gpu.s32 [%0], %1;\n" :: "l"(gen), "r"(g + 1) : "memory");
        } else {
            int32_t cur = g;
            while (cur == g) {
                asm volatile("ld.acquire.gpu.s32 %0, [%1];\n" : "=r"(cur) : "l"(gen) : "memory");
            }
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(256) rms_norm_kernel(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int N, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        float v = x[(size_t)row * N + i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
    float inv = rsqrtf(tot / (float)N + eps);
    for (int i = tid; i < N; i += blockDim.x) {
        y[(size_t)row * N + i] = x[(size_t)row * N + i] * inv * w[i];
    }
}
```
<|im_end|>""",

    # 3. Single-file HTML/CSS/JS interactive Web Audio & Canvas synthesizer
    """<|im_start|>system
You are a frontend creative technologist.<|im_end|>
<|im_start|>user
Build a compact self-contained HTML5 drum sequencer and oscilloscope using Web Audio API and Canvas 2D with zero external dependencies.<|im_end|>
<|im_start|>assistant
<think>
Use AudioContext lookahead scheduling, synthesized kick/snare/hat voices, AnalyserNode waveform rendering, and clean event delegation.
</think>

```html
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Micro Step Sequencer</title>
<style>
  body { margin: 0; font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; display: grid; place-items: center; min-height: 100vh; }
  .panel { background: #1e293b; border-radius: 14px; padding: 20px; width: 640px; box-shadow: 0 20px 50px rgba(0,0,0,0.45); }
  .controls { display: flex; gap: 12px; align-items: center; margin-bottom: 16px; }
  button { background: #38bdf8; color: #0f172a; border: 0; border-radius: 8px; padding: 8px 16px; font-weight: 700; cursor: pointer; }
  .grid { display: grid; grid-template-columns: 64px repeat(16, 1fr); gap: 4px; margin-bottom: 14px; }
  .cell { height: 28px; border-radius: 5px; background: #334155; cursor: pointer; }
  .cell.on { background: #22d3ee; }
  .cell.play { outline: 2px solid #facc15; }
  canvas { width: 100%; height: 96px; background: #020617; border-radius: 8px; display: block; }
</style>
</head>
<body>
<div class="panel">
  <div class="controls">
    <button id="toggle">Start</button>
    <label>BPM <input id="bpm" type="range" min="70" max="170" value="122"> <span id="bpmVal">122</span></label>
  </div>
  <div class="grid" id="grid"></div>
  <canvas id="scope" width="600" height="96"></canvas>
</div>
<script>
const tracks = ['Kick', 'Snare', 'Hat'];
const pattern = [
  [1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,1,0],
  [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
  [1,0,1,0, 1,0,1,1, 1,0,1,0, 1,1,1,0]
];
let ctx = null, analyser = null, playing = false, step = 0, timer = null;
const gridEl = document.getElementById('grid');
tracks.forEach((name, r) => {
  const lbl = document.createElement('div');
  lbl.textContent = name;
  gridEl.appendChild(lbl);
  for (let c = 0; c < 16; c++) {
    const cell = document.createElement('div');
    cell.className = 'cell' + (pattern[r][c] ? ' on' : '');
    cell.dataset.r = r; cell.dataset.c = c;
    cell.addEventListener('click', () => {
      pattern[r][c] ^= 1;
      cell.classList.toggle('on', !!pattern[r][c]);
    });
    gridEl.appendChild(cell);
  }
});
function ensureAudio() {
  if (!ctx) {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    analyser = ctx.createAnalyser();
    analyser.fftSize = 512;
    analyser.connect(ctx.destination);
  }
  if (ctx.state === 'suspended') ctx.resume();
}
function triggerVoice(row, t) {
  const osc = ctx.createOscillator(), gain = ctx.createGain();
  if (row === 0) {
    osc.frequency.setValueAtTime(145, t);
    osc.frequency.exponentialRampToValueAtTime(38, t + 0.14);
    gain.gain.setValueAtTime(0.85, t);
    gain.gain.exponentialRampToValueAtTime(0.001, t + 0.18);
  } else if (row === 1) {
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(210, t);
    gain.gain.setValueAtTime(0.45, t);
    gain.gain.exponentialRampToValueAtTime(0.001, t + 0.11);
  } else {
    osc.type = 'square';
    osc.frequency.setValueAtTime(920, t);
    gain.gain.setValueAtTime(0.18, t);
    gain.gain.exponentialRampToValueAtTime(0.001, t + 0.045);
  }
  osc.connect(gain); gain.connect(analyser);
  osc.start(t); osc.stop(t + 0.2);
}
function tick() {
  const now = ctx.currentTime;
  for (let r = 0; r < tracks.length; r++) {
    if (pattern[r][step]) triggerVoice(r, now);
  }
  document.querySelectorAll('.cell').forEach(el => {
    el.classList.toggle('play', Number(el.dataset.c) === step);
  });
  step = (step + 1) % 16;
  const bpm = Number(document.getElementById('bpm').value);
  timer = setTimeout(tick, (60000 / bpm) / 4);
}
document.getElementById('bpm').addEventListener('input', e => {
  document.getElementById('bpmVal').textContent = e.target.value;
});
document.getElementById('toggle').addEventListener('click', e => {
  ensureAudio();
  playing = !playing;
  e.target.textContent = playing ? 'Stop' : 'Start';
  if (playing) tick(); else clearTimeout(timer);
});
</script>
</body>
</html>
```
<|im_end|>""",

    # 4. Multi-step mathematics, linear algebra, probability, and combinatorics
    r"""<|im_start|>system
You are a rigorous mathematician.<|im_end|>
<|im_start|>user
Solve the following problems step by step:
1. Evaluate the definite integral I = integral from 0 to pi/2 of (sin(x))^3 / (sin(x) + cos(x)) dx.
2. Find the expected number of rolls of a fair 6-sided die until two consecutive sixes appear.
3. Let A be a symmetric positive-definite matrix with eigenvalues lambda_1 >= ... >= lambda_n > 0. Show how gradient descent step size eta affects the contraction factor.<|im_end|>
<|im_start|>assistant
<think>
Problem 1: Use symmetry u = pi/2 - x so sin and cos swap, then add I + I = integral (sin^3 + cos^3)/(sin + cos) = integral (1 - sin x cos x).
Problem 2: Define Markov states E_0, E_1: E_0 = 1 + (5/6)E_0 + (1/6)E_1, E_1 = 1 + (5/6)E_0 -> E_0 = 42.
Problem 3: Spectral radius of (I - eta A) is max_i |1 - eta lambda_i|, minimized at eta* = 2 / (lambda_1 + lambda_n) with factor (kappa - 1)/(kappa + 1).
</think>

### 1. Definite Integral
Let $I = \int_0^{\pi/2} \frac{\sin^3 x}{\sin x + \cos x}\,dx$. Substituting $u = \frac{\pi}{2} - x$ gives:
$$I = \int_0^{\pi/2} \frac{\cos^3 u}{\cos u + \sin u}\,du.$$
Adding the two expressions and factoring $a^3 + b^3 = (a + b)(a^2 - ab + b^2)$ with $\sin^2 x + \cos^2 x = 1$:
$$2I = \int_0^{\pi/2} (1 - \sin x \cos x)\,dx = \left[x - \frac{1}{2}\sin^2 x\right]_0^{\pi/2} = \frac{\pi}{2} - \frac{1}{2}.$$
Therefore $I = \frac{\pi - 1}{4}$.

### 2. Expected Rolls Until Two Consecutive Sixes
Let $E_0$ be the expected remaining rolls when the previous roll was not a 6, and $E_1$ when the previous roll was a 6:
- $E_0 = 1 + \frac{5}{6}E_0 + \frac{1}{6}E_1 \implies E_0 = 6 + E_1$.
- $E_1 = 1 + \frac{5}{6}E_0 + \frac{1}{6}(0) = 1 + \frac{5}{6}E_0$.

Substituting $E_1$ into the first equation:
$$E_0 = 7 + \frac{5}{6}E_0 \implies \frac{1}{6}E_0 = 7 \implies E_0 = 42.$$

### 3. Gradient Descent Contraction Rate
For quadratic objective $f(x) = \frac{1}{2}(x - x^*)^T A (x - x^*)$, the error $e_k = x_k - x^*$ evolves as $e_{k+1} = (I - \eta A) e_k$. Since $A$ is symmetric positive-definite, $\|I - \eta A\|_2 = \max(|1 - \eta \lambda_1|, |1 - \eta \lambda_n|)$. Convergence holds iff $0 < \eta < \frac{2}{\lambda_1}$, and the optimal step size $\eta^* = \frac{2}{\lambda_1 + \lambda_n}$ yields contraction factor $\rho^* = \frac{\kappa - 1}{\kappa + 1}$ where $\kappa = \lambda_1 / \lambda_n$.
<|im_end|>""",

    # 5. Chinese technical architecture, quantization theory, and bilingual reasoning
    r"""<|im_start|>system
你是一位资深大模型推理与系统架构专家。<|im_end|>
<|im_start|>user
请从第一性原理出发，分析混合专家模型（MoE）在单卡消费级 GPU 上的量化策略：为什么需要 Hessian 重要性矩阵（imatrix）以及如何平衡热门专家与冷门专家的量化比特宽度？<|im_end|>
<|im_start|>assistant
<think>
从权重误差传播 y_err = (W_q - W) x 推导二阶泰勒展开 E[||y_err||^2] = sum_j (w_qj - w_j)^2 E[x_j^2]，说明激活通道方差差异可达百倍以上，同时分析 MoE 路由偏斜（帕累托分布）。
</think>

在消费级显卡（如 22GB 显存的 RTX 2080 Ti）上部署 35B 级别稀疏混合专家模型（MoE）时，单 token 解码阶段是典型的**显存带宽受限（Memory-Bandwidth Bound）**过程。

### 1. 为什么传统均匀最小二乘量化不够？
设某层权重矩阵行向量为 $w$，量化后为 $\hat{w}$，输入激活为 $x$。输出均方误差为：
$$\mathbb{E}\left[((\hat{w} - w)^\top x)^2\right] \approx \sum_{j=1}^{K} (\hat{w}_j - w_j)^2 \, \mathbb{E}[x_j^2] = \sum_{j=1}^{K} h_j (\hat{w}_j - w_j)^2,$$
其中对角 Hessian 项 $h_j = \mathbb{E}[x_j^2]$ 在不同输入通道之间往往相差 50 倍至 500 倍。如果不加权，量化器会把宝贵的尺度分辨率浪费在 $h_j$ 极小的沉默通道上，导致关键异常通道（outlier channels）产生剧烈输出漂移。引入校准后的 `imatrix` 权重 $h_j$ 后，Lloyd-Max 迭代中的最优缩放因子变为加权闭式解：
$$s^* = \frac{\sum_j h_j w_j c_j}{\sum_j h_j c_j^2},$$
在完全不增加推理计算量与显存占用的前提下，可将 2-bit 与 3-bit 量化的困惑度退化降低一半以上。

### 2. 热门专家与冷门专家的混合精度分配
真实路由统计表明，在中间层的 256 个专家中，路由权重质量呈现显著的长尾偏斜：排名前 30% 至 50% 的高频骨干专家承担了绝大部分语义与语法计算，而其余冷门专家仅在特定局部模式中触发。同时，MoE 的 Gate+Up 投影矩阵尺寸为 Down 投影的两倍，承担了 2/3 的显存带宽开销。因此：
1. 首尾关键层（如 L0..3 与 L36..39）保持 4-bit 保护；
2. 中间层将高频核心专家保留在 3.31 bpw `IQ3_S`，将低频专家压缩至 2.31 bpw 对称 4 电平 `IQ2_S`，并借助单条 Turing `PRMT` 指令在寄存器内零共享内存解包；
3. 由于 GPU 上每个 block/warp 独立负责单个专家，所有线程沿着相同的精度分支执行，实现 **0% warp divergence** 与接近理论上限的带宽利用率。
<|im_end|>""",

    # 6. Distributed systems, SQL query optimization, JSON APIs, and log analysis
    """<|im_start|>system
You are a principal distributed systems engineer.<|im_end|>
<|im_start|>user
Analyze the following PostgreSQL query bottleneck and propose an idempotent event-sourcing schema with Kafka consumer deduplication and observability metrics.<|im_end|>
<|im_start|>assistant
<think>
Provide concrete SQL indexes (covering B-tree + partial index), idempotency ledger table, JSON payload schema, and Prometheus histogram buckets.
</think>

### 1. Diagnosing the Query Plan
When paginating an append-only ledger table (`events`) using `OFFSET` on tens of millions of rows, PostgreSQL must scan and discard all preceding tuples. Switching to keyset pagination with a composite covering index eliminates linear scan amplification:

```sql
CREATE INDEX CONCURRENTLY idx_events_tenant_created_id
ON ledger_events (tenant_id, created_at DESC, event_id DESC)
INCLUDE (event_type, amount_cents, currency)
WHERE status = 'COMMITTED';

SELECT event_id, event_type, amount_cents, currency, created_at
FROM ledger_events
WHERE tenant_id = $1
  AND status = 'COMMITTED'
  AND (created_at, event_id) < ($2, $3)
ORDER BY created_at DESC, event_id DESC
LIMIT 50;
```

### 2. Idempotent Consumer Ledger
To guarantee exactly-once side effects under at-least-once Kafka delivery, record `idempotency_key` in the same ACID transaction as the balance mutation:

```json
{
  "event_id": "0194f3c2-9d7a-7e31-a8b2-4f91e0c4d211",
  "tenant_id": "org_88412",
  "idempotency_key": "capture:ord_991204:v1",
  "schema_version": 2,
  "payload": {
    "order_id": "ord_991204",
    "amount_cents": 14900,
    "currency": "USD",
    "retry_count": 0
  },
  "metrics": {
    "p50_ms": 4.2,
    "p95_ms": 18.7,
    "p99_ms": 41.3,
    "consumer_lag": 12
  }
}
```

### 3. Operational Guardrails
1. **Backpressure**: Cap in-flight async batches per partition and pause partition polling when DB connection pool utilization exceeds 80%.
2. **Dead-Letter Isolation**: Route schema-validation failures immediately to a DLQ topic without blocking healthy offsets, while applying exponential backoff with jitter only for transient serialization errors (`SQLSTATE 40001`).
3. **Observability**: Track end-to-end event age (`now() - event_created_at`), deduplication hit rate, and index bloat ratio across rolling 5-minute windows.
<|im_end|>""",

    # 7. Scientific prose, literature analysis, and multi-hop factual reasoning
    r"""<|im_start|>system
You are a clear and accurate scientific writer.<|im_end|>
<|im_start|>user
Compare adaptive optics in ground-based astronomical telescopes with space-based infrared observatories across angular resolution, thermal background, operational lifetime, and spectroscopic science cases.<|im_end|>
<|im_start|>assistant
<think>
Structure a crisp comparative analysis covering Fried parameter r0, Kolmogorov turbulence, diffraction limit 1.22 lambda/D, cryogenic cooling, and high-dispersion spectroscopy.
</think>

Ground-based extremely large telescopes (ELTs) and space-based infrared observatories occupy complementary regimes of observational astrophysics rather than competing directly.

1. **Angular Resolution and Turbulence Compensation**:
   In vacuum, a circular aperture of diameter $D$ achieves diffraction-limited angular resolution $\theta \approx 1.22\,\lambda / D$. On Earth, atmospheric temperature gradients induce refractive-index fluctuations characterized by the Fried coherence length $r_0 \propto \lambda^{6/5}$, blurring uncorrected optical images to roughly $0.5\text{--}1.0$ arcseconds regardless of mirror size. Modern laser guide star adaptive optics (AO) measures wavefront phase errors at $1\text{--}2\text{ kHz}$ and drives deformable mirrors with thousands of actuators, restoring near-diffraction-limited Strehl ratios in the near-infrared ($1\text{--}2.5\,\mu\text{m}$). Because ground primaries can reach $30\text{--}39\text{ m}$ in diameter versus $6.5\text{ m}$ in space, AO-equipped ground telescopes deliver up to $5\times$ finer spatial resolution at $2\,\mu\text{m}$.

2. **Thermal Background and Spectral Access**:
   Earth's atmosphere strongly absorbs mid- and far-infrared radiation via water vapor, carbon dioxide, and ozone bands, while warm telescope optics ($\sim 280\text{ K}$) emit intense blackbody noise beyond $2.5\,\mu\text{m}$. A sunshield-cooled space observatory operating near $40\text{ K}$ at the Sun-Earth L2 point suppresses zodiacal and instrumental background by four to six orders of magnitude, unlocking uninterrupted spectroscopy from $0.6$ to $28\,\mu\text{m}$ for high-redshift galaxies ($z > 10$) and temperate exoplanet atmospheres.

3. **Instrument Upgradability and Lifetime**:
   Ground observatories routinely swap in new high-resolution spectrographs ($R > 100{,}000$), coronagraphs, and faster wavefront sensors over 40-year lifespans, whereas space missions face fixed cryogenic/propellant budgets and non-serviceable focal planes. Combining space-based broadband sensitivity with ground-based extreme spectral dispersion yields the most complete physical characterization of planetary systems and early cosmic structure.
<|im_end|>""",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--cache", default="")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(TOK_PATH))
    lines = []
    tot_toks = 0
    for i, text in enumerate(SAMPLES):
        ids = tok.encode(text, add_special_tokens=False).ids
        tot_toks += len(ids)
        lines.append(",".join(str(x) for x in ids))
        print(f"  sample {i+1}: {len(ids)} tokens", flush=True)
    print(f"Total calibration tokens: {tot_toks} across {len(SAMPLES)} multi-domain samples", flush=True)

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        tf.write("\n".join(lines) + "\n")
        cal_file = tf.name

    try:
        cmd = [str(EXE), "--max-ctx", "4096", "--calibrate-imatrix", args.out, "--cal-file", cal_file]
        if args.cache:
            cmd += ["--cache", args.cache]
        t0 = time.perf_counter()
        print("Running:", " ".join(cmd), flush=True)
        res = subprocess.run(cmd, check=False)
        dt = time.perf_counter() - t0
        print(f"Calibration exited with code {res.returncode} in {dt:.1f}s -> {args.out}", flush=True)
        if res.returncode != 0:
            raise SystemExit(res.returncode)
    finally:
        pathlib.Path(cal_file).unlink(missing_ok=True)

if __name__ == "__main__":
    main()
