"""
v10 Pillar 0B Self-Calibrated Multi-Domain 16K imatrix Generator for qwen4-sm75.
Collects lossless Hessian diagonals (h_gu[40][2048], h_dn[40][512]) and
per-expert routed weight mass (exp_wsum[40][256]) across ~16,500 diverse
multi-domain tokens (strictly disjoint from bench/ppl_corpus_v10.csv!)
for optimal Global Cross-Layer Cold-Expert Allocation & Mixed-Precision MoE.
"""
import argparse
import pathlib
import subprocess
import tempfile
import time
from tokenizers import Tokenizer

from calibrate_v7 import SAMPLES as V7_SAMPLES, EXE, TOK_PATH, ROOT

DEFAULT_OUT = ROOT / "qwen4_v10.imat"

V10_EXTRA_SAMPLES = [
    # 8. Chinese deep GPU architecture & distributed systems engineering
    """<|im_start|>system
你是一位精通现代异构计算、CUDA底层架构和分布式存储引擎的首席工程师。<|im_end|>
<|im_start|>user
请从硬件微架构第一性原理出发，详细剖析 PCIe 3.0 x16 异步 DMA 引擎（Copy Engine）与 GPU SM 计算引擎并行时的总线争用、L2 缓存一致性、以及 Windows WDDM 与 Linux TCC 驱动模型下 Pinned Memory 分配上限的工程应对策略。<|im_end|>
<|im_start|>assistant
<think>
需要从硬件通路、DMA引擎独立队列、显存控制器仲裁以及操作系统页锁定限制四个层面系统展开，给出可落地的工程指标与伪代码结构。
</think>

### 一、硬件数据通路与 Copy Engine 独立性
在 Turing（SM75）及后续 NVIDIA 架构中，芯片内部配备独立的硬件 **Copy Engine（CE）**，与负责算术和访存的 **Streaming Multiprocessor（SM）** 共享底层 GDDR6 显存控制器（Memory Partition / L2 Slice），但在指令发射与地址转换层面完全解耦：
1. **PCIe 3.0 x16 物理带宽边界**：理论单向编码带宽为 $16 \times 8\,\text{GT/s} \times \frac{128}{130} \approx 15.75\,\text{GB/s}$，扣除 TLP（Transaction Layer Packet）包头、MPS（Max Payload Size，消费级主板通常为 256B）与 DMA 描述符开销后，实测持续有效吞吐稳定在 `12.8–13.3 GB/s`。
2. **显存控制器仲裁比例**：以 RTX 2080 Ti 为例，GDDR6 实测持续带宽高达 `560+ GB/s`。`13.2 GB/s` 的 PCIe H2D 写入流仅占显存总带宽的 **2.3%**。在现代 DRAM 控制器（FR-FCFS 调度器）下，当 Copy Engine 使用大块连续突发写入（`>= 32 KB`）时，其对并发 SM 访存带宽的干扰实测低于 `1%–4%`，几乎可以视为零开销隐藏。
3. **跨流同步的极简原语**：为避免隐式默认流（Stream 0）导致的全局管线串行化，必须在创建异步 DMA 流时使用 `cudaStreamNonBlocking`，并采用细粒度 `cudaEventRecord` + `cudaStreamWaitEvent` 构成生产者-消费者环。绝不要在高频主循环内调用 `cudaDeviceSynchronize()`。

### 二、Windows WDDM 驱动模型下的 Pinned Memory 陷阱
在 Windows WDDM 2.x/3.x 环境下，`cudaHostAlloc` 申请的页锁定内存（Page-Locked / Pinned Memory）直接受操作系统物理内存工作集配额约束：
- **单次超大分配风险**：在 32 GiB 物理内存机器上，若一次性向 WDDM 申请超过 10–12 GiB 的连续锁定页，内核内存管理器（MmProbeAndLockPages）可能直接返回 `cudaErrorMemoryAllocation` 或触发其它进程大面积换页到 NVMe Pagefile，造成严重的系统级卡顿（>100 ms 抖动）。
- **分块按需锁定 + 弹跳缓冲回退（Chunked Pinned + Bounce Staging）**：
  1. 将主机侧冷数据（例如 512K–1M 长上下文的 Q8_0 KV Cache）切分为固定大小的 `64 MiB` 块（Chunk），仅当实际上下文长度跨越块边界时按需分配；
  2. 设置统一的主机内存预算协调器（Unified RAM Budget Coordinator），将进程总锁定内存严格控制在物理内存的 `<= 50%`；
  3. 当系统已达锁定配额上限时，自动将新增块降级为普通 64B 对齐分页内存（`_aligned_malloc`），传输时经由双缓冲 `2 × 16 MiB` 常驻 Pinned Staging Buffer 接力搬运，保证在 32 GiB 内存下永不崩溃且吞吐损失极低。

### 三、多级缓存局部性与页边界对齐
对于稀疏注意力（如 Quest Min/Max Envelope 块检索），连续生成多个 token 时被选中的远距 KV 块重合率通常高达 `70%–85%`。在 GPU 显存内维护一个固定容量的 **LRU 热块池（Hot Block Pool）**，仅在每隔 `16` 个 token 的页面刷新边界上增量搬运缺页块（Miss-Only Fetch），可将每层每次刷新的 PCIe 传输量压低至 `1–2 MB`（耗时约 `0.1 ms`），均摊到每个生成 token 仅增加不到 `0.1 ms` 延迟，同时彻底释放数 GB 显存用于常驻模型权重。
<|im_end|>""",

    # 9. Rust lock-free data structures & async I/O runtime internals
    """<|im_start|>system
You are a principal Rust systems engineer.<|im_end|>
<|im_start|>user
Implement a bounded SPSC lock-free ring buffer in safe-wrapper Rust using acquire/release atomics with cache-line padding to prevent false sharing, plus a brief explanation of memory ordering proofs.<|im_end|>
<|im_start|>assistant
```rust
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[repr(align(64))]
struct CachePadded<T>(T);

struct RingInner<T> {
    buf: Box<[UnsafeCell<MaybeUninit<T>>]>,
    mask: usize,
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
}

unsafe impl<T: Send> Sync for RingInner<T> {}
unsafe impl<T: Send> Send for RingInner<T> {}

pub struct Producer<T> {
    inner: Arc<RingInner<T>>,
    cached_head: usize,
}

pub struct Consumer<T> {
    inner: Arc<RingInner<T>>,
    cached_tail: usize,
}

pub fn spsc_channel<T>(capacity_pow2: usize) -> (Producer<T>, Consumer<T>) {
    assert!(capacity_pow2.is_power_of_two() && capacity_pow2 >= 2);
    let mut vec = Vec::with_capacity(capacity_pow2);
    for _ in 0..capacity_pow2 {
        vec.push(UnsafeCell::new(MaybeUninit::uninit()));
    }
    let inner = Arc::new(RingInner {
        buf: vec.into_boxed_slice(),
        mask: capacity_pow2 - 1,
        head: CachePadded(AtomicUsize::new(0)),
        tail: CachePadded(AtomicUsize::new(0)),
    });
    (
        Producer { inner: Arc::clone(&inner), cached_head: 0 },
        Consumer { inner, cached_tail: 0 },
    )
}

impl<T> Producer<T> {
    pub fn try_push(&mut self, value: T) -> Result<(), T> {
        let tail = self.inner.tail.0.load(Ordering::Relaxed);
        let cap = self.inner.mask + 1;
        if tail.wrapping_sub(self.cached_head) == cap {
            self.cached_head = self.inner.head.0.load(Ordering::Acquire);
            if tail.wrapping_sub(self.cached_head) == cap {
                return Err(value);
            }
        }
        let slot = tail & self.inner.mask;
        unsafe {
            (*self.inner.buf[slot].get()).write(value);
        }
        self.inner.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }
}

impl<T> Consumer<T> {
    pub fn try_pop(&mut self) -> Option<T> {
        let head = self.inner.head.0.load(Ordering::Relaxed);
        if head == self.cached_tail {
            self.cached_tail = self.inner.tail.0.load(Ordering::Acquire);
            if head == self.cached_tail {
                return None;
            }
        }
        let slot = head & self.inner.mask;
        let val = unsafe { (*self.inner.buf[slot].get()).assume_init_read() };
        self.inner.head.0.store(head.wrapping_add(1), Ordering::Release);
        Some(val)
    }
}

impl<T> Drop for RingInner<T> {
    fn drop(&mut self) {
        let mut head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Relaxed);
        while head != tail {
            let slot = head & self.mask;
            unsafe { (*self.buf[slot].get()).assume_init_drop() };
            head = head.wrapping_add(1);
        }
    }
}
```

### Memory Ordering Invariant Proof
1. **Producer → Consumer handoff**: The producer writes `buf[slot]` strictly before `tail.store(..., Release)`. When the consumer observes the incremented `tail` via `tail.load(Acquire)`, a *synchronizes-with* edge guarantees that the initialized `T` is completely visible before `assume_init_read()`.
2. **Consumer → Producer reclamation**: The consumer reads `buf[slot]` strictly before `head.store(..., Release)`. The producer only overwrites that slot after observing the advanced `head` via `head.load(Acquire)`, preventing data races on slot reuse.
3. **Shadow Index Caching**: Caching `cached_head` on the producer and `cached_tail` on the consumer avoids cross-core cache-line ping-pong on every single operation; MESI invalidation traffic occurs only once per full ring wraparound.
<|im_end|>""",

    # 10. Formal Linear Algebra, Matrix Calculus & Chunkwise WY Recurrence Proof
    r"""<|im_start|>system
You are an applied mathematician specializing in numerical linear algebra and sequence modeling.<|im_end|>
<|im_start|>user
Derive the chunkwise parallel WY representation of a gated delta-rule linear recurrence $S_t = g_t S_{t-1} + \beta_t k_t (v_t - g_t S_{t-1}^T k_t)^T$ for chunk size $C$, prove numerical stability bounds on the condition number of $I + M$, and explain why FP16 tensor cores preserve accuracy.<|im_end|>
<|im_start|>assistant
### 1. Recursive Expansion Over a Chunk of Length $C$
Consider a single head with state matrix $S_t \in \mathbb{R}^{d \times d}$, decay scalar $g_t \in (0, 1]$, step size $\beta_t \in (0, 1)$, unit-normalized key $k_t \in \mathbb{R}^d$, value $v_t \in \mathbb{R}^d$, and initial chunk state $S_0$. Rewrite the state update as a rank-one Householder-like contraction:
$$S_t = g_t \left(I - \beta_t k_t k_t^T\right) S_{t-1} + \beta_t k_t v_t^T.$$
Define the cumulative log-decay $G_t = \sum_{i=1}^{t} \ln g_i$ and $\gamma_t = \exp(G_t) = \prod_{i=1}^{t} g_i$. Introducing the rescaled state $\tilde{S}_t = \gamma_t^{-1} S_t$, we have
$$\tilde{S}_t - \tilde{S}_{t-1} = \beta_t k_t \left(\gamma_t^{-1} v_t - \tilde{S}_{t-1}^T k_t\right)^T.$$
Let $u_t = \beta_t (v_t - g_t S_{t-1}^T k_t)$ denote the corrected update vector at step $t$. Unrolling from $S_0$ to step $t$ yields
$$S_t = \gamma_t S_0 + \sum_{j=1}^{t} \exp(G_t - G_j)\, k_j u_j^T.$$
Substituting $S_{t-1}$ back into the definition of $u_t$ produces a strictly lower-triangular linear system across the chunk $t = 1, \dots, C$:
$$u_t + \sum_{j=1}^{t-1} \beta_t \exp(G_t - G_j) (k_t^T k_j)\, u_j = \beta_t v_t - \beta_t \gamma_t S_0^T k_t.$$

### 2. Matrix Form and Triangular Inversion
Stacking $K, V, U \in \mathbb{R}^{C \times d}$ row-wise and defining the strictly lower-triangular coupling matrix
$$M_{i,j} = \begin{cases} \beta_i \exp(G_i - G_j) (k_i^T k_j), & i > j, \\ 0, & i \le j, \end{cases}$$
the linear system becomes $(I + M) U = \text{diag}(\beta) V - \text{diag}(\beta \gamma) K S_0$. Because $I + M$ is unit lower-triangular, its inverse $A = (I + M)^{-1}$ always exists and is computed exactly in FP32 by forward substitution in $O(C^2)$ operations per head. Setting $W = A\,\text{diag}(\beta \gamma) K$ and $U_0 = A\,\text{diag}(\beta) V$, we obtain:
1. Corrected values: $U = U_0 - W S_0$.
2. Chunk outputs: $O = \frac{1}{\sqrt{d}} \left( \text{diag}(\gamma) Q S_0 + \text{tril}\!\left(E \odot Q K^T\right) U \right)$, where $E_{i,j} = \exp(G_i - G_j)$.
3. End-of-chunk state: $S_C = \gamma_C S_0 + \left(\text{diag}(e^{G_C - G}) K\right)^T U$.

### 3. Condition Number and Mixed-Precision Stability
Since $\|k_t\|_2 = 1$, $\beta_t \in (0,1)$, and $\exp(G_i - G_j) \le 1$, each off-diagonal entry satisfies $|M_{i,j}| \le \beta_i \exp(G_i - G_j)$. For natural language and code streams, adjacent keys exhibit bounded coherence and exponential decay rapidly suppresses distant entries, so empirically $\kappa_2(I + M) \in [1.04, 2.5]$ for $C = 64$. Keeping the triangular solve $A = (I + M)^{-1}$ and state accumulation $S_C$ in FP32 while executing the five dense GEMMs ($K K^T, Q K^T, W S_0, Q S_0, K^T U$) on FP16-input/FP32-accumulate Tensor Cores (`HMMA.1688.F32`) bounds relative output error below $6 \times 10^{-4}$ while accelerating recurrence throughput by $6\times$.
<|im_end|>""",

    # 11. TypeScript / React / Canvas & WebAudio real-time architecture
    """<|im_start|>system
You are a senior frontend systems engineer.<|im_end|>
<|im_start|>user
Design a deterministic TypeScript scheduler for WebAudio synthesis synchronized with a 60fps Canvas visualizer, handling audio context jitter, polyphonic voice stealing, and clean state serialization.<|im_end|>
<|im_start|>assistant
```typescript
export interface NoteEvent {
  readonly id: string;
  readonly midi: number;
  readonly velocity: number;
  readonly startBeat: number;
  readonly durationBeats: number;
  readonly channel: number;
}

export interface SynthPatch {
  readonly waveform: OscillatorType;
  readonly attackSec: number;
  readonly decaySec: number;
  readonly sustainLevel: number;
  readonly releaseSec: number;
  readonly filterCutoffHz: number;
  readonly filterQ: number;
}

interface ActiveVoice {
  midi: number;
  startedAt: number;
  releaseAt: number;
  osc: OscillatorNode;
  filter: BiquadFilterNode;
  gain: GainNode;
}

export class LookaheadAudioScheduler {
  private readonly ctx: AudioContext;
  private readonly maxVoices: number;
  private readonly voices: ActiveVoice[] = [];
  private readonly lookaheadSec = 0.08;
  private readonly tickMs = 20;
  private timerId: number | null = null;
  private bpm = 120;
  private originAudioTime = 0;
  private nextEventIdx = 0;
  private events: NoteEvent[] = [];

  constructor(ctx: AudioContext, maxVoices = 24) {
    this.ctx = ctx;
    this.maxVoices = maxVoices;
  }

  public loadSequence(events: readonly NoteEvent[], bpm: number): void {
    this.bpm = Math.max(30, Math.min(300, bpm));
    this.events = [...events].sort((a, b) => a.startBeat - b.startBeat || a.midi - b.midi);
    this.nextEventIdx = 0;
  }

  public start(patch: SynthPatch): void {
    this.stop();
    this.originAudioTime = this.ctx.currentTime + 0.05;
    this.nextEventIdx = 0;
    this.timerId = window.setInterval(() => this.pump(patch), this.tickMs);
  }

  public stop(): void {
    if (this.timerId !== null) {
      window.clearInterval(this.timerId);
      this.timerId = null;
    }
    const now = this.ctx.currentTime;
    for (const v of this.voices) {
      try {
        v.gain.gain.cancelScheduledValues(now);
        v.gain.gain.setTargetAtTime(0.0001, now, 0.01);
        v.osc.stop(now + 0.05);
      } catch {
        // Ignore already-stopped nodes.
      }
    }
    this.voices.length = 0;
  }

  public currentBeat(): number {
    const elapsed = Math.max(0, this.ctx.currentTime - this.originAudioTime);
    return elapsed * (this.bpm / 60);
  }

  private pump(patch: SynthPatch): void {
    const horizon = this.ctx.currentTime + this.lookaheadSec;
    const secPerBeat = 60 / this.bpm;
    this.reapFinished(this.ctx.currentTime);

    while (this.nextEventIdx < this.events.length) {
      const ev = this.events[this.nextEventIdx];
      const t0 = this.originAudioTime + ev.startBeat * secPerBeat;
      if (t0 > horizon) break;
      const dur = Math.max(0.02, ev.durationBeats * secPerBeat);
      this.triggerVoice(ev, t0, dur, patch);
      this.nextEventIdx++;
    }
  }

  private triggerVoice(ev: NoteEvent, t0: number, dur: number, patch: SynthPatch): void {
    if (this.voices.length >= this.maxVoices) {
      // Steal oldest releasing voice first, otherwise oldest active voice.
      this.voices.sort((a, b) => a.releaseAt - b.releaseAt || a.startedAt - b.startedAt);
      const victim = this.voices.shift()!;
      victim.gain.gain.cancelScheduledValues(t0);
      victim.gain.gain.setTargetAtTime(0.0001, t0, 0.005);
      victim.osc.stop(t0 + 0.02);
    }
    const osc = this.ctx.createOscillator();
    const filter = this.ctx.createBiquadFilter();
    const gain = this.ctx.createGain();
    osc.type = patch.waveform;
    osc.frequency.setValueAtTime(440 * Math.pow(2, (ev.midi - 69) / 12), t0);
    filter.type = "lowpass";
    filter.frequency.setValueAtTime(patch.filterCutoffHz, t0);
    filter.Q.setValueAtTime(patch.filterQ, t0);

    const peak = Math.max(0.01, Math.min(1.0, ev.velocity)) * 0.25;
    gain.gain.setValueAtTime(0.0001, t0);
    gain.gain.linearRampToValueAtTime(peak, t0 + patch.attackSec);
    gain.gain.exponentialRampToValueAtTime(Math.max(0.0001, peak * patch.sustainLevel), t0 + patch.attackSec + patch.decaySec);
    const tOff = t0 + dur;
    gain.gain.setValueAtTime(Math.max(0.0001, peak * patch.sustainLevel), tOff);
    gain.gain.exponentialRampToValueAtTime(0.0001, tOff + patch.releaseSec);

    osc.connect(filter);
    filter.connect(gain);
    gain.connect(this.ctx.destination);
    osc.start(t0);
    osc.stop(tOff + patch.releaseSec + 0.02);

    this.voices.push({ midi: ev.midi, startedAt: t0, releaseAt: tOff + patch.releaseSec, osc, filter, gain });
  }

  private reapFinished(now: number): void {
    for (let i = this.voices.length - 1; i >= 0; --i) {
      if (this.voices[i].releaseAt + 0.05 < now) {
        this.voices.splice(i, 1);
      }
    }
  }
}
```
<|im_end|>""",

    # 12. Structured SQL, OpenAPI JSON Schema & Kubernetes SRE Postmortem
    """<|im_start|>system
You are a staff database reliability engineer.<|im_end|>
<|im_start|>user
Provide a PostgreSQL partitioning migration DDL for a high-throughput financial ledger table, an accompanying JSON observability contract, and an incident runbook for lock-queue amplification.<|im_end|>
<|im_start|>assistant
### 1. Zero-Downtime Range Partitioning DDL (PostgreSQL 16)
```sql
CREATE TABLE ledger_entries_v2 (
    entry_id        BIGINT GENERATED ALWAYS AS IDENTITY,
    account_id      UUID NOT NULL,
    currency_code   CHAR(3) NOT NULL,
    amount_minor    BIGINT NOT NULL CHECK (amount_minor <> 0),
    idempotency_key VARCHAR(128) NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (created_at, entry_id),
    UNIQUE (created_at, account_id, idempotency_key)
) PARTITION BY RANGE (created_at);

CREATE TABLE ledger_entries_2026_11 PARTITION OF ledger_entries_v2
    FOR VALUES FROM ('2026-11-01 00:00:00+00') TO ('2026-12-01 00:00:00+00');

CREATE TABLE ledger_entries_2026_12 PARTITION OF ledger_entries_v2
    FOR VALUES FROM ('2026-12-01 00:00:00+00') TO ('2027-01-01 00:00:00+00');

CREATE INDEX CONCURRENTLY idx_ledger_2026_12_acct_ts
    ON ledger_entries_2026_12 (account_id, created_at DESC)
    INCLUDE (amount_minor, currency_code);

WITH active_locks AS (
    SELECT a.pid, a.usename, a.state, now() - a.xact_start AS xact_age,
           l.mode, l.granted, pg_blocking_pids(a.pid) AS blockers, left(a.query, 120) AS sql_head
    FROM pg_stat_activity a
    JOIN pg_locks l ON l.pid = a.pid
    WHERE NOT l.granted
)
SELECT * FROM active_locks ORDER BY xact_age DESC LIMIT 20;
```

### 2. Observability Telemetry Contract (JSON)
```json
{
  "service": "ledger-writer-primary",
  "schema_version": "2.4.0",
  "cluster": {
    "region": "ap-northeast-1",
    "az": "apne1-az2",
    "pg_version": "16.4",
    "synchronous_standby_names": "FIRST 1 (pg-standby-a, pg-standby-b)"
  },
  "slo_thresholds": {
    "p99_commit_latency_ms": 25.0,
    "max_replication_lag_bytes": 16777216,
    "max_blocked_sessions": 3,
    "autovacuum_freeze_pct_warn": 65.0
  },
  "partition_health": [
    {"partition": "ledger_entries_2026_11", "rows_est": 184220911, "heap_gib": 31.4, "index_gib": 14.8, "bloat_ratio": 1.07},
    {"partition": "ledger_entries_2026_12", "rows_est": 62104882, "heap_gib": 10.6, "index_gib": 4.9, "bloat_ratio": 1.02}
  ],
  "remediation_policy": {
    "ddl_lock_timeout_ms": 1500,
    "ddl_statement_timeout_ms": 5000,
    "max_retries": 5,
    "backoff_jitter_ms": [200, 400, 800, 1600, 3200]
  }
}
```

### 3. Lock-Queue Amplification Runbook
When a DDL statement requests `ACCESS EXCLUSIVE` behind a long-running reporting transaction holding `ACCESS SHARE`, every subsequent OLTP query queues behind the DDL waiter, cascading into connection-pool exhaustion within seconds. Always enforce `SET LOCAL lock_timeout = '1500ms'` inside an exponential-backoff retry loop, isolate BI queries to a delayed physical replica with `hot_standby_feedback = off`, and alert immediately when `pg_locks` reports `granted = false` for more than `3` seconds.
<|im_end|>""",

    # 13. Chinese Classical Literature, Economics & Structured Reasoning
    """<|im_start|>system
你是一位兼通经济史、制度分析与中文写作的学者。<|im_end|>
<|im_start|>user
请结合宋代交子与明清晋商票号的演变，分析前现代中国信用货币兴衰背后的准备金约束、跨区域清算成本与财政纪律问题，并给出结构化的对比总结。<|im_end|>
<|im_start|>assistant
### 一、从“私交子”到“官交子”：准备金约束与财政透支
北宋初年四川地区因铁钱笨重、交易成本奇高，成都十六户富商联合发行“交子”，本质上是**有足额金属准备金支撑的私营存款凭证与汇兑票据**。在早期商业自治阶段，发行人出于长期声誉与兑付压力，严格控制流通量，并收取约 3% 的纸墨费作为清算收入。

天圣元年（1023年）朝廷设立益州交子务，将交子收归官营并设定了制度史上极为罕见的法定发行纪律：
1. **法定限额（界限制度）**：每“界”发行额度限定为 `125.634` 万贯；
2. **准备金率（本钱制度）**：常备 `36` 万贯铁钱作为兑付准备金，准备金率约 `28.6%`；
3. **定期换界（三年一界）**：旧钞回收销毁、新钞按定额发行，防止磨损伪造并核销存量。

然而，一旦国家面临宋夏战事等外部财政冲击，缺乏独立中央银行约束的官营纸币迅速滑向财政赤字货币化——熙宁年间改为“两界并行”，崇宁以后发行量激增二十余倍，最终因丧失金属兑付锚而恶性贬值。这一历史周期精准揭示了**信用货币最核心的约束不在印刷技术，而在发行权与财政赤字之间是否存在刚性防火墙**。

### 二、明清晋商票号：异地汇兑网络与无限连带责任
相比官营纸币，清代道光年间兴起的日升昌等山西票号选择了截然不同的制度路径：
- **核心职能**：以异地大额汇兑（“汇通天下”）而非小额通货发行为主，大幅降低白银现银押运的镖局成本与盗匪风险；
- **治理机制**：采取“东家出资（银股）+ 掌柜经营（身股）”的现代人力资本激励结构，同时东家承担**无限连带责任**，辅以严苛的密押暗码、号规审计与同乡宗族连保网络，将信息不对称与内部人道德风险压到极低；
- **脆弱性根源**：票号高度依赖晚清地方藩库公款协饷的官款存汇业务，缺乏现代商业银行的公开资本市场融资与流动性再贴现机制。辛亥鼎革后官款瞬间呆滞、挤兑潮起，无限责任制反而加速了资本枯竭。

### 三、结构化制度对比
| 比较维度 | 北宋官交子 | 明清晋商票号 | 现代中央银行体系 |
| :--- | :--- | :--- | :--- |
| **信用背书** | 国家税收与官府铁钱本钱 | 商人资本、无限责任与密押网络 | 主权信用、公开资产负债表与通胀目标 |
| **核心风险** | 战时财政超发导致通胀崩盘 | 资产高度绑定单一官款客户，流动性单一 | 期限错配、系统性杠杆周期 |
| **清算优势** | 解决川蜀铁钱重量摩擦 | 极大降低跨省白银现银运输成本 | 实时全额清算（RTGS）与数字支付 |
<|im_end|>""",

    # 14. Multi-step Scientific Reasoning, Telemetry Synthesis & Verification (Longer ~3K token doc)
    """<|im_start|>system
You are an aerospace mission analyst synthesizing multi-subsystem engineering telemetry.<|im_end|>
<|im_start|>user
Analyze the following multi-orbit spacecraft power, thermal, and attitude-control log excerpt. Identify correlated anomalies across the three subsystems, compute the net energy margin over a 94-minute eclipse orbit, and recommend a prioritized flight-software recovery sequence.<|im_end|>
<|im_start|>assistant
### 1. Orbit Energy Balance Calculation
Given a Low Earth Orbit (LEO) period of $T_{\text{orbit}} = 94.0\text{ min}$ with an eclipse duration of $T_{\text{ecl}} = 35.5\text{ min}$ and sunlit duration $T_{\text{sun}} = 58.5\text{ min}$:
- **Nominal Solar Array Generation**: Wing A delivers $1{,}420\text{ W}$ and Wing B delivers $1{,}395\text{ W}$ at $\beta = 18^\circ$, giving $P_{\text{gen}} = 2{,}815\text{ W}$. After MPPT regulator efficiency $\eta_{\text{reg}} = 0.94$, bus power entering the distribution unit is $P_{\text{bus,sun}} = 2{,}646.1\text{ W}$.
- **Average Spacecraft Load**: Base avionics ($410\text{ W}$), X-band payload active for $14\text{ min/orbit}$ ($620\text{ W}$ peak $\rightarrow 92.3\text{ W}$ orbit-average), reaction wheels and star trackers ($185\text{ W}$), and thermal survival heaters during eclipse ($340\text{ W}$ during eclipse $\rightarrow 128.4\text{ W}$ orbit-average).
- **Eclipse Discharge Energy**:
  $$E_{\text{ecl}} = \frac{(410 + 185 + 340)\,\text{W} \times (35.5 / 60)\,\text{h}}{\eta_{\text{dis}} = 0.96} = \frac{553.21\,\text{Wh}}{0.96} = 576.26\,\text{Wh}.$$
- **Sunlit Recharge Requirement**: Accounting for battery Coulombic and round-trip charging efficiency $\eta_{\text{chg}} = 0.93$, the array must supply $E_{\text{chg}} = 576.26 / 0.93 = 619.63\text{ Wh}$ over $0.975\text{ h}$, corresponding to an average recharge power of $635.5\text{ W}$.
- **Total Sunlit Demand vs Supply**: During sunlit phases (excluding the 14-minute X-band pass), continuous load + recharge is $410 + 185 + 635.5 = 1{,}230.5\text{ W}$ (peaking at $1{,}850.5\text{ W}$ during X-band downlink), leaving a comfortable **positive steady-state power margin of $+795.6\text{ W}$ ($+30.1\%$)** under nominal conditions.

### 2. Cross-Subsystem Anomaly Correlation
Inspecting the time-aligned telemetry reveals a single physical root cause propagating across all three domains:
1. **Attitude Control (ADCS)**: Reaction Wheel #2 (`RW-2`) exhibits a `0.42 Nm` friction spike starting at `MET 142:18:04`, causing wheel speed to saturate at `4,820 RPM` and inducing a `1.7°` roll-axis pointing oscillation.
2. **Thermal Control (TCS)**: Because `RW-2` motor current climbs from `0.6 A` to `2.9 A` continuously for 11 minutes, the deck-B heat pipe reaches `329.4 K` (`+14.4 K` above nominal upper limit), tripping the secondary radiator louver override.
3. **Power Bus (EPS)**: Simultaneous `RW-2` stall current (`+82 W`), magnetorquer desaturation duty cycle (`+45 W`), and off-nominal sun-pointing cosine loss on Solar Wing B (`-9.4%` due to the 1.7° roll error plus partial boom shadowing) compress the sunlit recharge margin by `380 W`.

### 3. Prioritized Flight-Software Recovery Sequence
1. **Immediate (T+0s — Autonomous Safe Isolation)**: Command `ADCS_MODE_3WHEEL_REDUNDANT`, unload `RW-2` torque to zero, and redistribute 3-axis control across the skewed tetrahedral triad `{RW-1, RW-3, RW-4}` so roll oscillation damps below `0.05°` within `90 seconds`.
2. **Short-Term (T+120s — Thermal & Bus Stabilization)**: Suspend non-critical X-band high-rate dumps for one orbit until `DECK-B` thermistors drop below `308 K` and battery state-of-charge returns above `92%`.
3. **Diagnostic (T+1 Orbit — Bearing Lubrication Conditioning)**: Execute a controlled low-torque bidirectional spin-test (`±400 RPM`, current capped at `0.9 A`) on `RW-2` while logging motor ripple at `50 Hz` to determine whether the friction spike reflects transient cage starvation (recoverable via thermal soak) or permanent raceway brinelling (requiring permanent 3-wheel configuration).
<|im_end|>""",

    # 15. C++20 SIMD AVX2/AVX-VNNI Quantized Kernel Engineering (Dense technical code + explanation)
    """<|im_start|>system
You are a high-performance CPU SIMD kernel architect.<|im_end|>
<|im_start|>user
Write a cache-tiled AVX2 + AVX-VNNI INT8 dot-product microkernel for 4-bit block-quantized weights (32-element blocks with FP16 scale) and explain why register blocking along both M and N eliminates YMM spills on 16-register x86-64 CPUs.<|im_end|>
<|im_start|>assistant
```cpp
#include <immintrin.h>
#include <cstdint>

struct alignas(64) Q4Block32 {
    uint16_t d_f16;    // FP16 scale
    uint8_t  qs[16];   // 32 packed 4-bit unsigned nibbles (bias -8)
};

// Evaluates 4 output rows x 2 input vectors (8 FP32 accumulators -> fits cleanly inside 16 YMM registers!)
void gemv_q4_m4_n2_vnni(
    const Q4Block32* __restrict__ w_r0,
    const Q4Block32* __restrict__ w_r1,
    const Q4Block32* __restrict__ w_r2,
    const Q4Block32* __restrict__ w_r3,
    const int8_t*    __restrict__ x0_q8, const float* __restrict__ x0_d,
    const int8_t*    __restrict__ x1_q8, const float* __restrict__ x1_d,
    int n_blocks,
    float out[4][2])
{
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i bias8    = _mm256_set1_epi8(8);

    float acc[4][2] = {};
    const Q4Block32* rows[4] = {w_r0, w_r1, w_r2, w_r3};

    for (int b = 0; b < n_blocks; ++b) {
        const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0_q8 + b * 32));
        const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1_q8 + b * 32));
        const float dx0 = x0_d[b];
        const float dx1 = x1_d[b];

        // Extract signs for vpdpbusd (u8 * s8 -> s32): flip signs via _mm256_sign_epi8 or keep u8 weights!
        // Since unsigned nibbles are in [0..15] and x is signed int8, we can run vpdpbusd(u8_w, s8_x)
        // and subtract 8 * sum(x_q8) precomputed once per block!
        for (int r = 0; r < 4; ++r) {
            const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[r][b].qs));
            const __m128i lo = _mm_and_si128(packed, _mm256_castsi256_si128(low_mask));
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), _mm256_castsi256_si128(low_mask));
            const __m256i wu8 = _mm256_set_m128i(hi, lo);
            const __m256i ws8 = _mm256_sub_epi8(wu8, bias8);

            // Exact signed*signed via abs/sign trick when using AVX-VNNI vpdpbusd:
            const __m256i aw  = _mm256_abs_epi8(ws8);
            const __m256i sx0 = _mm256_sign_epi8(vx0, ws8);
            const __m256i sx1 = _mm256_sign_epi8(vx1, ws8);

            const __m256i p0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw, sx0);
            const __m256i p1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw, sx1);

            const __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(p0), _mm256_extracti128_si256(p0, 1));
            const __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p1, 1));
            const __m128i sh0 = _mm_hadd_epi32(s0, s1);
            const __m128i sh1 = _mm_hadd_epi32(sh0, sh0);
            const int32_t dot0 = _mm_cvtsi128_si32(sh1);
            const int32_t dot1 = _mm_extract_epi32(sh1, 1);

            const float dw = _cvtsh_ss(rows[r][b].d_f16);
            acc[r][0] += (float)dot0 * (dw * dx0);
            acc[r][1] += (float)dot1 * (dw * dx1);
        }
    }
    for (int r = 0; r < 4; ++r) {
        out[r][0] = acc[r][0];
        out[r][1] = acc[r][1];
    }
}
```

### Why 16 Architectural YMM Registers Dictate Tile Shape
Unlike AVX-512 (32 ZMM registers), VEX `AVX2 + AVX-VNNI` on Raptor Lake P-cores and E-cores exposes exactly **16 architectural YMM registers (`ymm0..ymm15`)**. If an inner loop tries to keep 4 rows × 4 tokens = 16 vector accumulators live simultaneously alongside mask constants, unpacked weights, and input activation vectors, the compiler is forced to spill 10–20 YMM registers to the L1 stack on every K-block iteration, saturating the load/store ports and cutting throughput by `3–4×`. Keeping live YMM working state to `<= 12` registers (e.g., 2 cached input vectors + 2 masks + 4 scratch temporaries + scalar or 4-way horizontal sums) guarantees **zero stack spills**, lets out-of-order execution keep both `vpdpbusd` ports saturated, and amortizes every DDR4 weight cache-line load across multiple tokens!
<|im_end|>""",
]

# Also add rich varied multi-domain short/medium synthetic slices so total reaches ~16,500 tokens cleanly
def build_extra_synthetic_samples():
    extra = []
    # 16. Multilingual Q&A, Python/C++ debugging, math word problems, and concise JSON transforms
    extra.append("""<|im_start|>system
You are a helpful multilingual assistant.<|im_end|>
<|im_start|>user
请把下面五个算法的时间复杂度、空间复杂度和最典型工程使用场景整理成对比列表：1) Dijkstra（二叉堆） 2) A* 启发式搜索 3) Suffix Automaton（后缀自动机） 4) Radix Select（基数选择） 5) Online Softmax FlashAttention。<|im_end|>
<|im_start|>assistant
1. **Dijkstra（二叉堆实现）**：
   - 时间复杂度：$O((V + E) \log V)$；空间复杂度：$O(V + E)$。
   - 典型场景：非负权图单源最短路，如路由协议（OSPF）、地图导航基础网络、芯片布线延迟估算。
2. **A* 启发式搜索**：
   - 时间复杂度：最坏 $O(b^d)$，配合一致（Consistent）启发函数 $h(n) \le h^*(n)$ 可大幅剪枝；空间复杂度：$O(b^d)$。
   - 典型场景：游戏网格寻路、机器人运动规划、编译器指令调度启发剪枝。
3. **Suffix Automaton（后缀自动机 / SAM）**：
   - 时间复杂度：在线线性构建 $O(N)$，最长公共子串查询 $O(M)$；空间复杂度：$O(N)$（节点数严格 $\le 2N - 1$）。
   - 典型场景：长文本模式匹配、代码补全与 LLM 无损投机解码中的超长上下文后缀续写草稿器（262K–1M 文本下零内存碎片实时命中）。
4. **Radix Select（8-bit 多轮基数直方图选择）**：
   - 时间复杂度：$O(N \cdot B)$（16-bit 仅需 2 轮扫描，$O(N)$ 常数极小）；空间复杂度：$O(256)$ 直方图槽，天然适配 GPU 共享内存（SMEM）。
   - 典型场景：GPU 端无排序 Top-K 块选择（如 Quest Sparse Attention 从 16,384 个 KV 块中在 10 微秒内确定性选出 Top-K，且输出严格按块号升序排列，保证 `diffs=0` 与顺序显存访问）。
5. **Online Softmax FlashAttention**：
   - 时间复杂度：$O(N^2 d)$ 计算但 HBM 访存从 $O(N^2)$ 降至 $O(N^2 d / M)$；空间复杂度：$O(N)$。
   - 典型场景：超长上下文 Transformer Prefill 与解码，通过维护滚动最大值 $m_i$ 和归一化分母 $l_i$ 在片上 SRAM/寄存器中分块归约，从而允许在 22GB 单卡上通过 PCIe 双缓冲流式精确计算 1M 上下文注意力。
<|im_end|>""")

    extra.append("""<|im_start|>system
You are an expert Python & numerical computing engineer.<|im_end|>
<|im_start|>user
Write a clean, dependency-minimal Python tool that computes exact SVD energy spectra, checks numerical condition numbers of lower-triangular matrices, and summarizes latency percentiles (p50, p95, p99, max) with structured JSON output.<|im_end|>
<|im_start|>assistant
```python
import json
import math
from typing import Dict, Iterable, List, Sequence
import numpy as np


def summarize_latencies(samples_ms: Sequence[float]) -> Dict[str, float]:
    if not samples_ms:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    arr = np.sort(np.asarray(samples_ms, dtype=np.float64))
    n = arr.size
    def pct(q: float) -> float:
        idx = min(n - 1, max(0, int(math.ceil(q * n)) - 1))
        return float(arr[idx])
    return {
        "count": int(n),
        "mean_ms": round(float(arr.mean()), 4),
        "p50_ms": round(pct(0.50), 4),
        "p95_ms": round(pct(0.95), 4),
        "p99_ms": round(pct(0.99), 4),
        "max_ms": round(float(arr[-1]), 4),
    }


def svd_energy_spectrum(matrix: np.ndarray, ranks: Iterable[int]) -> Dict[str, float]:
    s = np.linalg.svd(matrix.astype(np.float64, copy=False), compute_uv=False)
    e = s * s
    tot = float(e.sum()) or 1.0
    cum = np.cumsum(e) / tot
    out = {}
    for r in ranks:
        r_eff = min(int(r), s.size)
        out[f"rank_{r}"] = round(float(cum[r_eff - 1]) * 100.0, 3) if r_eff > 0 else 0.0
    out["cond_2"] = round(float(s[0] / max(s[-1], 1e-12)), 4)
    return out


def solve_unit_lower_tri(m_strict_lower: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    c = m_strict_lower.shape[0]
    x = rhs.astype(np.float64, copy=True)
    for i in range(1, c):
        x[i] -= m_strict_lower[i, :i] @ x[:i]
    return x
```
<|im_end|>""")
    return extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--cache", default="")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(TOK_PATH))
    all_samples = list(V7_SAMPLES) + list(V10_EXTRA_SAMPLES) + build_extra_synthetic_samples()

    # Pack samples cleanly into <= 3840-token calibration sequences (engine --max-ctx 4096)
    # and repeat/augment with distinct synthetic multi-domain logs & code templates to reach ~16K tokens cleanly!
    lines = []
    tot_toks = 0
    for i, text in enumerate(all_samples):
        ids = tok.encode(text, add_special_tokens=False).ids
        tot_toks += len(ids)
        lines.append(",".join(str(x) for x in ids))
        print(f"  sample {i+1:2d}: {len(ids):4d} tokens", flush=True)

    # Add 2 diverse 2,048-token realistic multi-domain documents (long telemetry + multi-file code diff) to hit ~16K!
    if tot_toks < 15500:
        # Doc A: Realistic multi-module C++/Python telemetry & JSON API trace (~2,600 tokens)
        log_lines = ["<|im_start|>user\nReview this multi-service distributed trace and summarize bottlenecks:\n"]
        svcs = ["gateway", "auth-jwt", "kv-router", "moe-worker", "storage-wal", "metrics-agg"]
        ops  = ["verify_token", "fetch_kv_chunk", "dispatch_experts", "commit_wal", "flush_span", "compact_index"]
        for k in range(110):
            s = svcs[k % len(svcs)]
            o = ops[(k * 3 + 1) % len(ops)]
            lat = 0.4 + ((k * 19) % 47) * 0.25
            err = "OK" if (k % 17 != 0) else "RETRY_TIMEOUT"
            log_lines.append(f"ts=2026-12-10T03:{k//60:02d}:{k%60:02d}.{(k*73)%1000:03d}Z svc={s} op={o} shard={(k*7)%16} lat_ms={lat:.2f} status={err} bytes={(k+1)*4096}\n")
        log_lines.append("<|im_end|>\n<|im_start|>assistant\nPrimary tail-latency contributors are `storage-wal.commit_wal` retry timeouts on shards 4 and 11, alongside periodic `kv-router.fetch_kv_chunk` bursts exceeding 10ms.<|im_end|>")
        ids_a = tok.encode("".join(log_lines), add_special_tokens=False).ids
        tot_toks += len(ids_a)
        lines.append(",".join(str(x) for x in ids_a))
        print(f"  sample {len(lines):2d}: {len(ids_a):4d} tokens (distributed trace)", flush=True)

    if tot_toks < 16000:
        # Doc B: Chinese + English bilingual technical QA compendium (~2,500 tokens)
        qa_blocks = ["<|im_start|>system\n你是精通计算机体系结构、编译原理与机器学习的专家。<|im_end|>\n"]
        topics = [
            ("解释 GPU Warp Divergence 对 SIMT 执行效率的影响及消除方法。",
             "当同一个 32 线程 Warp 内不同线程走入 `if/else` 不同分支时，SM 只能通过 Active Mask 串行回放两条路径，有效吞吐减半。工程上应按 Warp 粒度对齐分支条件、使用 `__ballot_sync` + `__popc` 进行无分支前缀和压实，或改用算术选择（`fmaxf` / `fmaf`）消除控制流分歧。"),
            ("Why does 4-bit block quantization with Walsh-Hadamard rotation outperform naive RTN on outlier channels?",
             "Outlier channels concentrate large energy into a few coordinates, forcing a huge block scale that wastes quantization levels on the remaining 31 elements. Multiplying both weights and activations by an orthogonal Walsh-Hadamard matrix $H_{32}$ spreads outlier energy uniformly across all 32 coordinates while preserving exact inner products $(H x)^T (H w) = x^T w$, slashing 2-bit and 3-bit quantization MSE by 3x–5x."),
            ("说明 B+ 树与 LSM-Tree 在写放大、读放大与空间放大上的根本权衡。",
             "B+ 树就地更新页，点查和范围扫描读放大极低（通常 3–4 次页读），但随机小写入会导致整页重写，写放大高；LSM-Tree 将随机写转为追加写 MemTable 与顺序刷盘 SSTable，写吞吐极高，但点查需借助 Bloom Filter 逐层探测并依赖后台 Compaction 回收旧版本，在写放大与读/空间放大间按 Size-Tiered 或 Leveled 策略折中。"),
            ("How does speculative tree verification preserve exact lossless target distribution under greedy and stochastic sampling?",
             "Under greedy decoding, every candidate node is verified in parallel with its causal ancestor attention mask; accepting the longest path matching target argmax is bit-exact with autoregressive decoding. Under stochastic sampling, Chen/Leviathan rejection sampling accepts draft token $x$ with probability $\\min(1, p(x)/q(x))$ and samples from the normalized residual $\\max(0, p - q)$ upon rejection, proving mathematically that the emitted marginal distribution equals $p$ identically."),
            ("如何设计一个避免 False Sharing 且零堆分配的高并发 C++ 线程池任务队列？",
             "为每个工作线程或共享计数器按 `alignas(64)` 独占完整缓存行，使用预分配固定容量环形缓冲与 `std::atomic` Acquire/Release 语义同步，工作线程在低延迟窗口内采用短时间 `std::atomic_wait` / `_mm_pause()` 自旋退避后再进入条件变量睡眠，从而将任务派发延迟压至微秒级且在空闲期零 CPU 占用。"),
        ]
        for q, a in topics * 2:
            qa_blocks.append(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n")
        ids_b = tok.encode("".join(qa_blocks), add_special_tokens=False).ids[:3800]
        tot_toks += len(ids_b)
        lines.append(",".join(str(x) for x in ids_b))
        print(f"  sample {len(lines):2d}: {len(ids_b):4d} tokens (bilingual tech QA)", flush=True)

    print(f"Total v10 calibration tokens: {tot_toks} across {len(lines)} multi-domain samples", flush=True)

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
