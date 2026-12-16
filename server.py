#!/usr/bin/env python3
"""OpenAI-compatible HTTP/SSE server + live telemetry monitor console for Qwen4-35B-A3B SM75/SM80 Engine."""
import argparse
import collections
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

IS_WIN = (os.name == "nt")
ROOT_DIR = pathlib.Path(__file__).resolve().parent
WEB_CONSOLE_PATH = ROOT_DIR / "web" / "console.html"
DEFAULT_ENGINE = str(ROOT_DIR / ("qwen4-sm75.exe" if IS_WIN else "qwen4-sm75"))
DEFAULT_TOKENIZER = r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase2-compact\chat-baseline\tokenizer\tokenizer.json" if IS_WIN else ""
DEFAULT_TRUNK = r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase2-ud-iq4xs\converted\trunk40.gguf" if IS_WIN else ""
DEFAULT_PLE = r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase2-ud-iq4xs\models\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" if IS_WIN else ""
DEFAULT_DRAFT_PACK = r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase3-dflash2-sm75\draft\qwen4-dflash2-q4-selector.pack" if IS_WIN else ""

EOS_IDS = [248046, 248044]  # <|im_end|>, <|endoftext|>
THINK_OPEN_ID = 248068      # <think>
THINK_CLOSE_ID = 248069     # </think>


def resolve_tokenizer_path(args) -> str:
    if args.tokenizer and os.path.isfile(args.tokenizer):
        return args.tokenizer
    candidates = []
    model_path = args.gguf or args.trunk
    if model_path:
        mp = pathlib.Path(model_path).resolve()
        candidates.extend([
            mp.parent / "tokenizer.json",
            mp.parent.parent / "tokenizer.json",
            mp.parent / "tokenizer" / "tokenizer.json",
        ])
    candidates.extend([
        ROOT_DIR / "tokenizer.json",
        ROOT_DIR / "models" / "tokenizer.json",
    ])
    for c in candidates:
        if c.is_file():
            return str(c)
    return args.tokenizer or ""


def render_chat_prompt(messages, enable_thinking=True, reasoning_effort=None):
    parts = []
    has_system = any(m.get("role") == "system" for m in messages)
    if not has_system and reasoning_effort:
        parts.append(f"<|im_start|>system\nReasoning effort is set to {reasoning_effort}.<|im_end|>\n")
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if enable_thinking:
        parts.append("<|im_start|>assistant\n<think>\n")
    else:
        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


class TelemetryHub:
    """Thread-safe live telemetry state shared between engine, GPU poller, and Web Console."""

    def __init__(self, args, model_name: str, is_demo: bool = False):
        self.lock = threading.Lock()
        self.started_at = time.time()
        self.ready_at = None
        self.state = "demo" if is_demo else "loading"
        self.error_msg = ""
        self.load_stage = {"step": 5 if is_demo else 0, "total": 5, "label": "准备就绪" if is_demo else "正在启动引擎进程", "detail": ""}

        host_disp = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
        self.engine_info = {
            "model_name": model_name,
            "draft_mode": args.draft,
            "max_ctx": args.max_ctx,
            "prefix_cache_mb": args.prefix_cache_mb or 0,
            "endpoint": f"http://{host_disp}:{args.port}/v1",
            "console_url": f"http://{host_disp}:{args.port}/",
            "gpu_label": "",
            "arch": "",
            "sm_count": 0,
            "l2_mb": 0.0,
            "prefill_chunk": 0,
            "ptx_path": "",
            "vram_tier": "",
            "mode_label": "Lossless-UD-IQ4_XS",
            "kv_mode": "Q4_0" if args.kv_q4 else ("Q8_0" if args.kv_q8 else "FP16"),
            "sparse_qsa": f"K_top={args.qsa_sparse}" if args.qsa_sparse else "Auto",
            "ple_gib": 0.0,
            "weights_gib": 0.0,
            "kv_gib": 0.0,
            "dflash2_mib": 0.0,
            "dflash2_ready": False,
            "graph_nodes": 0,
        }
        self.gpu = {
            "available": False,
            "name": "",
            "vram_used_mb": 0.0,
            "vram_total_mb": 0.0,
            "util_pct": 0.0,
            "temp_c": 0.0,
            "power_w": 0.0,
            "power_limit_w": 0.0,
            "sm_clock_mhz": 0.0,
        }
        self.active_gen = None
        self.sparkline = collections.deque(maxlen=64)
        self.history = collections.deque(maxlen=30)
        self.logs = collections.deque(maxlen=80)
        self.totals = {
            "requests": 0,
            "prompt_tokens": 0,
            "generated_tokens": 0,
            "peak_tok_s": 0.0,
        }
        self._stop = threading.Event()
        if is_demo:
            self._populate_demo_data()
        else:
            self._gpu_thread = threading.Thread(target=self._poll_gpu_loop, daemon=True)
            self._gpu_thread.start()

    def _populate_demo_data(self):
        now = time.time()
        self.ready_at = now
        self.gpu = {
            "available": True,
            "name": "NVIDIA A100-SXM4-40GB",
            "vram_used_mb": 22068.0,
            "vram_total_mb": 40960.0,
            "util_pct": 84.0,
            "temp_c": 56.0,
            "power_w": 248.0,
            "power_limit_w": 400.0,
            "sm_clock_mhz": 1410.0,
        }
        self.engine_info.update({
            "gpu_label": "NVIDIA A100-SXM4-40GB",
            "arch": "sm_80",
            "sm_count": 108,
            "l2_mb": 40.0,
            "prefill_chunk": 1296,
            "ptx_path": "SM80-WideMMA",
            "vram_tier": "32GB+-FullGPU",
            "mode_label": "Lossless-UD-IQ4_XS",
            "kv_mode": "Q8_0",
            "sparse_qsa": "Quest Dual-32t (K_top=101)",
            "max_ctx": 262144,
            "ple_gib": 10.73,
            "weights_gib": 18.49,
            "kv_gib": 2.66,
            "dflash2_mib": 409.0,
            "dflash2_ready": True,
            "graph_nodes": 363,
            "prefix_cache_mb": 4096,
        })
        samples = [
            ("req-a100-01", now - 210, 128,   256, 34.3,  754.2, 338.8, 3.11, 0.84, 7.96, 15.2, 82, 0,     "hybrid"),
            ("req-a100-02", now - 165, 256,   384, 41.2, 1468.8, 260.8, 2.16, 0.85, 7.82, 16.4, 178, 0,    "hybrid"),
            ("req-a100-03", now - 120, 512,   512, 58.6, 1249.0, 410.0, 3.64, 0.84, 8.11, 14.8, 141, 128,  "hybrid"),
            ("req-a100-04", now - 80,  16384, 256, 2438.7, 654.2, 391.3, 3.63, 0.86, 8.22, 15.1, 71, 0,   "hybrid"),
            ("req-a100-05", now - 42,  65536, 256, 11933.3, 743.8, 344.2, 3.26, 0.88, 8.45, 16.2, 79, 0,  "hybrid"),
            ("req-a100-06", now - 12,  260000, 256, 83052.2, 679.4, 376.8, 3.53, 0.89, 8.51, 15.9, 73, 0, "hybrid"),
        ]
        for (rid, ts, pt, ng, pp_ms, gen_ms, tok_s, acc, d_ms, v_ms, gap, rnds, phit, mode) in samples:
            pp_tok_s = (pt / (pp_ms / 1000.0)) if pp_ms > 0 else 0.0
            self.history.append({
                "id": rid, "ts": ts, "prompt_tokens": pt, "n_gen": ng,
                "pp_ms": pp_ms, "pp_tok_s": round(pp_tok_s, 1), "gen_ms": gen_ms,
                "tok_s": tok_s, "avg_acc": acc, "draft_ms": d_ms, "ver_ms": v_ms,
                "max_gap_ms": gap, "rounds": rnds, "prefix_hit": phit, "mode": mode,
            })
            self.sparkline.append({"t": int(ts * 1000), "tok_s": tok_s})
            self.totals["requests"] += 1
            self.totals["prompt_tokens"] += pt
            self.totals["generated_tokens"] += ng
            self.totals["peak_tok_s"] = max(self.totals["peak_tok_s"], tok_s)
        self.logs.extend([
            "[qwen4-sm75] GPU: NVIDIA A100-SXM4-40GB (sm_80, 108 SMs, L2=40.0 MiB, auto prefill_chunk=1296)",
            "[qwen4-sm75] PLE 100% RAM-resident: 10.73 GiB loaded in 0.91 s (12.62 GB/s)",
            "[qwen4-sm75] Loaded repacked GPU weights from .sm75cache (18.49 GiB) in 4.25 s (4.67 GB/s)",
            "[qwen4-sm75] v11 Pillar 0: 100% GPU-Resident 256K KV (2.66 GiB KV fits in 20.48 GiB free VRAM)",
            "[dflash2-sm75] Loaded & repacked in 1.58 s | VRAM=409 MiB (Draft 0.84 ms/rnd)",
            "[qwen4-sm75] Captured T=1 CUDA Graph (363 nodes) + T=2..16 Verify CUDA Graphs",
            "[serve] READY mode=lossless df2=1 prefix_cache_mb=4096 (ui-demo preview)",
        ])

    def stop(self):
        self._stop.set()

    def _poll_gpu_loop(self):
        cmd = [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit,clocks.sm",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                kw = {"stdout": subprocess.PIPE, "stderr": subprocess.DEVNULL, "text": True, "timeout": 2.0}
                if IS_WIN:
                    kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
                p = subprocess.run(cmd, **kw)
                if p.returncode == 0 and p.stdout.strip():
                    parts = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]
                    if len(parts) >= 8:
                        def pf(s):
                            try:
                                return float(s)
                            except ValueError:
                                return 0.0
                        with self.lock:
                            self.gpu = {
                                "available": True,
                                "name": parts[0],
                                "vram_used_mb": pf(parts[1]),
                                "vram_total_mb": pf(parts[2]),
                                "util_pct": pf(parts[3]),
                                "temp_c": pf(parts[4]),
                                "power_w": pf(parts[5]),
                                "power_limit_w": pf(parts[6]),
                                "sm_clock_mhz": pf(parts[7]),
                            }
                            if not self.engine_info["gpu_label"]:
                                self.engine_info["gpu_label"] = parts[0]
            except Exception:
                pass
            self._stop.wait(1.5)

    def ingest_stderr_line(self, line: str):
        clean = line.rstrip("\r\n")
        if not clean:
            return
        with self.lock:
            self.logs.append(clean)
            m = re.search(r"GPU:\s*([^(]+)\((sm_\d+),\s*(\d+)\s*SMs,\s*L2=([0-9.]+)\s*MiB(?:,\s*auto prefill_chunk=(\d+))?", clean)
            if m:
                self.engine_info["gpu_label"] = m.group(1).strip()
                self.engine_info["arch"] = m.group(2)
                self.engine_info["sm_count"] = int(m.group(3))
                self.engine_info["l2_mb"] = float(m.group(4))
                if m.group(5):
                    self.engine_info["prefill_chunk"] = int(m.group(5))
                if not self.engine_info["ptx_path"]:
                    try:
                        cc = int(m.group(2).replace("sm_", ""))
                        self.engine_info["ptx_path"] = f"SM{cc}-WideMMA" if cc >= 80 else "SM75-Turing"
                    except ValueError:
                        pass
                self.load_stage = {"step": 1, "total": 5, "label": "初始化设备与内存映射", "detail": clean}
            m = re.search(r"\[vram-planner\]\s+Tier=([^\s|]+)\s*\|\s*PTX=([^\s|]+).*?kv=([^\s]+)\s+ctx=(\d+)", clean)
            if m:
                self.engine_info["vram_tier"] = m.group(1)
                self.engine_info["ptx_path"] = m.group(2)
                self.engine_info["kv_mode"] = m.group(3)
                self.engine_info["max_ctx"] = int(m.group(4))
            m = re.search(r"mode=([^\s]+).*?kv=([^\s]+)", clean)
            if m:
                self.engine_info["mode_label"] = m.group(1)
                self.engine_info["kv_mode"] = m.group(2)
            m = re.search(r"PLE 100% RAM-resident:\s*([0-9.]+)\s*GiB", clean)
            if m:
                self.engine_info["ple_gib"] = float(m.group(1))
                self.load_stage = {"step": 2, "total": 5, "label": "PLE 查表已常驻内存，正在加载 GPU 权重", "detail": clean}
            m = re.search(r"Loaded repacked GPU weights from \.sm75cache \(([0-9.]+)\s*GiB\)", clean)
            if m:
                self.engine_info["weights_gib"] = float(m.group(1))
                self.load_stage = {"step": 3, "total": 5, "label": "GPU 权重缓存加载完成，正在分配 KV Cache", "detail": clean}
            m = re.search(r"100% GPU-Resident.*?KV \(([0-9.]+)\s*GiB", clean)
            if m:
                self.engine_info["kv_gib"] = float(m.group(1))
            m = re.search(r"Sparse QSA enabled:\s*(K_top=\d+)", clean)
            if m:
                self.engine_info["sparse_qsa"] = f"Quest Dual-32t ({m.group(1)})"
            m = re.search(r"\[dflash2-sm75\] Loaded.*?VRAM=([0-9.]+)\s*MiB", clean)
            if m:
                self.engine_info["dflash2_mib"] = float(m.group(1))
                self.engine_info["dflash2_ready"] = True
                self.load_stage = {"step": 4, "total": 5, "label": "DFlash2 草稿模型就绪，正在捕获 CUDA Graph", "detail": clean}
            m = re.search(r"Captured T=1 CUDA Graph \((\d+)\s*nodes", clean)
            if m:
                self.engine_info["graph_nodes"] = int(m.group(1))
                self.load_stage = {"step": 5, "total": 5, "label": "CUDA Graph 捕获完成，预热中", "detail": clean}

    def mark_ready(self, mode_info: str, df2_ready: bool, prefix_cache_mb: int = None):
        with self.lock:
            self.state = "ready"
            self.ready_at = time.time()
            self.engine_info["dflash2_ready"] = df2_ready
            if prefix_cache_mb is not None:
                self.engine_info["prefix_cache_mb"] = prefix_cache_mb
            self.load_stage = {"step": 5, "total": 5, "label": "引擎就绪", "detail": f"mode={mode_info} df2={int(df2_ready)}"}

    def mark_error(self, msg: str):
        with self.lock:
            self.state = "error"
            self.error_msg = msg
            self.logs.append(f"[server][error] {msg}")

    def begin_gen(self, req_id: str, prompt_tokens: int, draft_mode: str):
        now = time.time()
        with self.lock:
            if self.state != "demo":
                self.state = "generating"
            self.active_gen = {
                "id": req_id,
                "started_at": now,
                "first_tok_at": None,
                "last_sample_at": now,
                "last_sample_toks": 0,
                "prompt_tokens": prompt_tokens,
                "generated_tokens": 0,
                "live_tok_s": 0.0,
                "ttft_ms": 0.0,
                "draft_mode": draft_mode,
                "phase": "prefill",
            }

    def on_token(self):
        now = time.time()
        with self.lock:
            ag = self.active_gen
            if not ag:
                return
            ag["generated_tokens"] += 1
            if ag["first_tok_at"] is None:
                ag["first_tok_at"] = now
                ag["ttft_ms"] = round((now - ag["started_at"]) * 1000.0, 1)
                ag["phase"] = "decode"
                ag["last_sample_at"] = now
                ag["last_sample_toks"] = 1
            else:
                dt = now - ag["last_sample_at"]
                if dt >= 0.20:
                    dn = ag["generated_tokens"] - ag["last_sample_toks"]
                    inst = dn / dt if dt > 0 else 0.0
                    tot_dt = now - ag["first_tok_at"]
                    avg = (ag["generated_tokens"] - 1) / tot_dt if tot_dt > 0 else inst
                    ag["live_tok_s"] = round(avg, 1)
                    ag["last_sample_at"] = now
                    ag["last_sample_toks"] = ag["generated_tokens"]
                    self.sparkline.append({"t": int(now * 1000), "tok_s": round(inst, 1)})

    def finish_gen(self, req_id: str, prompt_tokens: int, stats: dict, draft_mode: str):
        now = time.time()
        with self.lock:
            self.active_gen = None
            if self.state == "generating":
                self.state = "ready"
            n_gen = int(stats.get("n_gen", 0))
            pp_ms = float(stats.get("pp_ms", 0.0))
            gen_ms = float(stats.get("gen_ms", 0.0))
            tok_s = float(stats.get("tok_s", 0.0))
            pp_tok_s = (prompt_tokens / (pp_ms / 1000.0)) if pp_ms > 0 else 0.0
            entry = {
                "id": req_id,
                "ts": now,
                "prompt_tokens": prompt_tokens,
                "n_gen": n_gen,
                "pp_ms": round(pp_ms, 1),
                "pp_tok_s": round(pp_tok_s, 1),
                "gen_ms": round(gen_ms, 1),
                "tok_s": round(tok_s, 1),
                "avg_acc": round(float(stats.get("avg_acc", 1.0)), 2),
                "draft_ms": round(float(stats.get("draft_ms", 0.0)), 2),
                "ver_ms": round(float(stats.get("ver_ms", 0.0)), 2),
                "max_gap_ms": round(float(stats.get("max_gap_ms", 0.0)), 1),
                "rounds": int(stats.get("rounds", 0)),
                "prefix_hit": int(stats.get("prefix_hit", 0)),
                "mode": draft_mode,
            }
            self.history.append(entry)
            if tok_s > 0:
                self.sparkline.append({"t": int(now * 1000), "tok_s": round(tok_s, 1)})
            self.totals["requests"] += 1
            self.totals["prompt_tokens"] += prompt_tokens
            self.totals["generated_tokens"] += n_gen
            self.totals["peak_tok_s"] = round(max(self.totals["peak_tok_s"], tok_s), 1)

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "ts": time.time(),
                "uptime_s": round(time.time() - self.started_at, 1),
                "state": self.state,
                "error_msg": self.error_msg,
                "load_stage": dict(self.load_stage),
                "engine": dict(self.engine_info),
                "gpu": dict(self.gpu),
                "active_gen": dict(self.active_gen) if self.active_gen else None,
                "sparkline": list(self.sparkline),
                "history": list(self.history),
                "totals": dict(self.totals),
                "logs": list(self.logs)[-40:],
            }


class Sm75Worker:
    def __init__(self, args, hub: TelemetryHub):
        self.args = args
        self.hub = hub
        self.lock = threading.Lock()
        self.ready = False
        self.mode_info = "unknown"
        self.df2_ready = False
        self.proc = None
        self.tok = None
        self.is_demo = bool(args.ui_demo)

        if args.crazy:
            self.model_name = "qwen4-35b-a3b-sm75-crazy"
        elif args.extreme:
            self.model_name = "qwen4-35b-a3b-sm75-extreme"
        elif args.turbo:
            self.model_name = "qwen4-35b-a3b-sm75-turbo"
        elif args.w4a8:
            self.model_name = "qwen4-35b-a3b-sm75-w4a8"
        else:
            self.model_name = "qwen4-35b-a3b-sm75"
        self.hub.engine_info["model_name"] = self.model_name

        if self.is_demo:
            self.ready = True
            self.mode_info = "lossless-demo"
            self.df2_ready = True
            return

        self._boot_thread = threading.Thread(target=self._boot_engine, daemon=True)
        self._boot_thread.start()

    def _boot_engine(self):
        try:
            from tokenizers import Tokenizer
            tok_path = resolve_tokenizer_path(self.args)
            if not tok_path or not os.path.isfile(tok_path):
                raise RuntimeError(f"Tokenizer file not found: {tok_path!r} (pass --tokenizer /path/to/tokenizer.json)")
            self.tok = Tokenizer.from_file(tok_path)

            args = self.args
            model_path = args.gguf or args.trunk
            if not model_path or not os.path.isfile(model_path):
                raise RuntimeError(
                    f"Model GGUF not found: {model_path!r} "
                    "(pass --gguf /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)"
                )
            cmd = [
                args.engine,
                "--serve",
                "--gguf", model_path,
                "--draft", args.draft,
                "--draft-cap", str(args.draft_cap),
                "--cursor-cap", str(args.cursor_cap),
                "--draft-conf", str(args.draft_conf),
                "--max-ctx", str(args.max_ctx),
            ]
            if args.ple:
                cmd.extend(["--ple", args.ple])
            if args.no_dflash2:
                cmd.append("--no-dflash2")
            elif args.draft_pack:
                cmd.extend(["--draft-pack", args.draft_pack])
            if args.cache:
                cmd.extend(["--cache", args.cache])
            if args.prefix_cache_mb is not None:
                cmd.extend(["--prefix-cache-mb", str(args.prefix_cache_mb)])
            if args.crazy:
                cmd.append("--crazy")
            if args.crazy_v7:
                cmd.append("--crazy-v7")
            if args.crazy_v6:
                cmd.append("--crazy-v6")
            if args.moe_fwht:
                cmd.append("--moe-fwht")
            if args.moe_edge is not None:
                cmd.extend(["--moe-edge", str(args.moe_edge)])
            if args.turbo:
                cmd.append("--turbo")
            if args.extreme:
                cmd.append("--extreme")
            if args.kv_q8:
                cmd.append("--kv-q8")
            if args.kv_q4:
                cmd.append("--kv-q4")
            if args.qsa_sparse is not None:
                cmd.extend(["--qsa-sparse", str(args.qsa_sparse)])
            if args.qsa_sparse_adapt is not None:
                cmd.extend(["--qsa-sparse-adapt", str(args.qsa_sparse_adapt)])
            if args.qsa_sparse_max is not None:
                cmd.extend(["--qsa-sparse-max", str(args.qsa_sparse_max)])
            if args.pf_sparse is not None:
                cmd.extend(["--pf-sparse", str(args.pf_sparse)])
            if args.prefill_chunk is not None:
                cmd.extend(["--prefill-chunk", str(args.prefill_chunk)])
            if args.tiered_kv is not None:
                cmd.extend(["--tiered-kv", str(args.tiered_kv)])
            if args.ram_budget_gb is not None:
                cmd.extend(["--ram-budget-gb", str(args.ram_budget_gb)])
            if args.cold_exp_ram is not None:
                cmd.extend(["--cold-exp-ram", str(args.cold_exp_ram)])
            if args.no_auto_vram:
                cmd.append("--no-auto-vram")
            if args.vram_cap_gb is not None:
                cmd.extend(["--vram-cap-gb", str(args.vram_cap_gb)])
            if args.prefer_lossless:
                cmd.append("--prefer-lossless")
            if args.no_cpu_moe:
                cmd.append("--no-cpu-moe")
            if args.full_draft_head:
                cmd.append("--full-draft-head")
            if args.moe_iq3:
                cmd.append("--moe-iq3")
            if args.moe_iq3_q2:
                cmd.append("--moe-iq3-q2")
            if args.moe_q2:
                cmd.append("--moe-q2")
            if args.moe_iq2_mixed:
                cmd.append("--moe-iq2-mixed")
            if args.moe_iq2_gu:
                cmd.append("--moe-iq2-gu")
            if args.moe_iq2_mixed_gu:
                cmd.append("--moe-iq2-mixed-gu")
            if args.moe_imatrix:
                cmd.extend(["--moe-imatrix", args.moe_imatrix])
            if args.hot_frac is not None:
                cmd.extend(["--hot-frac", str(args.hot_frac)])
            if args.draft_iq3:
                cmd.append("--draft-iq3")
            if args.gdn_fp16:
                cmd.append("--gdn-fp16")
            if args.core_lm_head:
                cmd.append("--core-lm-head")
            if args.smart_w4:
                cmd.append("--smart-w4")
            if args.iq4_dense:
                cmd.append("--iq4-dense")
            if args.w4_hc:
                cmd.append("--w4-hc")
            if args.w4_lm:
                cmd.append("--w4-lm")
            if args.layer_topk:
                cmd.extend(["--layer-topk", args.layer_topk])
            if args.moe_topk is not None:
                cmd.extend(["--moe-topk", str(args.moe_topk)])
            if args.moe_drop_w is not None:
                cmd.extend(["--moe-drop-w", str(args.moe_drop_w)])
            if args.w4a8:
                cmd.append("--w4a8")
            if args.no_ple_ram:
                cmd.append("--no-ple-ram")

            print(f"[server] Launching engine: {' '.join(cmd)}", flush=True)
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )

            def _pump_stderr():
                for err_line in self.proc.stderr:
                    sys.stderr.write(err_line)
                    sys.stderr.flush()
                    self.hub.ingest_stderr_line(err_line)

            threading.Thread(target=_pump_stderr, daemon=True).start()

            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("qwen4-sm75 exited before READY (check engine logs)")
                line = line.strip()
                if line.startswith("READY"):
                    pc_mb = None
                    for kv in line.split()[1:]:
                        if "=" in kv:
                            k, v = kv.split("=", 1)
                            if k == "mode":
                                self.mode_info = v
                            elif k == "df2":
                                self.df2_ready = (v == "1")
                            elif k == "prefix_cache_mb":
                                try:
                                    pc_mb = int(v)
                                except ValueError:
                                    pass
                    self.ready = True
                    self.hub.mark_ready(self.mode_info, self.df2_ready, pc_mb)
                    print(f"[server] Engine READY ({line})", flush=True)
                    break
        except Exception as e:
            self.hub.mark_error(str(e))
            print(f"[server] ERROR: {e}", file=sys.stderr, flush=True)

    def close(self):
        self.hub.stop()
        try:
            if self.proc and self.proc.poll() is None:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
        except Exception:
            if self.proc:
                self.proc.kill()

    def generate_stream(self, prompt_ids, max_tokens, draft_mode="default", stop_eos=True,
                        temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, repetition_penalty=1.0, seed=None,
                        req_id=None):
        """Yields ('tok', token_id) and finally ('done', stats_dict)."""
        if not self.ready:
            raise RuntimeError("Engine is still loading")
        rid = req_id or f"req-{uuid.uuid4().hex[:8]}"
        eff_mode = self.args.draft if draft_mode == "default" else draft_mode
        eos_csv = ",".join(str(x) for x in EOS_IDS) if stop_eos else "none"
        pids_csv = ",".join(str(x) for x in prompt_ids)
        cmd_line = f"GEN {int(max_tokens)} {draft_mode} {eos_csv} {pids_csv}\n"
        use_sample = (float(temperature) > 0.0) or (float(repetition_penalty) > 1.0 + 1e-6)
        if use_sample and seed is None:
            seed = int(time.time_ns() & 0x7FFFFFFFFFFFFFFF)

        with self.lock:
            self.hub.begin_gen(rid, len(prompt_ids), eff_mode)
            stats = {}
            try:
                if use_sample:
                    samp_line = f"SAMPLE {float(temperature):.6f} {float(top_p):.6f} {int(top_k)} {float(min_p):.6f} {float(repetition_penalty):.6f} {int(seed)}\n"
                    self.proc.stdin.write(samp_line)
                    self.proc.stdin.flush()
                    ack = self.proc.stdout.readline().strip()
                    if ack != "OK":
                        raise RuntimeError(f"SAMPLE command failed: {ack}")
                self.proc.stdin.write(cmd_line)
                self.proc.stdin.flush()
                while True:
                    line = self.proc.stdout.readline()
                    if not line:
                        raise RuntimeError("Engine pipe closed unexpectedly")
                    line = line.strip()
                    if line.startswith("T "):
                        self.hub.on_token()
                        yield ("tok", int(line[2:]))
                    elif line.startswith("DONE "):
                        for kv in line.split()[1:]:
                            if "=" in kv:
                                k, v = kv.split("=", 1)
                                try:
                                    stats[k] = float(v) if "." in v else int(v)
                                except ValueError:
                                    stats[k] = v
                        yield ("done", stats)
                        break
                    elif line.startswith("ERR "):
                        raise RuntimeError(line[4:])
            finally:
                self.hub.finish_gen(rid, len(prompt_ids), stats, eff_mode)


class IncrementalDecoder:
    """UTF-8-safe incremental BPE token decoder (no broken multi-byte glyphs)."""
    def __init__(self, tok):
        self.tok = tok
        self.ids = []
        self.emitted = ""

    def push(self, tid: int) -> str:
        self.ids.append(tid)
        full = self.tok.decode(self.ids, skip_special_tokens=False)
        if full.endswith("\ufffd"):
            return ""
        delta = full[len(self.emitted):]
        self.emitted = full
        return delta

    def flush(self) -> str:
        full = self.tok.decode(self.ids, skip_special_tokens=False)
        delta = full[len(self.emitted):]
        self.emitted = full
        return delta


class MonitorHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def make_handler(worker: Sm75Worker, hub: TelemetryHub, shutdown_event: threading.Event):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            # Silence high-frequency telemetry polling from cluttering terminal logs
            if args and isinstance(args[0], str) and ("/api/status" in args[0] or "/api/events" in args[0]):
                return
            sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, path: pathlib.Path):
            if not path.is_file():
                self._send_json(404, {"error": f"console UI missing: {path}"})
                return
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            route = self.path.split("?", 1)[0]
            if route in ("/", "/console", "/index.html"):
                self._send_html(WEB_CONSOLE_PATH)
            elif route == "/api/status":
                self._send_json(200, hub.snapshot())
            elif route == "/api/events":
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                try:
                    while not shutdown_event.is_set():
                        snap = hub.snapshot()
                        payload = f"data: {json.dumps(snap, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(payload)
                        self.wfile.flush()
                        shutdown_event.wait(0.35 if snap["active_gen"] else 1.2)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return
            elif route == "/health":
                self._send_json(200, {
                    "status": "ok" if worker.ready else hub.state,
                    "model": worker.model_name,
                    "mode": worker.mode_info,
                    "dflash2": worker.df2_ready,
                })
            elif route == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": worker.model_name,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "qwen4-sm75",
                    }],
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": f"bad json: {e}"})
                return

            if not worker.ready:
                self._send_json(503, {"error": f"Engine is not ready yet (state={hub.state})."})
                return

            route = self.path.split("?", 1)[0]
            if route == "/v1/chat/completions":
                if worker.is_demo:
                    self._handle_demo_chat(req)
                else:
                    self._handle_chat(req)
            elif route == "/v1/completions":
                self._handle_completion(req)
            else:
                self._send_json(404, {"error": "not found"})

        def _handle_demo_chat(self, req):
            messages = req.get("messages", [])
            stream = bool(req.get("stream", False))
            enable_thinking = bool(req.get("enable_thinking", True))
            draft_mode = str(req.get("draft_mode", "hybrid"))
            req_max = int(req.get("max_tokens") or req.get("max_completion_tokens") or 0)
            demo_ctx = int(hub.engine_info.get("max_ctx") or worker.args.max_ctx or 262144)
            eff_max = req_max if req_max > 0 else demo_ctx
            temperature = float(req.get("temperature", 0.0) or 0.0)
            top_p = float(req.get("top_p", 1.0) if req.get("top_p") is not None else 1.0)
            top_k = int(req.get("top_k", 0) or 0)
            min_p = float(req.get("min_p", 0.0) or 0.0)
            rep_pen = float(req.get("repetition_penalty", 1.0) if req.get("repetition_penalty") is not None else 1.0)
            cid = f"chatcmpl-{uuid.uuid4().hex[:10]}"
            created = int(time.time())
            user_text = ""
            for m in reversed(messages):
                if m.get("role") == "user":
                    user_text = str(m.get("content", ""))
                    break
            prompt_tokens = max(24, len(user_text) * 2)
            think_chunks = [
                f"检查当前引擎配置：UD-IQ4_XS 无损权重，262K Q8_0 全显存 KV，最大输出上限 {eff_max:,} tokens，",
                f"采样参数 Temp={temperature:.2f} / Top-P={top_p:.2f} / Top-K={top_k} / Min-P={min_p:.2f} / Rep={rep_pen:.2f}，",
                "DFlash2 单轮 0.84 ms，准备返回清晰简洁的演示回复。"
            ] if enable_thinking else []
            ans_chunks = [
                "当前运行在 UI 演示模式（未占用本地 GPU 显存）。\n\n",
                f"本次请求参数已完整透传：最大输出 {eff_max:,} tokens · 模式 {draft_mode} · Temp {temperature:.2f} · Top-P {top_p:.2f} · Top-K {top_k}。\n",
                "实际启动 server.py 接入 qwen4-sm75 后，这里会直接流式输出 Qwen4-35B-A3B 的真实思考过程与正文，",
                "同时实时刷新吞吐波形图、DFlash2 推测接受率（avg_acc）、显存占用与请求历史。"
            ]

            hub.begin_gen(cid, prompt_tokens, draft_mode)
            t0 = time.time()
            n_gen = 0
            if stream:
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                client_gone = False
                def send_sse(payload):
                    nonlocal client_gone
                    if client_gone:
                        return
                    try:
                        self.wfile.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        client_gone = True

                time.sleep(0.08)
                for chunk in think_chunks:
                    if client_gone:
                        break
                    for _ in chunk:
                        n_gen += 1
                        hub.on_token()
                    send_sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": worker.model_name,
                              "choices": [{"index": 0, "delta": {"reasoning_content": chunk}, "finish_reason": None}]})
                    time.sleep(0.12)
                for chunk in ans_chunks:
                    if client_gone:
                        break
                    for _ in chunk:
                        n_gen += 1
                        hub.on_token()
                    send_sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": worker.model_name,
                              "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}]})
                    time.sleep(0.14)
                gen_ms = max(120.0, (time.time() - t0) * 1000.0)
                tok_s = 378.4 if draft_mode != "none" else 181.2
                stats = {"n_gen": n_gen, "pp_ms": 34.2, "gen_ms": round(gen_ms, 1), "tok_s": tok_s,
                         "rounds": max(1, n_gen // 4), "avg_acc": 3.64 if draft_mode != "none" else 1.0,
                         "draft_ms": 0.84 if draft_mode != "none" else 0.0, "ver_ms": 7.96, "max_gap_ms": 14.9, "prefix_hit": 0}
                hub.finish_gen(cid, prompt_tokens, stats, draft_mode)
                if not client_gone:
                    send_sse({
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": worker.model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": n_gen, "total_tokens": prompt_tokens + n_gen},
                        "timings": stats,
                    })
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        pass
                return

            stats = {"n_gen": 96, "pp_ms": 34.2, "gen_ms": 254.0, "tok_s": 378.0, "rounds": 27, "avg_acc": 3.56,
                     "draft_ms": 0.84, "ver_ms": 7.96, "max_gap_ms": 14.9, "prefix_hit": 0}
            hub.finish_gen(cid, prompt_tokens, stats, draft_mode)
            self._send_json(200, {
                "id": cid, "object": "chat.completion", "created": created, "model": worker.model_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "reasoning_content": "".join(think_chunks), "content": "".join(ans_chunks)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 96, "total_tokens": prompt_tokens + 96},
                "timings": stats,
            })

        def _handle_chat(self, req):
            messages = req.get("messages", [])
            req_max = req.get("max_tokens")
            if req_max is None:
                req_max = req.get("max_completion_tokens")
            stream = bool(req.get("stream", False))
            enable_thinking = bool(req.get("enable_thinking", True))
            reasoning_effort = req.get("reasoning_effort") or None
            draft_mode = str(req.get("draft_mode", "default"))
            stop_eos = not bool(req.get("ignore_eos", False))
            temperature = float(req.get("temperature", 0.0) or 0.0)
            top_p = float(req.get("top_p", 1.0) if req.get("top_p") is not None else 1.0)
            top_k = int(req.get("top_k", 0) or 0)
            min_p = float(req.get("min_p", 0.0) or 0.0)
            repetition_penalty = float(req.get("repetition_penalty", 1.0) if req.get("repetition_penalty") is not None else 1.0)
            seed = req.get("seed", None)

            prompt_str = render_chat_prompt(messages, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort)
            prompt_ids = worker.tok.encode(prompt_str, add_special_tokens=False).ids
            if not prompt_ids:
                self._send_json(400, {"error": "empty prompt"})
                return
            rem_ctx = max(1, int(worker.args.max_ctx) - len(prompt_ids) - 1)
            if req_max is None or int(req_max) <= 0:
                max_tokens = rem_ctx
            else:
                max_tokens = min(int(req_max), rem_ctx)

            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            in_think = enable_thinking
            dec_think = IncrementalDecoder(worker.tok)
            dec_ans = IncrementalDecoder(worker.tok)

            if stream:
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                client_gone = False
                def send_sse(payload):
                    nonlocal client_gone
                    if client_gone:
                        return
                    try:
                        data = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(data)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        client_gone = True

                stats = {}
                hit_eos = False
                for kind, val in worker.generate_stream(prompt_ids, max_tokens, draft_mode=draft_mode, stop_eos=stop_eos,
                                                        temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                                                        repetition_penalty=repetition_penalty, seed=seed, req_id=cid):
                    if kind == "tok":
                        if val in EOS_IDS:
                            hit_eos = True
                            continue
                        if val == THINK_OPEN_ID:
                            in_think = True
                            continue
                        if val == THINK_CLOSE_ID:
                            rem = dec_think.flush()
                            if rem:
                                send_sse({
                                    "id": cid, "object": "chat.completion.chunk", "created": created,
                                    "model": worker.model_name,
                                    "choices": [{"index": 0, "delta": {"reasoning_content": rem}, "finish_reason": None}],
                                })
                            in_think = False
                            continue
                        if in_think:
                            txt = dec_think.push(val)
                            if txt:
                                send_sse({
                                    "id": cid, "object": "chat.completion.chunk", "created": created,
                                    "model": worker.model_name,
                                    "choices": [{"index": 0, "delta": {"reasoning_content": txt}, "finish_reason": None}],
                                })
                        else:
                            txt = dec_ans.push(val)
                            if txt:
                                send_sse({
                                    "id": cid, "object": "chat.completion.chunk", "created": created,
                                    "model": worker.model_name,
                                    "choices": [{"index": 0, "delta": {"content": txt}, "finish_reason": None}],
                                })
                    elif kind == "done":
                        stats = val

                rem = dec_ans.flush() if not in_think else dec_think.flush()
                if rem:
                    field = "reasoning_content" if in_think else "content"
                    send_sse({
                        "id": cid, "object": "chat.completion.chunk", "created": created,
                        "model": worker.model_name,
                        "choices": [{"index": 0, "delta": {field: rem}, "finish_reason": None}],
                    })

                finish = "stop" if hit_eos else "length"
                send_sse({
                    "id": cid, "object": "chat.completion.chunk", "created": created,
                    "model": worker.model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": int(stats.get("n_gen", 0)),
                        "total_tokens": len(prompt_ids) + int(stats.get("n_gen", 0)),
                    },
                    "timings": stats,
                })
                if not client_gone:
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        pass
                return

            stats = {}
            hit_eos = False
            for kind, val in worker.generate_stream(prompt_ids, max_tokens, draft_mode=draft_mode, stop_eos=stop_eos,
                                                    temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                                                    repetition_penalty=repetition_penalty, seed=seed, req_id=cid):
                if kind == "tok":
                    if val in EOS_IDS:
                        hit_eos = True
                        continue
                    if val == THINK_OPEN_ID:
                        in_think = True
                        continue
                    if val == THINK_CLOSE_ID:
                        dec_think.flush()
                        in_think = False
                        continue
                    if in_think:
                        dec_think.push(val)
                    else:
                        dec_ans.push(val)
                elif kind == "done":
                    stats = val

            dec_think.flush()
            dec_ans.flush()
            msg = {"role": "assistant", "content": dec_ans.emitted.lstrip("\n")}
            if dec_think.emitted:
                msg["reasoning_content"] = dec_think.emitted.strip("\n")
            self._send_json(200, {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": worker.model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": "stop" if hit_eos else "length"}],
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": int(stats.get("n_gen", 0)),
                    "total_tokens": len(prompt_ids) + int(stats.get("n_gen", 0)),
                },
                "timings": stats,
            })

        def _handle_completion(self, req):
            prompt = str(req.get("prompt", ""))
            max_tokens = int(req.get("max_tokens", 128))
            draft_mode = str(req.get("draft_mode", "default"))
            stop_eos = not bool(req.get("ignore_eos", False))
            temperature = float(req.get("temperature", 0.0) or 0.0)
            top_p = float(req.get("top_p", 1.0) if req.get("top_p") is not None else 1.0)
            top_k = int(req.get("top_k", 0) or 0)
            min_p = float(req.get("min_p", 0.0) or 0.0)
            repetition_penalty = float(req.get("repetition_penalty", 1.0) if req.get("repetition_penalty") is not None else 1.0)
            seed = req.get("seed", None)
            prompt_ids = worker.tok.encode(prompt, add_special_tokens=False).ids
            dec = IncrementalDecoder(worker.tok)
            cid = f"cmpl-{uuid.uuid4().hex[:12]}"
            stats = {}
            hit_eos = False
            for kind, val in worker.generate_stream(prompt_ids, max_tokens, draft_mode=draft_mode, stop_eos=stop_eos,
                                                    temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                                                    repetition_penalty=repetition_penalty, seed=seed, req_id=cid):
                if kind == "tok":
                    if val in EOS_IDS:
                        hit_eos = True
                        continue
                    dec.push(val)
                elif kind == "done":
                    stats = val
            dec.flush()
            self._send_json(200, {
                "id": cid,
                "object": "text_completion",
                "created": int(time.time()),
                "model": worker.model_name,
                "choices": [{"index": 0, "text": dec.emitted, "finish_reason": "stop" if hit_eos else "length"}],
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": int(stats.get("n_gen", 0)),
                    "total_tokens": len(prompt_ids) + int(stats.get("n_gen", 0)),
                },
                "timings": stats,
            })

    return Handler


def can_open_browser() -> bool:
    if IS_WIN or sys.platform == "darwin":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def main():
    ap = argparse.ArgumentParser(description="OpenAI-compatible server + monitor console for Qwen4-35B-A3B engine")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--engine", default=DEFAULT_ENGINE)
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--gguf", default=None, help="Standard Unsloth/llama.cpp Qwen4 GGUF (auto-detects -00002-of-00002.gguf PLE)")
    ap.add_argument("--trunk", default=DEFAULT_TRUNK)
    ap.add_argument("--ple", default=DEFAULT_PLE)
    ap.add_argument("--draft-pack", default=DEFAULT_DRAFT_PACK)
    ap.add_argument("--draft", default="hybrid", choices=["none", "dflash2", "cursor", "hybrid"])
    ap.add_argument("--draft-cap", type=int, default=8)
    ap.add_argument("--cursor-cap", type=int, default=16)
    ap.add_argument("--draft-conf", type=float, default=0.35)
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--prefix-cache-mb", type=int, default=2048)
    ap.add_argument("--crazy", action="store_true")
    ap.add_argument("--crazy-v7", action="store_true")
    ap.add_argument("--crazy-v6", action="store_true")
    ap.add_argument("--moe-fwht", action="store_true")
    ap.add_argument("--moe-edge", type=int, default=None)
    ap.add_argument("--turbo", action="store_true")
    ap.add_argument("--extreme", action="store_true")
    ap.add_argument("--kv-q8", action="store_true")
    ap.add_argument("--kv-q4", action="store_true")
    ap.add_argument("--qsa-sparse", type=int, default=None)
    ap.add_argument("--qsa-sparse-adapt", type=int, default=None)
    ap.add_argument("--qsa-sparse-max", type=int, default=None)
    ap.add_argument("--pf-sparse", type=int, default=None)
    ap.add_argument("--prefill-chunk", type=int, default=None)
    ap.add_argument("--tiered-kv", type=int, default=None)
    ap.add_argument("--ram-budget-gb", type=int, default=None)
    ap.add_argument("--no-dflash2", action="store_true")
    ap.add_argument("--cold-exp-ram", type=int, default=None)
    ap.add_argument("--no-auto-vram", action="store_true", help="Disable V20 Auto-VRAM Planner")
    ap.add_argument("--vram-cap-gb", type=float, default=None, help="Simulate smaller VRAM cap in GiB (e.g. 12 or 16)")
    ap.add_argument("--prefer-lossless", action="store_true", help="Prefer Lossless + CPU cold offload over IQ3_S on 12 GB GPUs")
    ap.add_argument("--no-cpu-moe", action="store_true", help="Disable v9.5 CPU AVX-VNNI co-exec and force legacy GPU UVA cold experts")
    ap.add_argument("--full-draft-head", action="store_true")
    ap.add_argument("--moe-iq3", action="store_true")
    ap.add_argument("--moe-iq3-q2", action="store_true")
    ap.add_argument("--moe-q2", action="store_true")
    ap.add_argument("--moe-iq2-mixed", action="store_true")
    ap.add_argument("--moe-iq2-gu", action="store_true")
    ap.add_argument("--moe-iq2-mixed-gu", action="store_true")
    ap.add_argument("--moe-imatrix", default=None)
    ap.add_argument("--hot-frac", type=float, default=None)
    ap.add_argument("--draft-iq3", action="store_true")
    ap.add_argument("--gdn-fp16", action="store_true")
    ap.add_argument("--core-lm-head", action="store_true")
    ap.add_argument("--smart-w4", action="store_true")
    ap.add_argument("--iq4-dense", action="store_true")
    ap.add_argument("--w4-hc", action="store_true")
    ap.add_argument("--w4-lm", action="store_true")
    ap.add_argument("--layer-topk", default=None)
    ap.add_argument("--moe-topk", type=int, default=None)
    ap.add_argument("--moe-drop-w", type=float, default=None)
    ap.add_argument("--w4a8", action="store_true")
    ap.add_argument("--no-ple-ram", action="store_true")
    ap.add_argument("--open-ui", dest="open_ui", action="store_true", default=True, help="Automatically open the web monitor console in default browser")
    ap.add_argument("--no-ui", dest="open_ui", action="store_false", help="Do not auto-open browser on startup")
    ap.add_argument("--ui-demo", action="store_true", help="Start web monitor console in zero-GPU preview mode (no model loaded)")
    args = ap.parse_args()

    shutdown_event = threading.Event()
    hub = TelemetryHub(args, model_name="qwen4-35b-a3b-sm75", is_demo=args.ui_demo)
    worker = Sm75Worker(args, hub)
    httpd = MonitorHTTPServer((args.host, args.port), make_handler(worker, hub, shutdown_event))

    open_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    console_url = f"http://{open_host}:{args.port}/"
    print(f"[server] Console UI : {console_url}", flush=True)
    print(f"[server] OpenAI API : {console_url}v1/chat/completions  (model={worker.model_name}, draft={args.draft})", flush=True)

    if args.open_ui and can_open_browser():
        def _open_later():
            time.sleep(0.6)
            try:
                webbrowser.open(console_url)
            except Exception:
                pass
        threading.Thread(target=_open_later, daemon=True).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[server] Shutting down...", flush=True)
    finally:
        shutdown_event.set()
        httpd.server_close()
        worker.close()


if __name__ == "__main__":
    main()
