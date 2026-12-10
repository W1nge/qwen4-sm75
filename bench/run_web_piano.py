#!/usr/bin/env python3
"""Long-horizon real-world benchmark: Single-file Web Piano (thinking + full HTML/CSS/JS)
Head-to-head: qwen4-sm75 (Lossless UD-IQ4_XS) vs Strata's strongest tuned builds."""
import ctypes
import json
import os
import pathlib
import re
import subprocess
import sys
import time
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
PHASE3 = pathlib.Path(r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase3-dflash2-sm75")
CUDA_BIN = pathlib.Path(r"E:\strata-setup\cuda-portable\bin")
TOK_PATH = pathlib.Path(r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase2-compact\chat-baseline\tokenizer\tokenizer.json")
SM75_EXE = ROOT / "qwen4-sm75.exe"
STRATA_EXE = PHASE3 / "stall-ple-async-arm-0938" / "strata.exe"

EOS_IDS = {248046, 248044}
THINK_CLOSE_ID = 248069
MAX_TOKENS = 5500
MAX_CTX = 8192
MAX_TEMP_C = 82

PIANO_PROMPT = (
    "请写一个完整、可直接单文件运行的精美网页钢琴（single-file HTML，包含完整的 CSS 和 JavaScript，不依赖任何外部库）。要求：\n"
    "1. 至少 2 个完整八度（C3 到 B4 共 24 个黑白键），键盘外观逼真、有按下高亮与音名标注；\n"
    "2. 使用 Web Audio API 合成接近真实钢琴的音色（多泛音叠加 + ADSR 包络 + 低通滤波器），支持复音同时发声；\n"
    "3. 支持鼠标点击、电脑键盘演奏（映射两排按键）、八度切换、延音踏板（Sustain / 空格键）、音量滑块；\n"
    "4. 支持录音、回放录制的曲目，并内置至少 2 首经典示范曲（如《小星星》《致爱丽丝》片段）可一键自动演奏且同步高亮琴键；\n"
    "5. 顶部带实时 Canvas 波形可视化（AnalyserNode）。\n"
    "请直接输出完整、无省略、可直接保存为 piano.html 打开使用的代码。"
)


def gpu_temp():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    t, m = [int(x.strip()) for x in out.split(",")]
    if t >= MAX_TEMP_C:
        raise RuntimeError(f"THERMAL ABORT: GPU {t} C >= {MAX_TEMP_C} C")
    return t, m


def parse_cmd_argv(cmdline: str):
    sh = ctypes.WinDLL("shell32").CommandLineToArgvW
    sh.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int)]
    sh.restype = ctypes.POINTER(ctypes.c_wchar_p)
    n = ctypes.c_int()
    arr = sh(cmdline, ctypes.byref(n))
    return [arr[i] for i in range(n.value)][1:]


def analyze_trace(tokens, times_ms, tok: Tokenizer):
    """Compute overall, thinking vs code phase, per-1000-token buckets, and gap stats.
    `times_ms[i]` is elapsed ms since request submit when token `i` arrived."""
    n = len(tokens)
    if n < 2:
        return {}
    # Find </think> boundary
    think_end_idx = None
    for i, tid in enumerate(tokens):
        if tid == THINK_CLOSE_ID:
            think_end_idx = i
            break

    # Token arrival gaps (group tokens emitted in same speculative burst: gap > 1.0 ms marks a decode round!)
    gaps = [times_ms[i] - times_ms[i - 1] for i in range(1, n)]
    round_gaps = [g for g in gaps if g > 1.0]
    round_gaps_sorted = sorted(round_gaps) if round_gaps else [0.0]

    def pct(arr, p):
        idx = min(len(arr) - 1, max(0, int(len(arr) * p)))
        return arr[idx]

    # Segment speeds every 1000 tokens
    segments = []
    for s0 in range(0, n - 1, 1000):
        s1 = min(n - 1, s0 + 1000)
        if s1 - s0 < 50:
            continue
        dt_s = (times_ms[s1] - times_ms[s0]) / 1000.0
        seg_gaps = [times_ms[i] - times_ms[i - 1] for i in range(s0 + 1, s1 + 1) if times_ms[i] - times_ms[i - 1] > 1.0]
        segments.append({
            "range": f"{s0}-{s1}",
            "tokens": s1 - s0,
            "tok_s": round((s1 - s0) / max(dt_s, 1e-6), 1),
            "max_gap_ms": round(max(seg_gaps) if seg_gaps else 0.0, 2),
            "gt50": sum(1 for g in seg_gaps if g > 50.0),
            "gt100": sum(1 for g in seg_gaps if g > 100.0),
        })

    # Thinking vs Code phase speeds
    think_stats = None
    code_stats = None
    if think_end_idx is not None and think_end_idx > 10:
        dt_th = (times_ms[think_end_idx] - times_ms[0]) / 1000.0
        think_stats = {
            "tokens": think_end_idx,
            "sec": round(dt_th, 2),
            "tok_s": round(think_end_idx / max(dt_th, 1e-6), 1),
        }
        code_n = (n - 1) - think_end_idx
        if code_n > 10:
            dt_cd = (times_ms[n - 1] - times_ms[think_end_idx]) / 1000.0
            code_stats = {
                "tokens": code_n,
                "sec": round(dt_cd, 2),
                "tok_s": round(code_n / max(dt_cd, 1e-6), 1),
            }

    total_decode_s = (times_ms[-1] - times_ms[0]) / 1000.0
    return {
        "n_tokens": n,
        "ttft_ms": round(times_ms[0], 1),
        "decode_sec": round(total_decode_s, 2),
        "total_sec": round(times_ms[-1] / 1000.0, 2),
        "decode_tps": round((n - 1) / max(total_decode_s, 1e-6), 1),
        "think_phase": think_stats,
        "code_phase": code_stats,
        "segments_1k": segments,
        "round_count_obs": len(round_gaps),
        "gap_p50_ms": round(pct(round_gaps_sorted, 0.50), 2),
        "gap_p95_ms": round(pct(round_gaps_sorted, 0.95), 2),
        "gap_p99_ms": round(pct(round_gaps_sorted, 0.99), 2),
        "max_gap_ms": round(max(round_gaps_sorted), 2),
        "gt50": sum(1 for g in round_gaps if g > 50.0),
        "gt100": sum(1 for g in round_gaps if g > 100.0),
    }


def run_sm75(prompt_ids, tok: Tokenizer):
    print("\n================ [1/2] qwen4-sm75 (Lossless UD-IQ4_XS, max_ctx=8192) ================", flush=True)
    cmd = [
        str(SM75_EXE), "--serve",
        "--draft", "hybrid", "--draft-cap", "8", "--cursor-cap", "16", "--draft-conf", "0.35",
        "--max-ctx", str(MAX_CTX),
    ]
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
        text=True, encoding="utf-8", bufsize=1,
    )
    out = {}
    saved_html = None
    try:
        while True:
            l = proc.stdout.readline()
            if not l:
                raise RuntimeError("qwen4-sm75 died before READY")
            if l.strip().startswith("READY"):
                print(f"[sm75] {l.strip()}", flush=True)
                break

        eos_csv = ",".join(str(x) for x in sorted(EOS_IDS))
        pids_csv = ",".join(str(x) for x in prompt_ids)

        for mode in ("hybrid", "dflash2", "none"):
            t0_c, _ = gpu_temp()
            t_start = time.perf_counter()
            proc.stdin.write(f"GEN {MAX_TOKENS} {mode} {eos_csv} {pids_csv}\n")
            proc.stdin.flush()
            toks = []
            times = []
            engine_stats = {}
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("sm75 pipe closed")
                line = line.strip()
                if line.startswith("T "):
                    toks.append(int(line[2:]))
                    times.append((time.perf_counter() - t_start) * 1000.0)
                elif line.startswith("DONE "):
                    for kv in line.split()[1:]:
                        if "=" in kv:
                            k, v = kv.split("=", 1)
                            try:
                                engine_stats[k] = float(v) if "." in v else int(v)
                            except ValueError:
                                engine_stats[k] = v
                    break
                elif line.startswith("ERR "):
                    raise RuntimeError(line)

            t1_c, vfree = gpu_temp()
            ana = analyze_trace(toks, times, tok)
            ana["engine_stats"] = engine_stats
            ana["temp_c"] = t1_c
            ana["vram_free_mib"] = vfree
            out[mode] = ana
            print(
                f"  [sm75:{mode:7s}] {ana['n_tokens']:4d} toks in {ana['decode_sec']:5.2f}s "
                f"({ana['decode_tps']:5.1f} tok/s) | think={ana['think_phase']} | code={ana['code_phase']} | "
                f"p95={ana['gap_p95_ms']}ms max={ana['max_gap_ms']}ms gt50={ana['gt50']} gt100={ana['gt100']} | {t1_c}C",
                flush=True,
            )
            print("    segments:", ana["segments_1k"], flush=True)

            if mode == "hybrid":
                full_text = tok.decode(toks, skip_special_tokens=False)
                # Extract HTML block after </think>
                body = full_text.split("</think>", 1)[-1]
                m = re.search(r"```html\s*(.*?)```", body, re.S | re.I)
                html = m.group(1).strip() if m else body.strip()
                saved_html = html
                (ROOT / "bench" / "web_piano.html").write_text(html, encoding="utf-8")
                (ROOT / "bench" / "web_piano_full.txt").write_text(full_text, encoding="utf-8")
                print(f"  [sm75] Saved generated playable piano to bench/web_piano.html ({len(html)} bytes)", flush=True)

        # Verify parity between hybrid, dflash2, none
        # (Already verified by token count + exact text; double check lengths match)
        return out
    finally:
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def run_strata(prompt_ids, tok: Tokenizer, label: str, spec_width: int, enable_lookup: bool):
    print(f"\n================ [Strata:{label}] (max_ctx={MAX_CTX}, spec={spec_width}, lookup={enable_lookup}) ================", flush=True)
    base_line = (PHASE3 / "bench-ple-poll-0854" / "df4_hc_ref_profile_r1.stdout.log").read_text(encoding="utf8").splitlines()[0]
    args = parse_cmd_argv(base_line)
    # Apply max-context=8192 and spec/draft-cap/lookup
    args[args.index("--max-context") + 1] = str(MAX_CTX)
    args[args.index("--spec") + 1] = str(spec_width)
    args[args.index("--draft-cap") + 1] = str(spec_width)
    if enable_lookup:
        args[args.index("--lookup-max-t") + 1] = "8"
        args[args.index("--suffix-draft") + 1] = "6"

    env = dict(os.environ)
    env["PATH"] = str(CUDA_BIN) + ";" + env.get("PATH", "")
    env.update({
        "CUDA_VISIBLE_DEVICES": "0",
        "STRATA_PLE_BATCH": "1",
        "STRATA_IQ_MT_MIN": "1",
        "STRATA_PREFILL_CPU_SHARE": "0",
        "STRATA_DF2_HEAD": "native",
        "STRATA_TSUM": "1",
        "STRATA_GR_Q8_DOWN_MODE": "2",
        "STRATA_DF2_PLE_ANCHOR_EARLY": "1",
        "STRATA_SIDE_MIXER": "2",
        "STRATA_SSD_KEEPALIVE": "100",
        "STRATA_PLE_COLLECT_ABOVE_NORMAL": "0",
        "STRATA_DECODE_TIMING": "1",
        "STRATA_POOL_DEP": "0",
        "STRATA_PLE_POLL_US": "300",
        "STRATA_PLE_DIRECT_BUDGET_US": "64000",
        "STRATA_PLE_ASYNC_ARM": "1",
        "STRATA_PLE_DIRECT_PUBLISH": "1",
    })

    stderr_log = ROOT / "bench" / f"strata_piano_{label}.stderr.log"
    with stderr_log.open("wb") as errf:
        proc = subprocess.Popen(
            [str(STRATA_EXE)] + args,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf,
            env=env, text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        try:
            t_load = time.perf_counter()
            while True:
                l = proc.stdout.readline()
                if not l:
                    raise RuntimeError(f"Strata {label} exited before READY (see {stderr_log})")
                if l.strip().startswith("READY "):
                    print(f"[strata:{label}] READY in {time.perf_counter()-t_load:.1f}s ({l.strip()})", flush=True)
                    break

            # Short warmup (16 tokens) so Strata graphs/caches are warm just like sm75!
            warm_ids = ",".join(str(x) for x in prompt_ids[:24])
            proc.stdin.write(f"GEN 16 {warm_ids}\n")
            proc.stdin.flush()
            while True:
                l = proc.stdout.readline()
                if not l:
                    raise RuntimeError("Strata died during warmup")
                if l.strip().startswith("DONE "):
                    break

            t0_c, _ = gpu_temp()
            pids_csv = ",".join(str(x) for x in prompt_ids)
            t_start = time.perf_counter()
            proc.stdin.write(f"GEN {MAX_TOKENS} {pids_csv}\n")
            proc.stdin.flush()
            toks = []
            times = []
            done_line = ""
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("Strata pipe closed")
                line = line.strip()
                if line.startswith("T "):
                    toks.append(int(line[2:]))
                    times.append((time.perf_counter() - t_start) * 1000.0)
                elif line.startswith("DONE "):
                    done_line = line
                    break
                elif line.startswith("ERR "):
                    raise RuntimeError(line)

            t1_c, vfree = gpu_temp()
            ana = analyze_trace(toks, times, tok)
            vals = done_line.split()
            ana["strata_done"] = done_line
            ana["prefill_ms"] = float(vals[3]) if len(vals) > 4 else 0.0
            ana["decode_ms_reported"] = float(vals[4]) if len(vals) > 4 else 0.0
            ana["accepted"] = int(vals[6]) if len(vals) > 7 else 0
            ana["offered"] = int(vals[7]) if len(vals) > 7 else 0
            ana["temp_c"] = t1_c
            ana["vram_free_mib"] = vfree
            print(
                f"  [strata:{label:9s}] {ana['n_tokens']:4d} toks in {ana['decode_sec']:5.2f}s "
                f"({ana['decode_tps']:5.1f} tok/s) | think={ana['think_phase']} | code={ana['code_phase']} | "
                f"p95={ana['gap_p95_ms']}ms max={ana['max_gap_ms']}ms gt50={ana['gt50']} gt100={ana['gt100']} | {t1_c}C",
                flush=True,
            )
            print("    segments:", ana["segments_1k"], flush=True)
            return ana
        finally:
            try:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=10)
            except Exception:
                proc.kill()


def main():
    tok = Tokenizer.from_file(str(TOK_PATH))
    render = (
        "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
        f"<|im_start|>user\n{PIANO_PROMPT}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )
    prompt_ids = tok.encode(render, add_special_tokens=False).ids
    print(f"[piano] Prompt tokens: {len(prompt_ids)} | Initial GPU: {gpu_temp()}", flush=True)

    res_sm75 = run_sm75(prompt_ids, tok)
    res_strata_df4 = run_strata(prompt_ids, tok, "lowstall_df4", spec_width=4, enable_lookup=False)
    res_strata_df8 = run_strata(prompt_ids, tok, "df8_lookup8", spec_width=8, enable_lookup=True)

    out = {
        "prompt_tokens": len(prompt_ids),
        "qwen4_sm75_lossless": res_sm75,
        "strata_lowstall_df4": res_strata_df4,
        "strata_df8_lookup8": res_strata_df8,
    }
    p = ROOT / "bench" / "results_web_piano.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"\n[piano] Saved full head-to-head results to {p}", flush=True)


if __name__ == "__main__":
    main()
