#!/usr/bin/env python3
"""Controlled thermal-safe benchmark of Lossless v2 optimizations (Phase 1+2+3) vs v1 & Strata."""
import json
import pathlib
import subprocess
import sys
import time
from tokenizers import Tokenizer

ROOT = pathlib.Path(r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\qwen4-sm75")
ENGINE = ROOT / "qwen4-sm75.exe"
TOK_PATH = pathlib.Path(r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase2-compact\chat-baseline\tokenizer\tokenizer.json")
BOLD_PROFILE_DIR = pathlib.Path(r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase3-dflash2-sm75\bench-bold-profile")
BOLD_LOOKUP_DIR = pathlib.Path(r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase3-dflash2-sm75\bench-bold-lookup")

MAX_TEMP_C = 82

PIANO_PROMPT = (
    "请写一个完整的、可直接保存为单文件 HTML 并在浏览器中运行的高品质网页钢琴（Web Piano），要求：\n"
    "1. 纯原生 HTML/CSS/JavaScript，不依赖任何外部 CDN 或音频文件，使用 Web Audio API 合成逼真的钢琴音色"
    "（含基频+多阶泛音、ADSR 包络、低通滤波器动态亮度、击弦瞬态噪声、延音踏板 Sustain 与简易混响）；\n"
    "2. 完整的 3 个八度（C3-C6，37 键，黑白键比例真实美观），支持鼠标点击、滑动演奏、多键同时发声（Polyphony），"
    "并完整映射电脑键盘按键且在琴键上标注键位与音名；\n"
    "3. 实时波形/频谱可视化（Canvas），支持切换 3 种音色（三角钢琴 / 电钢琴 / 合成器）、调节音量、混响、八度偏移和延音踏板；\n"
    "4. 内置录音与回放功能（记录音符与时间戳并可一键重放），以及 3 首可一键自动演奏/跟弹高亮的内置经典曲目（如小星星、欢乐颂、卡农片段）；\n"
    "5. 现代深色音乐工作室风格 UI，代码结构清晰完整、无省略占位符，确保打开即可流畅演奏。"
)


def gpu_stats():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,memory.free,power.draw", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    p = [x.strip() for x in out.split(",")]
    return {"temp_c": int(p[0]), "vram_used_mib": int(p[1]), "vram_free_mib": int(p[2]), "power_w": float(p[3])}


def check_thermal(label):
    st = gpu_stats()
    if st["temp_c"] > MAX_TEMP_C:
        raise RuntimeError(f"THERMAL ABORT at {label}: {st['temp_c']} C > {MAX_TEMP_C} C")
    return st


def build_std_workloads(tok: Tokenizer):
    bp_w = json.loads((BOLD_PROFILE_DIR / "workloads.json").read_text(encoding="utf8"))
    bl_w = json.loads((BOLD_LOOKUP_DIR / "workloads.json").read_text(encoding="utf8"))
    by_name = {r["name"]: r for r in bp_w["rows"]}
    for r in bl_w["rows"]:
        by_name[r["name"]] = r

    def make_chat(name, content, limit, effort="low"):
        s = f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>"
        return {"name": name, "ids": tok.encode(s, add_special_tokens=False).ids, "limit": limit}

    return [
        {"name": "count_a", "ids": by_name["count_a"]["ids"], "limit": 800},
        {"name": "story_a", "ids": by_name["story_a"]["ids"], "limit": 512},
        {"name": "edit_routes_a", "ids": by_name["edit_routes_a"]["ids"], "limit": 768},
        make_chat("en_free", "Explain clearly how GPU memory bandwidth limits LLM token generation and why speculative decoding breaks the ceiling. Write ~250 words.", 256),
        make_chat("zh_free", "请用中文清晰解释为什么大模型推理的解码阶段通常是显存带宽受限（memory-bandwidth bound），以及投机采样如何突破这一瓶颈。写大约250字。", 256),
        make_chat("py_code", "Write a clean, well-structured Python module implementing an LRU cache with TTL expiration, thread safety, and unit tests using unittest.", 384),
    ]


def start_worker(max_ctx=8192):
    cmd = [
        str(ENGINE), "--serve",
        "--draft", "hybrid", "--draft-cap", "8", "--cursor-cap", "16",
        "--draft-conf", "0.35", "--max-ctx", str(max_ctx),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, encoding="utf-8", bufsize=1)
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("engine died before READY")
        if line.strip().startswith("READY"):
            print(f"[v2] {line.strip()}", flush=True)
            break
    return proc


def run_gen(proc, pids, limit, mode, label):
    check_thermal(label)
    t0 = time.perf_counter()
    pids_csv = ",".join(str(x) for x in pids)
    proc.stdin.write(f"GEN {limit} {mode} none {pids_csv}\n")
    proc.stdin.flush()
    toks = []
    ts = []
    stats = {}
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("pipe closed")
        line = line.strip()
        if line.startswith("T "):
            toks.append(int(line[2:]))
            ts.append(time.perf_counter())
        elif line.startswith("DONE "):
            for kv in line.split()[1:]:
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    stats[k] = float(v) if "." in v else int(v)
            break
        elif line.startswith("ERR "):
            raise RuntimeError(line)
    th = check_thermal(label + ":after")
    stats["temp_c"] = th["temp_c"]
    stats["vram_free_mib"] = th["vram_free_mib"]
    stats["prompt_tokens"] = len(pids)
    # Segment speed per 1000 tokens if long
    if len(ts) >= 2000:
        segs = []
        for s0 in range(0, len(ts) - 1, 1000):
            s1 = min(len(ts) - 1, s0 + 1000)
            if s1 <= s0:
                continue
            dt = ts[s1] - ts[s0]
            segs.append({"range": f"{s0}-{s1}", "tok_s": round((s1 - s0) / max(dt, 1e-6), 1)})
        stats["segments_1k"] = segs
    return toks, stats


def main():
    tok = Tokenizer.from_file(str(TOK_PATH))
    v1_std = json.loads((ROOT / "bench" / "results_sm75.json").read_text(encoding="utf8"))["qwen4_sm75_lossless"]
    v1_piano = json.loads((ROOT / "bench" / "results_web_piano.json").read_text(encoding="utf8"))

    std_wls = build_std_workloads(tok)
    piano_think_s = f"<|im_start|>system\nYou are an expert web developer and audio engineer.<|im_end|>\n<|im_start|>user\n{PIANO_PROMPT}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    piano_direct_s = f"<|im_start|>system\nYou are an expert web developer and audio engineer.<|im_end|>\n<|im_start|>user\n{PIANO_PROMPT}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    piano_think_ids = tok.encode(piano_think_s, add_special_tokens=False).ids
    piano_direct_ids = tok.encode(piano_direct_s, add_special_tokens=False).ids

    proc = start_worker(max_ctx=8192)
    out = {"std": {}, "web_piano": {}}
    try:
        print("\n=== STANDARD 6-WORKLOAD LOSSLESS BENCHMARK (v1 -> v2) ===", flush=True)
        for wl in std_wls:
            name = wl["name"]
            out["std"][name] = {}
            ref_toks = None
            for mode in ["none", "dflash2", "hybrid"]:
                toks, st = run_gen(proc, wl["ids"], wl["limit"], mode, f"std:{name}:{mode}")
                if mode == "none":
                    ref_toks = toks
                    diffs = 0
                else:
                    diffs = sum(1 for a, b in zip(ref_toks, toks) if a != b) + abs(len(ref_toks) - len(toks))
                st["parity_diffs"] = diffs
                out["std"][name][mode] = st
                old_tps = v1_std[name][mode]["tok_s"]
                gain = (st["tok_s"] / old_tps - 1.0) * 100.0
                d_per = (st["draft_ms"] / st["df2_rounds"]) if st.get("df2_rounds", 0) > 0 else 0.0
                v_per = (st["ver_ms"] / st["rounds"]) if st.get("rounds", 0) > 0 else 0.0
                print(
                    f"  {name:14s} [{mode:7s}]: v1={old_tps:5.1f} -> v2={st['tok_s']:5.1f} tok/s ({gain:+5.1f}%) | "
                    f"acc={st['avg_acc']:5.2f} draft={d_per:4.2f}ms ver={v_per:5.2f}ms maxGap={st['max_gap_ms']:5.2f}ms "
                    f"gt50={st['gt50']} diffs={diffs} {st['temp_c']}C",
                    flush=True,
                )

        print("\n=== LONG-HORIZON 5,500-TOKEN WEB PIANO (v1 -> v2, --max-ctx 8192) ===", flush=True)
        piano_ref = None
        for key, pids, mode, old_tps in [
            ("none", piano_think_ids, "none", v1_piano["qwen4_sm75_lossless"]["none"]["decode_tps"]),
            ("dflash2", piano_think_ids, "dflash2", v1_piano["qwen4_sm75_lossless"]["dflash2"]["decode_tps"]),
            ("hybrid", piano_think_ids, "hybrid", v1_piano["qwen4_sm75_lossless"]["hybrid"]["decode_tps"]),
            ("direct_hybrid", piano_direct_ids, "hybrid", v1_piano["qwen4_sm75_direct_piano"]["decode_tps"]),
        ]:
            toks, st = run_gen(proc, pids, 5500, mode, f"piano:{key}")
            if key == "none":
                piano_ref = toks
                st["parity_diffs"] = 0
            elif key in ("dflash2", "hybrid") and piano_ref is not None:
                st["parity_diffs"] = sum(1 for a, b in zip(piano_ref, toks) if a != b) + abs(len(piano_ref) - len(toks))
            out["web_piano"][key] = st
            gain = (st["tok_s"] / old_tps - 1.0) * 100.0
            d_per = (st["draft_ms"] / st["df2_rounds"]) if st.get("df2_rounds", 0) > 0 else 0.0
            v_per = (st["ver_ms"] / st["rounds"]) if st.get("rounds", 0) > 0 else 0.0
            segs = " ".join(f"{s['range']}:{s['tok_s']}" for s in st.get("segments_1k", []))
            dstr = f" diffs={st['parity_diffs']}" if "parity_diffs" in st else ""
            print(
                f"  piano:{key:13s}: v1={old_tps:5.1f} -> v2={st['tok_s']:5.1f} tok/s ({gain:+5.1f}%) | "
                f"wall={st['gen_ms']/1000:.2f}s acc={st['avg_acc']:4.2f} draft={d_per:4.2f}ms ver={v_per:5.2f}ms "
                f"maxGap={st['max_gap_ms']:5.2f}ms gt50={st['gt50']}{dstr} {st['temp_c']}C | {segs}",
                flush=True,
            )
    finally:
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    dst = ROOT / "bench" / "results_lossless_v2.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf8")
    print(f"\nSaved -> {dst}", flush=True)


if __name__ == "__main__":
    main()
