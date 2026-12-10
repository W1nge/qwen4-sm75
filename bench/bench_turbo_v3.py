#!/usr/bin/env python3
"""Full head-to-head benchmark: Lossless v3 vs Turbo vs Turbo-Q4K-Top7 vs Extreme
across all 6 standard workloads + 5,500-token Web Piano (--max-ctx 8192) with real V8 JS validation!"""
import json
import pathlib
import re
import subprocess
import sys
import tempfile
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


def validate_web_piano(text: str, save_html_path: pathlib.Path = None):
    """Extract HTML from model output and validate structure, V8 JS syntax, and all 5 requested features."""
    m = re.search(r"```html\s*(.*?)```", text, re.S | re.I)
    if m:
        html = m.group(1).strip()
        fenced_complete = True
    else:
        m2 = re.search(r"(<!DOCTYPE html>.*?</html>)", text, re.S | re.I)
        if m2:
            html = m2.group(1).strip()
            fenced_complete = True
        else:
            m3 = re.search(r"(<!DOCTYPE html>.*)", text, re.S | re.I)
            html = m3.group(1).strip() if m3 else ""
            fenced_complete = False

    if save_html_path and html:
        save_html_path.write_text(html, encoding="utf8")

    has_doctype = "<!doctype html" in html.lower()
    has_close_html = "</html>" in html.lower()
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, re.S | re.I)
    js_ok = False
    js_err = "no_script"
    if scripts:
        full_js = "\n".join(scripts)
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf8") as tf:
            tf.write(full_js)
            tmp_js = pathlib.Path(tf.name)
        try:
            r = subprocess.run(["node", "--check", str(tmp_js)], capture_output=True, text=True, timeout=10)
            js_ok = (r.returncode == 0)
            js_err = "OK" if js_ok else (r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "err")
        finally:
            tmp_js.unlink(missing_ok=True)

    low = html.lower()
    features = {
        "web_audio": ("audiocontext" in low or "webkitaudiocontext" in low),
        "adsr_filter": ("biquadfilter" in low or "createbiquadfilter" in low) and ("exponentialramptovalueattime" in low or "linearramptovalueattime" in low),
        "reverb_sustain": ("sustain" in low) and ("convolver" in low or "reverb" in low),
        "canvas_viz": ("<canvas" in low and ("analyser" in low or "getbyte" in low or "getfloat" in low)),
        "tones_3": sum(1 for k in ["grand", "electric", "synth", "三角", "电钢", "合成"] if k in low) >= 3,
        "record_play": ("record" in low or "录音" in low) and ("play" in low or "回放" in low),
        "builtin_songs": sum(1 for k in ["小星星", "欢乐颂", "卡农", "twinkle", "ode", "canon"] if k in low) >= 3,
    }
    return {
        "html_chars": len(html),
        "complete_html": bool(has_doctype and has_close_html),
        "fenced_complete": fenced_complete,
        "js_syntax_ok": js_ok,
        "js_check": js_err,
        "features_hit": sum(1 for v in features.values() if v),
        "features_total": len(features),
        "features": features,
    }


def start_worker(extra_args, max_ctx=8192):
    cmd = [
        str(ENGINE), "--serve",
        "--draft", "hybrid", "--draft-cap", "8", "--cursor-cap", "16",
        "--draft-conf", "0.35", "--max-ctx", str(max_ctx),
    ] + list(extra_args)
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
    while True:
        line = proc.stdout.readline()
        if not line:
            err = proc.stderr.read()
            raise RuntimeError(f"engine died before READY:\n{err[-1500:]}")
        if line.strip().startswith("READY"):
            return proc, time.perf_counter() - t0, line.strip()


def run_gen(proc, pids, limit, mode, label, eos_csv="none"):
    check_thermal(label)
    pids_csv = ",".join(str(x) for x in pids)
    proc.stdin.write(f"GEN {limit} {mode} {eos_csv} {pids_csv}\n")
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
    std_wls = build_std_workloads(tok)
    piano_think_s = f"<|im_start|>system\nYou are an expert web developer and audio engineer.<|im_end|>\n<|im_start|>user\n{PIANO_PROMPT}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    piano_direct_s = f"<|im_start|>system\nYou are an expert web developer and audio engineer.<|im_end|>\n<|im_start|>user\n{PIANO_PROMPT}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    piano_think_ids = tok.encode(piano_think_s, add_special_tokens=False).ids
    piano_direct_ids = tok.encode(piano_direct_s, add_special_tokens=False).ids
    eos_csv = "248046,248044,151645"

    suites = [
        ("lossless_v3", []),
        ("turbo", ["--turbo"]),
        ("turbo_q4k_top7", ["--gdn-fp16", "--core-lm-head", "--smart-w4", "--w4-hc", "--w4-lm", "--moe-topk", "7"]),
        ("extreme", ["--extreme"]),
    ]

    all_out = {}
    for sname, sflags in suites:
        print(f"\n################################################################", flush=True)
        print(f"### SUITE: {sname} ({' '.join(sflags) or 'default'})", flush=True)
        print(f"################################################################", flush=True)
        proc, load_s, ready = start_worker(sflags, max_ctx=8192)
        st0 = gpu_stats()
        res = {"flags": sflags, "load_s": round(load_s, 2), "vram_free_mib": st0["vram_free_mib"], "std": {}, "web_piano": {}}
        print(f"  loaded in {load_s:.2f}s | {ready} | VRAM free={st0['vram_free_mib']} MiB | {st0['temp_c']}C", flush=True)
        try:
            print("  --- Standard 6 Workloads ---", flush=True)
            for wl in std_wls:
                wname = wl["name"]
                res["std"][wname] = {}
                ref_toks = None
                for mode in ["none", "dflash2", "hybrid"]:
                    toks, st = run_gen(proc, wl["ids"], wl["limit"], mode, f"{sname}:std:{wname}:{mode}")
                    if mode == "none":
                        ref_toks = toks
                        diffs = 0
                    else:
                        diffs = sum(1 for a, b in zip(ref_toks, toks) if a != b) + abs(len(ref_toks) - len(toks))
                    st["parity_diffs"] = diffs
                    res["std"][wname][mode] = st
                sn, sd, sh = res["std"][wname]["none"], res["std"][wname]["dflash2"], res["std"][wname]["hybrid"]
                pdiff = sd["parity_diffs"] + sh["parity_diffs"]
                print(
                    f"  {wname:14s}: none={sn['tok_s']:5.1f} | df2={sd['tok_s']:5.1f}(acc={sd['avg_acc']:4.2f}) | "
                    f"hyb={sh['tok_s']:5.1f}(acc={sh['avg_acc']:4.2f}) | diffs={pdiff} gt50={sh['gt50']} {sh['temp_c']}C",
                    flush=True,
                )

            print("  --- 5,500-Token Web Piano (--max-ctx 8192) ---", flush=True)
            piano_ref = None
            for key, pids, mode, use_eos in [
                ("none", piano_think_ids, "none", "none"),
                ("dflash2", piano_think_ids, "dflash2", "none"),
                ("hybrid", piano_think_ids, "hybrid", "none"),
                ("direct_hybrid", piano_direct_ids, "hybrid", eos_csv),
            ]:
                toks, st = run_gen(proc, pids, 5500, mode, f"{sname}:piano:{key}", eos_csv=use_eos)
                if key == "none":
                    piano_ref = toks
                    st["parity_diffs"] = 0
                elif key in ("dflash2", "hybrid") and piano_ref is not None:
                    st["parity_diffs"] = sum(1 for a, b in zip(piano_ref, toks) if a != b) + abs(len(piano_ref) - len(toks))
                if key in ("hybrid", "direct_hybrid"):
                    txt = tok.decode(toks)
                    save_p = (ROOT / "bench" / f"web_piano_{sname}_{key}.html")
                    st["quality"] = validate_web_piano(txt, save_p)
                res["web_piano"][key] = st
                d_per = (st["draft_ms"] / st["df2_rounds"]) if st.get("df2_rounds", 0) > 0 else 0.0
                v_per = (st["ver_ms"] / st["rounds"]) if st.get("rounds", 0) > 0 else 0.0
                segs = " ".join(f"{s['range']}:{s['tok_s']}" for s in st.get("segments_1k", []))
                dstr = f" diffs={st['parity_diffs']}" if "parity_diffs" in st else ""
                qstr = ""
                if "quality" in st:
                    q = st["quality"]
                    qstr = f" | HTML={q['html_chars']}B complete={q['complete_html']} JS={q['js_check']} feat={q['features_hit']}/{q['features_total']}"
                print(
                    f"  piano:{key:13s}: {st['tok_s']:5.1f} tok/s ({st['n_gen']}t in {st['gen_ms']/1000:.2f}s) | "
                    f"acc={st['avg_acc']:4.2f} draft={d_per:4.2f}ms ver={v_per:5.2f}ms maxGap={st['max_gap_ms']:5.2f}ms "
                    f"gt50={st['gt50']}{dstr} {st['temp_c']}C{qstr}",
                    flush=True,
                )
                if segs:
                    print(f"    segments: {segs}", flush=True)
        finally:
            try:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

        all_out[sname] = res
        dst = ROOT / "bench" / "results_turbo_v3.json"
        dst.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf8")

    print(f"\nALL SUITES COMPLETE -> {ROOT / 'bench' / 'results_turbo_v3.json'}", flush=True)


if __name__ == "__main__":
    main()
