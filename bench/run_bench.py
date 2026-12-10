#!/usr/bin/env python3
"""Controlled thermal-safe head-to-head benchmark suite: qwen4-sm75 vs Strata baseline."""
import json
import pathlib
import subprocess
import sys
import time
import urllib.request
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
ENGINE = ROOT / "qwen4-sm75.exe"
TOK_PATH = pathlib.Path(r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase2-compact\chat-baseline\tokenizer\tokenizer.json")
BOLD_PROFILE_DIR = pathlib.Path(r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase3-dflash2-sm75\bench-bold-profile")
BOLD_LOOKUP_DIR = pathlib.Path(r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase3-dflash2-sm75\bench-bold-lookup")
MTP_DF2_DIR = pathlib.Path(r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase3-dflash2-sm75\bench-mtp-vs-df2")

MAX_TEMP_C = 82


def gpu_stats():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,memory.free,power.draw", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "temp_c": int(parts[0]),
        "vram_used_mib": int(parts[1]),
        "vram_free_mib": int(parts[2]),
        "power_w": float(parts[3]),
    }


def check_thermal(label):
    st = gpu_stats()
    if st["temp_c"] > MAX_TEMP_C:
        raise RuntimeError(f"THERMAL ABORT at {label}: GPU temp {st['temp_c']} C > {MAX_TEMP_C} C")
    return st


def load_strata_baselines():
    out = {}
    bp = json.loads((BOLD_PROFILE_DIR / "results.json").read_text(encoding="utf8"))
    out["bold_profile"] = {
        arm: [
            {
                "name": r["name"],
                "prompt_tokens": r["prompt_tokens"],
                "count": r["count"],
                "prefill_ms": r["prefill_ms"],
                "decode_tps": r["decode_tps"],
                "accepted": r["accepted"],
                "offered": r["offered"],
                "timing_line": r.get("timing_line", ""),
            }
            for r in rows
        ]
        for arm, rows in bp["arms"].items()
    }
    bl = json.loads((BOLD_LOOKUP_DIR / "results.json").read_text(encoding="utf8"))
    out["bold_lookup"] = {
        arm: [
            {
                "name": r["name"],
                "prompt_tokens": r["prompt_tokens"],
                "count": r["count"],
                "prefill_ms": r["prefill_ms"],
                "decode_tps": r["decode_tps"],
                "accepted": r["accepted"],
                "offered": r["offered"],
            }
            for r in rows
        ]
        for arm, rows in bl["arms"].items()
    }
    md = json.loads((MTP_DF2_DIR / "dflash2_a.json").read_text(encoding="utf8"))
    out["mtp_vs_df2_dflash2"] = [
        {
            "name": r["name"],
            "prompt_tokens": r["prompt_tokens"],
            "count": r["count"],
            "prefill_ms": r["prefill_ms"],
            "decode_tps": r["decode_tps"],
            "accepted": r["accepted"],
            "offered": r["offered"],
        }
        for r in md
    ]
    return out


def build_workloads(tok: Tokenizer):
    bp_w = json.loads((BOLD_PROFILE_DIR / "workloads.json").read_text(encoding="utf8"))
    bl_w = json.loads((BOLD_LOOKUP_DIR / "workloads.json").read_text(encoding="utf8"))
    by_name = {r["name"]: r for r in bp_w["rows"]}
    for r in bl_w["rows"]:
        by_name[r["name"]] = r

    def make_chat(name, content, limit, effort="low"):
        s = f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>"
        return {"name": name, "ids": tok.encode(s, add_special_tokens=False).ids, "limit": limit}

    workloads = [
        {"name": "count_a", "ids": by_name["count_a"]["ids"], "limit": 800},
        {"name": "story_a", "ids": by_name["story_a"]["ids"], "limit": 512},
        {"name": "edit_routes_a", "ids": by_name["edit_routes_a"]["ids"], "limit": 768},
        make_chat("en_free", "Explain clearly how GPU memory bandwidth limits LLM token generation and why speculative decoding breaks the ceiling. Write ~250 words.", 256),
        make_chat("zh_free", "请用中文清晰解释为什么大模型推理的解码阶段通常是显存带宽受限（memory-bandwidth bound），以及投机采样如何突破这一瓶颈。写大约250字。", 256),
        make_chat("py_code", "Write a clean, well-structured Python module implementing an LRU cache with TTL expiration, thread safety, and unit tests using unittest.", 384),
    ]
    return workloads


def run_engine_suite(w4a8: bool, workloads):
    tag = "w4a8" if w4a8 else "lossless"
    cmd = [
        str(ENGINE),
        "--serve",
        "--draft", "hybrid",
        "--draft-cap", "8",
        "--cursor-cap", "16",
        "--draft-conf", "0.35",
        "--max-ctx", "4096",
    ]
    if w4a8:
        cmd.append("--w4a8")

    print(f"\n================ Starting {tag.upper()} engine ================", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    try:
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{tag} engine died before READY")
            if line.strip().startswith("READY"):
                print(f"[bench:{tag}] {line.strip()}", flush=True)
                break

        def run_one(wl, mode):
            th0 = check_thermal(f"{tag}:{wl['name']}:{mode}")
            pids_csv = ",".join(str(x) for x in wl["ids"])
            proc.stdin.write(f"GEN {wl['limit']} {mode} none {pids_csv}\n")
            proc.stdin.flush()
            toks = []
            stats = {}
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("engine pipe closed")
                line = line.strip()
                if line.startswith("T "):
                    toks.append(int(line[2:]))
                elif line.startswith("DONE "):
                    for kv in line.split()[1:]:
                        if "=" in kv:
                            k, v = kv.split("=", 1)
                            stats[k] = float(v) if "." in v else int(v)
                    break
                elif line.startswith("ERR "):
                    raise RuntimeError(line)
            th1 = check_thermal(f"{tag}:{wl['name']}:{mode}:after")
            stats["temp_c"] = th1["temp_c"]
            stats["vram_free_mib"] = th1["vram_free_mib"]
            stats["prompt_tokens"] = len(wl["ids"])
            return toks, stats

        results = {}
        modes = ["none", "dflash2", "hybrid"] if not w4a8 else ["none", "hybrid"]
        for wl in workloads:
            wname = wl["name"]
            results[wname] = {}
            ref_toks = None
            for mode in modes:
                toks, st = run_one(wl, mode)
                if mode == "none":
                    ref_toks = toks
                    st["parity_ok"] = True
                    st["parity_diffs"] = 0
                else:
                    n = min(len(ref_toks), len(toks))
                    diffs = sum(1 for i in range(n) if ref_toks[i] != toks[i]) + abs(len(ref_toks) - len(toks))
                    st["parity_ok"] = (diffs == 0)
                    st["parity_diffs"] = diffs
                results[wname][mode] = st
                print(
                    f"  [{tag:8s}] {wname:14s} | {mode:7s} | {st['tok_s']:6.1f} tok/s | "
                    f"acc={st['avg_acc']:4.2f} | pp={st['pp_ms']:6.1f}ms | "
                    f"draft={st['draft_ms']/max(1,st['df2_rounds']):4.2f}ms | "
                    f"ver={st['ver_ms']/max(1,st['rounds']):5.2f}ms | "
                    f"max_gap={st['max_gap_ms']:5.2f}ms (gt50={st['gt50']}) | "
                    f"df2={st['df2_rounds']} cur={st['cur_rounds']} | "
                    f"parity={'OK' if st['parity_ok'] else 'DIFF='+str(st['parity_diffs'])} | {st['temp_c']}C",
                    flush=True,
                )
        return results
    finally:
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def smoke_test_http():
    print("\n================ HTTP / SSE Server Smoke Test ================", flush=True)
    port = 18080
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "server.py"), "--host", "127.0.0.1", "--port", str(port), "--draft", "hybrid"],
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    try:
        # Wait for listening
        t0 = time.time()
        while True:
            if time.time() - t0 > 90:
                raise RuntimeError("server.py startup timeout")
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("server.py exited unexpectedly")
            print(line.rstrip(), flush=True)
            if "Listening on http://" in line:
                break

        # 1. /health
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
        print("[http] /health:", health, flush=True)

        # 2. EN arithmetic streaming SSE
        def chat_sse(prompt, enable_thinking=False, max_tokens=64):
            body = json.dumps({
                "model": "qwen4-35b-a3b-sm75",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "enable_thinking": enable_thinking,
                "stream": True,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            ans = []
            think = []
            timings = {}
            with urllib.request.urlopen(req, timeout=60) as r:
                for raw_l in r:
                    s = raw_l.decode("utf-8").strip()
                    if not s.startswith("data: "):
                        continue
                    payload = s[6:]
                    if payload == "[DONE]":
                        break
                    obj = json.loads(payload)
                    if "timings" in obj:
                        timings = obj["timings"]
                    ch = obj["choices"][0]["delta"]
                    if "content" in ch:
                        ans.append(ch["content"])
                    if "reasoning_content" in ch:
                        think.append(ch["reasoning_content"])
            return "".join(think), "".join(ans), timings

        _, ans_en, tm_en = chat_sse("What is 6 * 7? Answer with just the number.", enable_thinking=False, max_tokens=32)
        print(f"[http] EN 6*7 -> {ans_en.strip()!r} | timings={tm_en.get('tok_s')} tok/s", flush=True)

        _, ans_zh, tm_zh = chat_sse("请计算 15 + 12，只回答数字。", enable_thinking=False, max_tokens=32)
        print(f"[http] ZH 15+12 -> {ans_zh.strip()!r} | timings={tm_zh.get('tok_s')} tok/s", flush=True)

        th_code, ans_code, tm_code = chat_sse("Write a 5-line Python function to compute Fibonacci numbers iteratively.", enable_thinking=True, max_tokens=160)
        print(f"[http] Code (think={len(th_code)} chars, ans={len(ans_code)} chars) | {tm_code.get('tok_s')} tok/s | ans_preview={ans_code.strip()[:120]!r}", flush=True)

        return {
            "health": health,
            "en_6x7": ans_en.strip(),
            "zh_15p12": ans_zh.strip(),
            "code_tok_s": tm_code.get("tok_s"),
            "code_preview": ans_code.strip()[:200],
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def main():
    tok = Tokenizer.from_file(str(TOK_PATH))
    strata = load_strata_baselines()
    workloads = build_workloads(tok)

    print("Initial GPU state:", check_thermal("start"), flush=True)
    res_lossless = run_engine_suite(w4a8=False, workloads=workloads)
    res_w4a8 = run_engine_suite(w4a8=True, workloads=workloads)
    res_http = smoke_test_http()

    out = {
        "strata_baselines": strata,
        "qwen4_sm75_lossless": res_lossless,
        "qwen4_sm75_w4a8": res_w4a8,
        "http_smoke": res_http,
    }
    out_path = ROOT / "bench" / "results_sm75.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"\n[bench] Saved full results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
