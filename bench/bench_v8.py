#!/usr/bin/env python3
"""Full v8 ("Project Zenith") benchmark suite for qwen4-sm75 on RTX 2080 Ti 22GB:
  1. Multi-Domain Exact Full-248,320-Vocab Perplexity (bench/ppl_corpus_v8.csv, 2,268 tokens)
  2. Full 3-Mode Core Suite (lossless_v8, turbo_v8, crazy_v8):
       - 4K Prefill TTFT (T=256 TC prefill)
       - All 6 standard workloads (none, dflash2, hybrid) with strict parity_diffs == 0 & gt50 == 0
       - 5,500-token Web Piano (--max-ctx 8192) with strict parity_diffs == 0 & gt50 == 0
       - Fair Python LRUTTLCache unittest (limit=3072) across all 3 modes
       - 3-problem Math Gate on turbo_v8 & crazy_v8
       - Pillar 5 Stochastic Sampling (temp=0.7, top_p=0.9, min_p=0.05) + Greedy+Rep1.15 exact parity
  3. Complete EOS Single-File Web Piano V8 (node --check, 7/7 features, hit_eos) + .sm75cache v2 warm-load
  4. Real Non-Repetitive Long-Context Stress Suite (--crazy --kv-q8 / --kv-q4):
       - 48K Non-Repetitive Multi-Needle (3 needles @ 15%/50%/85% + 256t steady-state none/df2/hyb, diffs=0, gt50=0)
       - 100K Non-Repetitive Multi-Needle (3 needles @ 15%/50%/85% + 256t steady-state none/df2/hyb, diffs=0, gt50=0)
       - True Filled 200K Needle-in-a-Haystack (--kv-q8 --max-ctx 262144, none + hybrid, diffs=0)
       - True Filled 350K Needle-in-a-Haystack (--kv-q4 --max-ctx 524288, none + hybrid, diffs=0)
  5. Pillar 4 48K Multi-Turn Host-RAM Prefix Cache Benchmark (Turn 1 cold, Exact hit, Turn 2b Checkpoint #2 warm vs CLEAR_CACHE cold, diffs=0)
  6. Live 128K OpenAI HTTP/SSE server.py Smoke Test (temperature=0.7 SSE + multi-turn prefix_hit > 0)
Saves bench/results_v8.json and auto-cleans temporary .sm75cache directory.
"""
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from bench_turbo_v3 import (
    ROOT, ENGINE, TOK_PATH, PIANO_PROMPT,
    gpu_stats, build_std_workloads, start_worker, run_gen, validate_web_piano,
)
from bench_v6 import stop_worker, extract_and_run_py

EOS_CSV = "248046,248044,151645"

MATH_PROBS = [
    ("M1_harmonic", "A car drives from Town A to Town B at 72 km/h and immediately returns from Town B to Town A along the exact same road at 108 km/h. What is its average speed for the entire round trip in km/h? Give the exact numerical answer.", "86.4"),
    ("M2_catchup",  "Train 1 departs Station A at 72 km/h heading east. Exactly 45 minutes later, Train 2 departs Station A on a parallel track heading east at 96 km/h. How many minutes after Train 2 departs does it catch up to Train 1? Give the exact number of minutes.", "135"),
    ("M3_comb",     "How many 5-digit positive integers have strictly increasing digits from left to right (for example, 13579)? Compute the exact integer.", "126"),
]


def make_nonrep_multineedle(tok: Tokenizer, target_toks: int, question: str):
    """Build a genuine non-repetitive telemetry log of ~target_toks tokens with 3 distinct needles at 15%/50%/85% depth."""
    sample = "[LOG-0001] Sector-02 sensor array recorded temp=31.47C pressure=102.93kPa flow=6.89L/s status=NOMINAL-017.\n"
    tpe = len(tok.encode(sample, add_special_tokens=False).ids)
    n_entries = max(30, int((target_toks - 180) / max(tpe, 1)))
    p1 = max(2, int(n_entries * 0.15))
    p2 = max(p1 + 2, int(n_entries * 0.50))
    p3 = max(p2 + 2, int(n_entries * 0.85))
    lines = [
        "<|im_start|>system\nYou are a precise analytical engineering assistant.<|im_end|>\n"
        "<|im_start|>user\nReview the following non-repetitive sensor log entries carefully.\n"
    ]
    for i in range(1, n_entries + 1):
        if i == p1:
            lines.append(f"[LOG-{i:05d}] Subsystem Alpha-Prime vault passcode is ORBIT-7492-SIGMA and coolant target is 38.4 C.\n")
        elif i == p2:
            lines.append(f"[LOG-{i:05d}] Subsystem Beta-Core calibration checksum is QUARTZ-8815-DELTA with bus voltage 12.64 V.\n")
        elif i == p3:
            lines.append(f"[LOG-{i:05d}] Subsystem Gamma-Node relay frequency is 417.9 MHz under operator code NEBULA-3061-KAPPA.\n")
        else:
            a = (i * 37 + 13) % 97
            b = (i * 53 + 29) % 89
            c = (i * 71 + 41) % 83
            lines.append(
                f"[LOG-{i:05d}] Sector-{(i % 19) + 1:02d} sensor array recorded "
                f"temp={20.0 + a * 0.31:.2f}C pressure={98.0 + b * 0.17:.2f}kPa "
                f"flow={4.1 + c * 0.09:.2f}L/s status=NOMINAL-{(i * 17) % 997:03d}.\n"
            )
    lines.append(f"\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return tok.encode("".join(lines), add_special_tokens=False).ids


def send_sample(proc, temp=0.0, top_p=1.0, top_k=0, min_p=0.0, rep=1.0, seed=42):
    proc.stdin.write(f"SAMPLE {temp:.6f} {top_p:.6f} {int(top_k)} {min_p:.6f} {rep:.6f} {int(seed)}\n")
    proc.stdin.flush()
    r = proc.stdout.readline().strip()
    if r != "OK":
        raise RuntimeError(f"SAMPLE failed: {r}")


def clear_cache(proc):
    proc.stdin.write("CLEAR_CACHE\n")
    proc.stdin.flush()
    r = proc.stdout.readline().strip()
    if r != "OK":
        raise RuntimeError(f"CLEAR_CACHE failed: {r}")


def run_eval_ppl(extra_flags):
    corpus = ROOT / "bench" / "ppl_corpus_v8.csv"
    cmd = [str(ENGINE), "--eval-ppl", str(corpus), "--max-ctx", "4096"] + list(extra_flags)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"eval-ppl failed: {r.stderr[-600:]}")
    m = re.search(r"PPL=([0-9.]+)\s+MEAN_NLL=([0-9.]+)\s+TOKENS=(\d+)\s+MS=([0-9.]+)\s+TOK_S=([0-9.]+)", r.stdout)
    if not m:
        raise RuntimeError(f"cannot parse eval-ppl stdout: {r.stdout}")
    return {
        "ppl": float(m.group(1)),
        "mean_nll": float(m.group(2)),
        "tokens": int(m.group(3)),
        "ms": float(m.group(4)),
        "tok_s": float(m.group(5)),
    }


def main():
    tok = Tokenizer.from_file(str(TOK_PATH))
    std_wls = build_std_workloads(tok)
    piano_think_s = f"<|im_start|>system\nYou are an expert web developer and audio engineer.<|im_end|>\n<|im_start|>user\n{PIANO_PROMPT}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    piano_direct_s = f"<|im_start|>system\nYou are an expert web developer and audio engineer.<|im_end|>\n<|im_start|>user\n{PIANO_PROMPT}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    piano_think_ids = tok.encode(piano_think_s, add_special_tokens=False).ids
    piano_direct_ids = tok.encode(piano_direct_s, add_special_tokens=False).ids
    py_exec_ids = tok.encode(
        "<|im_start|>system\nYou are a helpful, precise assistant.<|im_end|>\n"
        "<|im_start|>user\nWrite a single self-contained Python script implementing a thread-safe LRU cache with TTL expiration "
        "(class LRUTTLCache with get/put/size) and unittest tests at the bottom that run via unittest.main(). "
        "Make sure all tests complete in under 2 seconds and pass cleanly.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        add_special_tokens=False,
    ).ids
    p_story = tok.encode(
        "<|im_start|>user\nWrite a vivid 150-word sci-fi short story about a lighthouse keeper on a methane sea.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        add_special_tokens=False,
    ).ids
    p_dijkstra = tok.encode(
        "<|im_start|>user\nWrite a clean Python implementation of Dijkstra's shortest path algorithm using heapq with type hints and a brief example.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        add_special_tokens=False,
    ).ids

    q_all3 = (
        "Question: List all three critical values found in the logs (Alpha-Prime vault passcode, "
        "Beta-Core calibration checksum and bus voltage, and Gamma-Node operator code and relay frequency), "
        "then write a structured 200-word incident readiness report analyzing operational margins across all three subsystems."
    )
    q_concise = (
        "Question: Reply concisely with all three exact codes found in the logs: "
        "Alpha-Prime vault passcode, Beta-Core calibration checksum, and Gamma-Node operator code."
    )

    p4k = make_nonrep_multineedle(tok, 4096, q_concise)
    p48k = make_nonrep_multineedle(tok, 48000, q_all3)
    p100k = make_nonrep_multineedle(tok, 100000, q_all3)
    p200k = make_nonrep_multineedle(tok, 200000, q_concise)
    p350k = make_nonrep_multineedle(tok, 350000, q_concise)
    print(f"[bench_v8] Prompt sizes: 4K={len(p4k)}t, 48K={len(p48k)}t, 100K={len(p100k)}t, 200K={len(p200k)}t, 350K={len(p350k)}t", flush=True)

    tmp_cache = pathlib.Path(tempfile.gettempdir()) / "qwen4_sm75_v8_bench_cache"
    shutil.rmtree(tmp_cache, ignore_errors=True)
    tmp_cache.mkdir(parents=True, exist_ok=True)

    all_out = {
        "ppl_table": {},
        "suites": {},
        "prefill_4k": {},
        "complete_piano": {},
        "py_unittest": {},
        "math_gate": {},
        "stochastic": {},
        "long_ctx": {},
        "prefix_cache": {},
        "cache_bench": {},
        "server_smoke": {},
    }
    dst = ROOT / "bench" / "results_v8.json"
    def save():
        dst.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf8")

    try:
        # ====================================================================
        # 1. FULL 3-MODE CORE SUITE (Lossless v8, Turbo v8, Crazy v8)
        # ====================================================================
        suites = [
            ("lossless_v8", ["--prefix-cache-mb", "0"]),
            ("turbo_v8",    ["--turbo", "--prefix-cache-mb", "0"]),
            ("crazy_v8",    ["--crazy", "--cache", str(tmp_cache), "--prefix-cache-mb", "0"]),
        ]
        crazy_cold_std_ref = None
        for sname, sflags in suites:
            print(f"\n################################################################", flush=True)
            print(f"### SUITE: {sname} ({' '.join(sflags)})", flush=True)
            print(f"################################################################", flush=True)
            proc, load_s, ready = start_worker(sflags, max_ctx=8192)
            st0 = gpu_stats()
            if sname == "crazy_v8":
                all_out["cache_bench"]["crazy_cold_load_s"] = round(load_s, 2)
            res = {"flags": sflags, "load_s": round(load_s, 2), "vram_free_mib": st0["vram_free_mib"], "std": {}, "web_piano": {}}
            print(f"  loaded in {load_s:.2f}s | {ready} | VRAM free={st0['vram_free_mib']} MiB | {st0['temp_c']}C", flush=True)
            try:
                # 1a. 4K Prefill TTFT (T=256 TC prefill)
                pf_t, pf_st = run_gen(proc, p4k, 64, "hybrid", f"{sname}:pf4k", eos_csv=EOS_CSV)
                pf_s = pf_st["pp_ms"] / 1000.0
                pf_tps = round(len(p4k) / max(pf_s, 1e-6), 1)
                pf_txt = tok.decode(pf_t, skip_special_tokens=True).strip()
                n_hits = sum(k in pf_txt for k in ("ORBIT-7492-SIGMA", "QUARTZ-8815-DELTA", "NEBULA-3061-KAPPA"))
                all_out["prefill_4k"][sname] = {
                    "prompt_tokens": len(p4k), "pp_ms": pf_st["pp_ms"], "pp_tok_s": pf_tps,
                    "needles_hit": n_hits, "temp_c": pf_st["temp_c"],
                }
                print(f"  prefill_4k ({len(p4k)}t): pp={pf_s:.2f}s ({pf_tps:.1f} tok/s) | needles={n_hits}/3", flush=True)

                # 1b. Standard 6 Workloads (none / dflash2 / hybrid)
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
                            if sname == "crazy_v8" and wname == "py_code":
                                crazy_cold_std_ref = toks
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

                # 1c. 5,500-Token Web Piano (--max-ctx 8192)
                print("  --- 5,500-Token Web Piano (--max-ctx 8192) ---", flush=True)
                piano_ref = None
                for key, pids, mode, use_eos in [
                    ("none", piano_think_ids, "none", "none"),
                    ("dflash2", piano_think_ids, "dflash2", "none"),
                    ("hybrid", piano_think_ids, "hybrid", "none"),
                    ("direct_hybrid", piano_direct_ids, "hybrid", EOS_CSV),
                ]:
                    toks, st = run_gen(proc, pids, 5500, mode, f"{sname}:piano:{key}", eos_csv=use_eos)
                    if key == "none":
                        piano_ref = toks
                        st["parity_diffs"] = 0
                    elif key in ("dflash2", "hybrid") and piano_ref is not None:
                        st["parity_diffs"] = sum(1 for a, b in zip(piano_ref, toks) if a != b) + abs(len(piano_ref) - len(toks))
                    if key in ("hybrid", "direct_hybrid"):
                        txt = tok.decode(toks)
                        save_p = ROOT / "bench" / f"web_piano_{sname}_{key}.html"
                        st["quality"] = validate_web_piano(txt, save_p)
                    res["web_piano"][key] = st
                    dstr = f" diffs={st['parity_diffs']}" if "parity_diffs" in st else ""
                    print(
                        f"  piano:{key:13s}: {st['tok_s']:5.1f} tok/s ({st['n_gen']}t in {st['gen_ms']/1000:.2f}s) | "
                        f"acc={st['avg_acc']:4.2f} maxGap={st['max_gap_ms']:5.2f}ms gt50={st['gt50']}{dstr} {st['temp_c']}C",
                        flush=True,
                    )

                # 1d. Fair Python LRUTTLCache unittest (limit=3072 across ALL 3 modes!)
                py_toks, py_st = run_gen(proc, py_exec_ids, 3072, "hybrid", f"{sname}:py_exec", eos_csv=EOS_CSV)
                py_ok, py_msg = extract_and_run_py(tok.decode(py_toks))
                py_st["unittest_ok"] = py_ok
                py_st["unittest_msg"] = py_msg
                all_out["py_unittest"][sname] = py_st
                print(f"  py_unittest   : ok={py_ok} ({py_msg}) | {py_st['n_gen']}t @ {py_st['tok_s']:.1f} tok/s | gt50={py_st['gt50']} {py_st['temp_c']}C", flush=True)

                # 1e. 3-Problem Math Gate on turbo_v8 & crazy_v8
                if sname in ("turbo_v8", "crazy_v8"):
                    m_res = {}
                    for mname, mq, mans in MATH_PROBS:
                        mp = f"<|im_start|>system\nYou are a precise mathematician.<|im_end|>\n<|im_start|>user\n{mq}<|im_end|>\n<|im_start|>assistant\n<think>\n"
                        mt, ms = run_gen(proc, tok.encode(mp, add_special_tokens=False).ids, 2500, "hybrid", f"{sname}:{mname}", eos_csv=EOS_CSV)
                        mtxt = tok.decode(mt, skip_special_tokens=True)
                        mbody = mtxt.split("</think>")[-1].strip() if "</think>" in mtxt else mtxt.strip()
                        mok = (mans in mbody) and (len(mt) < 2500)
                        m_res[mname] = {"ok": mok, "n_gen": ms["n_gen"], "tok_s": ms["tok_s"], "gt50": ms["gt50"]}
                        print(f"  math:{mname:11s}: ok={mok} | {ms['n_gen']}t @ {ms['tok_s']:.1f} tok/s | gt50={ms['gt50']}", flush=True)
                    all_out["math_gate"][sname] = m_res

                # 1f. Pillar 5 Stochastic Sampling + Exact Rejection Sampling on crazy_v8
                if sname == "crazy_v8":
                    print("  --- Pillar 5 Stochastic Sampling & Exact Rejection Verify ---", flush=True)
                    # Warm up lazy stochastic graphs once
                    send_sample(proc, 0.7, 0.9, 40, 0.05, 1.0, 7)
                    run_gen(proc, p_story, 24, "none", "samp:warm_n", eos_csv=EOS_CSV)
                    send_sample(proc, 0.7, 0.9, 40, 0.05, 1.0, 7)
                    run_gen(proc, p_story, 24, "hybrid", "samp:warm_h", eos_csv=EOS_CSV)

                    # Greedy + rep_penalty=1.15 exact 0-diff parity
                    send_sample(proc, 0.0, 1.0, 0, 0.0, 1.15, 42)
                    rn, srn = run_gen(proc, p_story, 128, "none", "samp:rep_n", eos_csv=EOS_CSV)
                    send_sample(proc, 0.0, 1.0, 0, 0.0, 1.15, 42)
                    rh, srh = run_gen(proc, p_story, 128, "hybrid", "samp:rep_h", eos_csv=EOS_CSV)
                    rep_diffs = sum(a != b for a, b in zip(rn, rh)) + abs(len(rn) - len(rh))

                    # Story temp=0.7 determinism & diversity
                    send_sample(proc, 0.7, 0.9, 40, 0.05, 1.05, 42)
                    sh42a, ssh42a = run_gen(proc, p_story, 192, "hybrid", "samp:st42a", eos_csv=EOS_CSV)
                    send_sample(proc, 0.7, 0.9, 40, 0.05, 1.05, 42)
                    sh42b, _ = run_gen(proc, p_story, 192, "hybrid", "samp:st42b", eos_csv=EOS_CSV)
                    send_sample(proc, 0.7, 0.9, 40, 0.05, 1.05, 99)
                    sh99, _ = run_gen(proc, p_story, 192, "hybrid", "samp:st99", eos_csv=EOS_CSV)
                    det_diffs = sum(a != b for a, b in zip(sh42a, sh42b)) + abs(len(sh42a) - len(sh42b))
                    div_diffs = sum(a != b for a, b in zip(sh42a, sh99)) + abs(len(sh42a) - len(sh99))

                    # Code temp=0.7 speculative rejection speedup
                    send_sample(proc, 0.7, 0.9, 0, 0.05, 1.0, 42)
                    _, scn = run_gen(proc, p_dijkstra, 256, "none", "samp:code_n", eos_csv=EOS_CSV)
                    send_sample(proc, 0.7, 0.9, 0, 0.05, 1.0, 42)
                    _, scd = run_gen(proc, p_dijkstra, 256, "dflash2", "samp:code_d", eos_csv=EOS_CSV)
                    send_sample(proc, 0.7, 0.9, 0, 0.05, 1.0, 42)
                    _, sch = run_gen(proc, p_dijkstra, 256, "hybrid", "samp:code_h", eos_csv=EOS_CSV)

                    all_out["stochastic"] = {
                        "greedy_rep115": {"none_tok_s": srn["tok_s"], "hyb_tok_s": srh["tok_s"], "diffs": rep_diffs},
                        "story_t07": {
                            "hyb_tok_s": ssh42a["tok_s"], "avg_acc": ssh42a["avg_acc"], "gt50": ssh42a["gt50"],
                            "same_seed_diffs": det_diffs, "diff_seed_diffs": div_diffs,
                            "sample_seed42": tok.decode(sh42a[:45], skip_special_tokens=True),
                            "sample_seed99": tok.decode(sh99[:45], skip_special_tokens=True),
                        },
                        "code_t07": {
                            "none_tok_s": scn["tok_s"], "df2_tok_s": scd["tok_s"], "hyb_tok_s": sch["tok_s"],
                            "hyb_acc": sch["avg_acc"], "speedup": round(sch["tok_s"] / max(scn["tok_s"], 1e-6), 2),
                            "gt50": sch["gt50"],
                        },
                    }
                    print(
                        f"  rep1.15 diffs={rep_diffs} | story det_d={det_diffs} div_d={div_diffs} | "
                        f"code T=0.7: none={scn['tok_s']:.1f} -> df2={scd['tok_s']:.1f} -> hyb={sch['tok_s']:.1f} t/s "
                        f"({sch['tok_s']/max(scn['tok_s'],1e-6):.2f}x, acc={sch['avg_acc']:.2f}, gt50={sch['gt50']})",
                        flush=True,
                    )
            finally:
                stop_worker(proc)

            all_out["suites"][sname] = res
            save()

        # ====================================================================
        # 2. COMPLETE EOS WEB PIANO V8 + .sm75cache v2 WARM LOAD VERIFICATION
        # ====================================================================
        print("\n################################################################", flush=True)
        print("### COMPLETE EOS WEB PIANO V8 + .sm75cache v2 WARM LOAD", flush=True)
        print("################################################################", flush=True)
        complete_cfgs = [
            ("lossless_v8", ["--prefix-cache-mb", "0"], 16384, 15500),
            ("turbo_v8",    ["--turbo", "--prefix-cache-mb", "0"], 20480, 19500),
            ("crazy_v8",    ["--crazy", "--cache", str(tmp_cache), "--prefix-cache-mb", "0"], 16384, 15500),
        ]
        for cname, cflags, mctx, lim in complete_cfgs:
            proc, load_s, ready = start_worker(cflags, max_ctx=mctx)
            try:
                if cname == "crazy_v8":
                    all_out["cache_bench"]["crazy_warm_load_s"] = round(load_s, 2)
                    cold = all_out["cache_bench"].get("crazy_cold_load_s", load_s)
                    all_out["cache_bench"]["speedup"] = round(cold / max(load_s, 0.01), 2)
                    # Verify cache_diffs == 0 against cold py_code ref!
                    py_wl = next(w for w in std_wls if w["name"] == "py_code")
                    w_toks, _ = run_gen(proc, py_wl["ids"], py_wl["limit"], "none", "cache:parity")
                    cdiffs = sum(a != b for a, b in zip(crazy_cold_std_ref, w_toks)) + abs(len(crazy_cold_std_ref) - len(w_toks)) if crazy_cold_std_ref else -1
                    all_out["cache_bench"]["cache_diffs"] = cdiffs
                    print(f"  [cache v2] crazy_v8 warm={load_s:.2f}s (vs cold {cold:.2f}s -> {cold/max(load_s,0.01):.2f}x faster!, cache_diffs={cdiffs})", flush=True)

                toks, st = run_gen(proc, piano_direct_ids, lim, "hybrid", f"complete:{cname}", eos_csv=EOS_CSV)
                txt = tok.decode(toks)
                html_path = ROOT / "bench" / f"web_piano_{cname}_complete.html"
                q = validate_web_piano(txt, html_path)
                st["quality"] = q
                st["hit_eos"] = (len(toks) < lim)
                all_out["complete_piano"][cname] = st
                print(
                    f"  {cname:12s}: {st['n_gen']:5d} toks in {st['gen_ms']/1000:5.2f}s = {st['tok_s']:5.1f} tok/s | "
                    f"acc={st['avg_acc']:.2f} hit_eos={st['hit_eos']} gt50={st['gt50']} {st['temp_c']}C | "
                    f"HTML={q['html_chars']}B complete={q['complete_html']} V8_JS={q['js_check']} feat={q['features_hit']}/{q['features_total']}",
                    flush=True,
                )
            finally:
                stop_worker(proc)
            save()

        # ====================================================================
        # 3. REAL NON-REPETITIVE LONG-CONTEXT SUITE (48K, 100K, 200K Q8, 350K Q4!)
        # ====================================================================
        print("\n################################################################", flush=True)
        print("### REAL NON-REPETITIVE LONG-CONTEXT STRESS SUITE (48K, 100K, 200K, 350K!)", flush=True)
        print("################################################################", flush=True)
        long_cfgs = [
            ("crazy_q8_48k_256t",  ["--crazy", "--cache", str(tmp_cache), "--kv-q8", "--prefix-cache-mb", "0"],    65536,  p48k,  256, ["none", "dflash2", "hybrid"]),
            ("crazy_q8_100k_256t", ["--crazy", "--cache", str(tmp_cache), "--kv-q8", "--prefix-cache-mb", "0"],    131072, p100k, 256, ["none", "dflash2", "hybrid"]),
            ("crazy_q8_200k_real", ["--crazy", "--cache", str(tmp_cache), "--kv-q8", "--prefix-cache-mb", "4096"], 262144, p200k, 64,  ["hybrid", "none"]),
            ("crazy_q4_350k_real", ["--crazy", "--cache", str(tmp_cache), "--kv-q4", "--prefix-cache-mb", "4096"], 524288, p350k, 64,  ["hybrid", "none"]),
        ]
        for lname, lflags, mctx, pids, lim, modes in long_cfgs:
            proc, load_s, ready = start_worker(lflags, max_ctx=mctx)
            g0 = gpu_stats()
            try:
                rec = {
                    "max_ctx": mctx, "prompt_tokens": len(pids), "load_s": round(load_s, 2),
                    "vram_free_mib": g0["vram_free_mib"], "modes": {},
                }
                toks_by_mode = {}
                for m in modes:
                    t_m, s_m = run_gen(proc, pids, lim, m, f"{lname}:{m}", eos_csv="none" if lim == 256 else EOS_CSV)
                    pp_s = s_m["pp_ms"] / 1000.0
                    s_m["pp_tok_s"] = round(len(pids) / max(pp_s, 1e-6), 1)
                    toks_by_mode[m] = t_m
                    rec["modes"][m] = s_m
                ref_t = toks_by_mode["none"]
                ans = tok.decode(ref_t, skip_special_tokens=True)
                hits = {
                    "alpha": "ORBIT-7492-SIGMA" in ans,
                    "beta":  "QUARTZ-8815-DELTA" in ans,
                    "gamma": "NEBULA-3061-KAPPA" in ans,
                }
                rec["needles_hit"] = sum(hits.values())
                rec["needles_detail"] = hits
                rec["answer_preview"] = ans[:220]
                for m, t_m in toks_by_mode.items():
                    rec["modes"][m]["parity_diffs"] = 0 if m == "none" else (sum(a != b for a, b in zip(ref_t, t_m)) + abs(len(ref_t) - len(t_m)))
                sn = rec["modes"]["none"]
                sh = rec["modes"]["hybrid"]
                # Report the cold prefill run (always modes[0]!)
                cold_m = rec["modes"][modes[0]]
                sd_s = f" | df2={rec['modes']['dflash2']['tok_s']:5.1f}(d={rec['modes']['dflash2']['parity_diffs']})" if "dflash2" in rec["modes"] else ""
                print(
                    f"  {lname:19s} (ctx={mctx:6d}, p={len(pids):6d}t): pp={cold_m['pp_ms']/1000:6.2f}s ({cold_m['pp_tok_s']:6.1f}t/s) | "
                    f"none={sn['tok_s']:5.1f}{sd_s} | hyb={sh['tok_s']:5.1f}(acc={sh['avg_acc']:.2f},d={sh['parity_diffs']},gt50={sh['gt50']}) | "
                    f"needles={rec['needles_hit']}/3 | vfree={g0['vram_free_mib']}MiB | {sh['temp_c']}C",
                    flush=True,
                )
                all_out["long_ctx"][lname] = rec
            finally:
                stop_worker(proc)
            save()

        # ====================================================================
        # 4. PILLAR 4: 48K MULTI-TURN HOST-RAM PREFIX CACHE BENCHMARK
        # ====================================================================
        print("\n################################################################", flush=True)
        print("### PILLAR 4: 48K MULTI-TURN HOST-RAM PREFIX CACHE (2048 MiB)", flush=True)
        print("################################################################", flush=True)
        p48_t1 = make_nonrep_multineedle(tok, 48000, "Question 1: What is the Subsystem Alpha-Prime vault passcode? Reply concisely.")
        proc, load_s, ready = start_worker(["--crazy", "--cache", str(tmp_cache), "--kv-q8", "--prefix-cache-mb", "2048"], max_ctx=65536)
        try:
            t1_toks, t1_st = run_gen(proc, p48_t1, 96, "hybrid", "pcache:t1_cold", eos_csv=EOS_CSV)
            t1x_toks, t1x_st = run_gen(proc, p48_t1, 96, "hybrid", "pcache:t1_exact", eos_csv=EOS_CSV)
            d_exact = sum(a != b for a, b in zip(t1_toks, t1x_toks)) + abs(len(t1_toks) - len(t1x_toks))

            # Realistic OpenAI multi-turn Turn 2 (client strips <think>\n\n</think>\n\n from Turn 1 assistant message!)
            t1_body = [x for x in t1_toks if x not in (248046, 248044, 151645)]
            think_idx = p48_t1.index(248068, len(p48_t1) - 8)
            t2_follow = tok.encode(
                "<|im_end|>\n<|im_start|>user\nNow state the Subsystem Beta-Core calibration checksum and Gamma-Node operator code concisely.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                add_special_tokens=False,
            ).ids
            p48_t2 = p48_t1[:think_idx] + t1_body + t2_follow
            t2w_toks, t2w_st = run_gen(proc, p48_t2, 96, "hybrid", "pcache:t2_warm", eos_csv=EOS_CSV)
            t2_txt = tok.decode(t2w_toks, skip_special_tokens=True)

            clear_cache(proc)
            t2c_toks, t2c_st = run_gen(proc, p48_t2, 96, "hybrid", "pcache:t2_cold", eos_csv=EOS_CSV)
            d_t2 = sum(a != b for a, b in zip(t2w_toks, t2c_toks)) + abs(len(t2w_toks) - len(t2c_toks))

            all_out["prefix_cache"] = {
                "t1_prompt_tokens": len(p48_t1),
                "t2_prompt_tokens": len(p48_t2),
                "t1_cold_pp_ms": t1_st["pp_ms"],
                "t1_exact_pp_ms": t1x_st["pp_ms"],
                "t1_exact_hit": t1x_st.get("prefix_hit", 0),
                "t1_exact_diffs": d_exact,
                "t1_exact_speedup": round(t1_st["pp_ms"] / max(t1x_st["pp_ms"], 0.1), 1),
                "t2_warm_pp_ms": t2w_st["pp_ms"],
                "t2_warm_hit": t2w_st.get("prefix_hit", 0),
                "t2_cold_pp_ms": t2c_st["pp_ms"],
                "t2_speedup": round(t2c_st["pp_ms"] / max(t2w_st["pp_ms"], 0.1), 1),
                "t2_diffs_vs_cold": d_t2,
                "t2_warm_tok_s": t2w_st["tok_s"],
                "t2_needles_ok": ("QUARTZ-8815-DELTA" in t2_txt and "NEBULA-3061-KAPPA" in t2_txt),
            }
            print(
                f"  Turn-1 cold={t1_st['pp_ms']/1000:.2f}s | Exact hit={t1x_st.get('prefix_hit',0)} pp={t1x_st['pp_ms']:.1f}ms ({all_out['prefix_cache']['t1_exact_speedup']}x, d={d_exact}) | "
                f"Turn-2 warm hit={t2w_st.get('prefix_hit',0)} pp={t2w_st['pp_ms']:.1f}ms vs cold {t2c_st['pp_ms']/1000:.2f}s ({all_out['prefix_cache']['t2_speedup']}x faster!, d={d_t2}, needles={all_out['prefix_cache']['t2_needles_ok']})",
                flush=True,
            )
        finally:
            stop_worker(proc)
        save()

        # ====================================================================
        # 5. EXACT FULL-248,320-VOCAB MULTI-DOMAIN PERPLEXITY VERIFICATION
        # ====================================================================
        print("\n################################################################", flush=True)
        print("### PILLAR 3: EXACT FULL-VOCAB PERPLEXITY (bench/ppl_corpus_v8.csv)", flush=True)
        print("################################################################", flush=True)
        ppl_cfgs = [
            ("lossless",      []),
            ("turbo",         ["--turbo"]),
            ("crazy_v7",      ["--crazy-v7"]),
            ("crazy_v8",      ["--crazy", "--cache", str(tmp_cache)]),
        ]
        base_ppl = None
        for pname, pflags in ppl_cfgs:
            pr = run_eval_ppl(pflags)
            if base_ppl is None:
                base_ppl = pr["ppl"]
            pr["delta_pct"] = round((pr["ppl"] / base_ppl - 1.0) * 100.0, 2)
            all_out["ppl_table"][pname] = pr
            print(f"  {pname:12s}: PPL={pr['ppl']:.4f} ({pr['delta_pct']:+.2f}%) | NLL={pr['mean_nll']:.4f} | {pr['tok_s']:.1f} tok/s", flush=True)
        save()

        # ====================================================================
        # 6. LIVE 128K OPENAI HTTP/SSE server.py SMOKE TEST (Stochastic + PrefixCache!)
        # ====================================================================
        print("\n################################################################", flush=True)
        print("### LIVE 128K OPENAI HTTP/SSE server.py SMOKE TEST", flush=True)
        print("################################################################", flush=True)
        srv_port = 18089
        srv_cmd = [
            sys.executable, str(ROOT / "server.py"),
            "--host", "127.0.0.1", "--port", str(srv_port),
            "--crazy", "--cache", str(tmp_cache), "--kv-q8",
            "--max-ctx", "131072", "--prefix-cache-mb", "2048",
        ]
        srv = subprocess.Popen(srv_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
        try:
            t_w0 = time.perf_counter()
            health = None
            while time.perf_counter() - t_w0 < 120:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{srv_port}/health", timeout=2) as resp:
                        health = json.loads(resp.read().decode("utf-8"))
                        if health.get("status") == "ok":
                            break
                except Exception:
                    time.sleep(0.5)
            if not health or health.get("status") != "ok":
                raise RuntimeError("server.py did not become healthy in time")

            # Turn 1: Streaming SSE with temperature=0.7, top_p=0.9, seed=42
            sys_doc = "Background reference context: " + " ".join(f"Item-{i}: metric={i*13%97}." for i in range(1, 80))
            req1 = json.dumps({
                "model": health["model"],
                "messages": [
                    {"role": "system", "content": sys_doc},
                    {"role": "user", "content": "Give a one-sentence summary of what Item-42 reports."},
                ],
                "max_tokens": 64,
                "temperature": 0.7,
                "top_p": 0.9,
                "seed": 42,
                "enable_thinking": False,
                "stream": True,
            }).encode("utf-8")
            http_req1 = urllib.request.Request(
                f"http://127.0.0.1:{srv_port}/v1/chat/completions",
                data=req1, headers={"Content-Type": "application/json"},
            )
            sse_chunks = 0
            sse_text = []
            t1_timings = {}
            with urllib.request.urlopen(http_req1, timeout=60) as resp:
                for raw_ln in resp:
                    s = raw_ln.decode("utf-8").strip()
                    if not s.startswith("data: "):
                        continue
                    payload = s[6:]
                    if payload == "[DONE]":
                        break
                    obj = json.loads(payload)
                    sse_chunks += 1
                    delta = obj["choices"][0].get("delta", {})
                    if "content" in delta:
                        sse_text.append(delta["content"])
                    if "timings" in obj:
                        t1_timings = obj["timings"]

            # Turn 2: Non-streaming follow-up sharing the exact system+Turn-1 prefix -> expects prefix_hit > 0!
            req2 = json.dumps({
                "model": health["model"],
                "messages": [
                    {"role": "system", "content": sys_doc},
                    {"role": "user", "content": "Give a one-sentence summary of what Item-42 reports."},
                    {"role": "assistant", "content": "".join(sse_text).strip()},
                    {"role": "user", "content": "And what does Item-77 report?"},
                ],
                "max_tokens": 64,
                "temperature": 0.0,
                "enable_thinking": False,
                "stream": False,
            }).encode("utf-8")
            http_req2 = urllib.request.Request(
                f"http://127.0.0.1:{srv_port}/v1/chat/completions",
                data=req2, headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(http_req2, timeout=60) as resp:
                r2_obj = json.loads(resp.read().decode("utf-8"))

            t2_timings = r2_obj.get("timings", {})
            all_out["server_smoke"] = {
                "health": health,
                "turn1_sse_chunks": sse_chunks,
                "turn1_text": "".join(sse_text).strip(),
                "turn1_tok_s": t1_timings.get("tok_s", 0.0),
                "turn2_text": r2_obj["choices"][0]["message"]["content"],
                "turn2_prefix_hit": t2_timings.get("prefix_hit", 0),
                "turn2_pp_ms": t2_timings.get("pp_ms", 0.0),
                "turn2_tok_s": t2_timings.get("tok_s", 0.0),
            }
            print(
                f"  server.py 128K OK | T1 SSE (temp=0.7): {sse_chunks} chunks @ {t1_timings.get('tok_s', 0):.1f} t/s | "
                f"T2 prefix_hit={t2_timings.get('prefix_hit', 0)} pp={t2_timings.get('pp_ms', 0):.1f}ms @ {t2_timings.get('tok_s', 0):.1f} t/s",
                flush=True,
            )
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=10)
            except Exception:
                srv.kill()
        save()
        print(f"\nALL v8 BENCHMARKS COMPLETE -> {dst}", flush=True)
    finally:
        shutil.rmtree(tmp_cache, ignore_errors=True)


if __name__ == "__main__":
    main()
