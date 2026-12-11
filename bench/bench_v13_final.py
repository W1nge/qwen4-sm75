#!/usr/bin/env python3
"""V13 ("Project Silicon-Completion") Final Comprehensive Regression & 4K -> 262K Scaling Suite.

Measures 100% apples-to-apples against bench/results_v12_final.json:
  0. Exact Hardware CUDA-Graph Profile (T=1/4/8 Graphs + 1088t @ 200K Prefill)
  1. 7,210-token 6-Domain Exact 248K-Vocab PPL (Lossless Q8 <= 2.913288, Crazy Q8 <= 3.213593)
  2. Short-Context 4-Domain Decode Suite (EN Prose, ZH Reasoning, Python Code, JSON Edit; max_gen=256, 0 diffs)
  3. Lossless V13 262K (cold_ram=0%!, 11-seg Tiered Prefill+Decode Graphs, 68-SM Exact-Wave 1088t Prefill,
       128-row MoE_DN, Full-Rate HMMA.F16 WY-GDN, Peeled 2x-Unrolled QSA, TC gdn_ab, 1-wave 0-ULP Router):
       Track I Exact: 4.1K (A), 48.7K (A/B/C), 101.7K (A/B/C), 202.5K (A), 260.8K (A)
       Track II (--pf-sparse 200): 202.5K (A), 260.8K (A)
  4. Crazy V13 262K (100% GPU-Resident KV, 0 PCIe DMA!, 68-SM Exact-Wave 1088t Prefill, Batched 8t Verify QSA):
       Track I Exact: 4.1K (A), 48.7K (A/B/C), 101.7K (A/B/C), 202.5K (A), 260.8K (A)

Writes incrementally to bench/results_v13_final.json.
"""
import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from bench_turbo_v3 import TOK_PATH, ENGINE, start_worker, run_gen, gpu_stats, check_thermal
from bench_v6 import stop_worker
from bench_v8 import clear_cache, EOS_CSV
from bench_v10_baseline import (
    ROOT,
    SHORT_WORKLOADS,
    make_task_a,
    make_task_b,
    make_task_c,
    score_task_a,
    score_task_b,
    score_task_c,
    run_eval_ppl_v10,
)

OUT_JSON = ROOT / "bench" / "results_v13_final.json"


def ram_avail_gb():
    out = subprocess.check_output(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,TotalVisibleMemorySize | ConvertTo-Json)",
        ],
        text=True,
    )
    d = json.loads(out)
    return round(d["FreePhysicalMemory"] / 1048576.0, 2), round(d["TotalVisibleMemorySize"] / 1048576.0, 2)


def save_json(data: dict):
    tmp = OUT_JSON.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(OUT_JSON)


def run_profile_summary(cache_dir: str, extra_args):
    cmd = [
        str(ENGINE), "--kv-q8", "--max-ctx", "262144", "--cache-dir", cache_dir,
        "--profile", "--profile-prefill", "200000",
    ] + extra_args
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    info = {}
    for line in p.stdout.splitlines():
        m = re.search(r"TRUE CUDA-Graph Differential Ablation \(T=(\d+), full=([0-9.]+) ms, (\d+) nodes\)", line)
        if m:
            info[f"graph_t{m.group(1)}_ms"] = float(m.group(2))
            info[f"graph_t{m.group(1)}_nodes"] = int(m.group(3))
        m2 = re.search(r"Un-synced full chunk wall time \(T=(\d+), pos=(\d+)\): ([0-9.]+) ms = ([0-9.]+) tok/s", line)
        if m2:
            info["pf_chunk_T"] = int(m2.group(1))
            info["pf_pos"] = int(m2.group(2))
            info["pf_wall_ms"] = float(m2.group(3))
            info["pf_tok_s"] = float(m2.group(4))
        m3 = re.search(r"SUM\s*:\s*([0-9.]+) ms \(pos=2000\)", line)
        if m3:
            info["df2_pos2000_ms"] = float(m3.group(1))
    return info


def eval_task(proc, tok, ids, tag, scorer, max_gen=256, check_none=True):
    check_thermal(tag)
    clear_cache(proc)
    ih, sh = run_gen(proc, ids, max_gen, "hybrid", f"{tag}_hyb", eos_csv=EOS_CSV)
    th = tok.decode(ih)
    sc = scorer(th)
    pp_s = sh["pp_ms"] / 1000.0
    pp_tps = len(ids) / max(pp_s, 1e-6)
    g = check_thermal(f"{tag}_post_hyb")
    rf, rt = ram_avail_gb()
    res = {
        "prompt_tokens": len(ids),
        "n_gen": len(ih),
        "pp_ms": round(sh["pp_ms"], 1),
        "pp_tok_s": round(pp_tps, 1),
        "hybrid": {
            "tok_s": round(sh["tok_s"], 2),
            "avg_acc": sh.get("avg_acc", 0.0),
            "max_gap_ms": round(sh["max_gap_ms"], 2),
            "gt50": sh.get("gt50", 0),
        },
        "accuracy": sc,
        "vram_free_mib": g["vram_free_mib"],
        "temp_c": g["temp_c"],
        "ram_free_gib": rf,
        "ram_total_gib": rt,
        "preview": th[:240],
    }
    if check_none:
        in_, sn = run_gen(proc, ids, max_gen, "none", f"{tag}_none", eos_csv=EOS_CSV)
        diffs = sum(1 for a, b in zip(ih, in_) if a != b) + abs(len(ih) - len(in_))
        res["none"] = {
            "tok_s": round(sn["tok_s"], 2),
            "max_gap_ms": round(sn["max_gap_ms"], 2),
            "gt50": sn.get("gt50", 0),
        }
        res["parity_diffs"] = diffs
        print(
            f"  [{tag:18s}] {len(ids):6d}t gen={len(ih):3d} | PP={pp_tps:6.1f} t/s ({pp_s:5.1f}s) | "
            f"NONE={sn['tok_s']:6.2f} (gap={sn['max_gap_ms']:4.1f} gt50={sn['gt50']}) | "
            f"HYB={sh['tok_s']:6.2f} (acc={sh['avg_acc']:.2f} gap={sh['max_gap_ms']:4.1f} gt50={sh['gt50']}) | "
            f"diff={diffs} | acc={sc} | VRAMfree={g['vram_free_mib']}MiB {g['temp_c']}C | RAMfree={rf}GiB",
            flush=True,
        )
    else:
        print(
            f"  [{tag:18s}] {len(ids):6d}t gen={len(ih):3d} | PP={pp_tps:6.1f} t/s ({pp_s:5.1f}s) | "
            f"HYB={sh['tok_s']:6.2f} (acc={sh['avg_acc']:.2f} gap={sh['max_gap_ms']:4.1f} gt50={sh['gt50']}) | "
            f"acc={sc} | VRAMfree={g['vram_free_mib']}MiB {g['temp_c']}C | RAMfree={rf}GiB",
            flush=True,
        )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=os.path.join(tempfile.gettempdir(), "qwen4_v13_cache"))
    ap.add_argument("--skip-profile", action="store_true")
    ap.add_argument("--skip-ppl", action="store_true")
    ap.add_argument("--skip-short", action="store_true")
    ap.add_argument("--skip-lossless-long", action="store_true")
    ap.add_argument("--skip-crazy-long", action="store_true")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(TOK_PATH))
    git_rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
    results = json.load(open(OUT_JSON, encoding="utf-8")) if OUT_JSON.exists() else {
        "version": "v13.0-silicon-completion",
        "git_rev": git_rev,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "profile_262k": {},
        "warm_load_s": {},
        "ppl_v13": {},
        "short_4domain": {},
        "lossless_scaling": {},
        "crazy_scaling": {},
    }
    results["git_rev"] = git_rev
    results["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_json(results)

    # 0. Hardware CUDA-Graph & 200K Prefill Profile
    if not args.skip_profile:
        print("\n================ 0. V13 CUDA-GRAPH & 200K PREFILL PROFILE ================", flush=True)
        for pname, extra in [("lossless_v13_262k", []), ("crazy_v13_262k", ["--crazy"])]:
            if pname in results["profile_262k"]:
                continue
            print(f"[Profile] {pname}...", flush=True)
            info = run_profile_summary(args.cache_dir, extra)
            results["profile_262k"][pname] = info
            save_json(results)
            print(f"  -> {info}", flush=True)

    # 1. Exact 7,210-token 6-Domain PPL
    if not args.skip_ppl:
        print("\n================ 1. V13 EXACT 7,210-TOK 6-DOMAIN PPL ================", flush=True)
        for pname, pflags in [
            ("lossless_v13_q8", ["--kv-q8", "--tiered-kv", "0", "--cache-dir", args.cache_dir]),
            ("crazy_v13_q8",    ["--crazy", "--kv-q8", "--tiered-kv", "0", "--cache-dir", args.cache_dir]),
        ]:
            if pname in results["ppl_v13"]:
                continue
            print(f"[PPL 7.2K] {pname}...", flush=True)
            r = run_eval_ppl_v10(pflags)
            results["ppl_v13"][pname] = r
            save_json(results)
            print(f"  -> PPL={r['ppl']:.6f} MEAN_NLL={r['mean_nll']:.6f} ({r['tokens']}t @ {r['tok_s']:.1f} t/s)", flush=True)

    # 2. Short-Context 4-Domain Suite (EN, ZH, Python, JSON — apples-to-apples max_gen=256!)
    if not args.skip_short:
        print("\n================ 2. V13 SHORT-CONTEXT 4-DOMAIN SUITE ================", flush=True)
        short_cfgs = [
            ("lossless_v13_262k", ["--kv-q8", "--cache-dir", args.cache_dir], 262144),
            ("crazy_v13_262k",    ["--crazy", "--kv-q8", "--cache-dir", args.cache_dir], 262144),
        ]
        for sname, sflags, mctx in short_cfgs:
            if sname in results["short_4domain"]:
                continue
            print(f"\n[Short 4-Domain] {sname}...", flush=True)
            proc, ls, ready = start_worker(sflags, max_ctx=mctx)
            results["warm_load_s"][sname] = round(ls, 2)
            print(f"  READY {ls:.2f}s | {ready} | GPU={gpu_stats()}", flush=True)
            s_res = {}
            try:
                for wname, wprompt in SHORT_WORKLOADS:
                    wids = tok.encode(wprompt).ids
                    clear_cache(proc)
                    in_, sn = run_gen(proc, wids, 256, "none", f"{sname}_{wname}_none", eos_csv=EOS_CSV)
                    clear_cache(proc)
                    ih, sh = run_gen(proc, wids, 256, "hybrid", f"{sname}_{wname}_hyb", eos_csv=EOS_CSV)
                    diffs = sum(1 for a, b in zip(ih, in_) if a != b) + abs(len(ih) - len(in_))
                    s_res[wname] = {
                        "none_tok_s": round(sn["tok_s"], 2), "none_gap_ms": round(sn["max_gap_ms"], 2), "none_gt50": sn.get("gt50", 0),
                        "hyb_tok_s": round(sh["tok_s"], 2), "hyb_acc": sh.get("avg_acc", 0.0), "hyb_gap_ms": round(sh["max_gap_ms"], 2), "hyb_gt50": sh.get("gt50", 0),
                        "parity_diffs": diffs,
                    }
                    print(
                        f"  {wname:10s}: NONE={sn['tok_s']:6.2f} (gap={sn['max_gap_ms']:4.1f}) | "
                        f"HYB={sh['tok_s']:6.2f} (acc={sh['avg_acc']:.2f} gap={sh['max_gap_ms']:4.1f}) | diff={diffs}",
                        flush=True,
                    )
                results["short_4domain"][sname] = s_res
                save_json(results)
            finally:
                stop_worker(proc)

    # Build long-context prompts once (exact V12 target lengths + full 260.8K window!)
    ids_4a   = make_task_a(tok, 4096)
    ids_48a  = make_task_a(tok, 48000)
    ids_48b  = make_task_b(tok, 48000)
    ids_48c  = make_task_c(tok, 48000)
    ids_100a = make_task_a(tok, 100000)
    ids_100b = make_task_b(tok, 100000)
    ids_100c = make_task_c(tok, 100000)
    ids_200a = make_task_a(tok, 200000)
    ids_260a = make_task_a(tok, 257500)

    # 3. Lossless V13 262K (cold_ram=0%!) 4.1K -> 260.8K Track I Exact + Track II Sparse Prefill
    if not args.skip_lossless_long:
        t1_todo = [
            (key, ids, sc, mg) for key, ids, sc, mg in [
                ("4k_track1_3needle",   ids_4a,   score_task_a, 256),
                ("48k_track1_3needle",  ids_48a,  score_task_a, 256),
                ("48k_track1_3hop",     ids_48b,  score_task_b, 256),
                ("48k_track1_20agg",    ids_48c,  score_task_c, 768),
                ("102k_track1_3needle", ids_100a, score_task_a, 256),
                ("102k_track1_3hop",    ids_100b, score_task_b, 256),
                ("102k_track1_20agg",   ids_100c, score_task_c, 900),
                ("202k_track1_3needle", ids_200a, score_task_a, 256),
                ("260k_track1_3needle", ids_260a, score_task_a, 256),
            ] if key not in results["lossless_scaling"]
        ]
        if t1_todo:
            print("\n================ 3. V13 LOSSLESS 262K (cold_ram=0%!) 4.1K->260.8K ================", flush=True)
            proc, ls, ready = start_worker(["--kv-q8", "--cache-dir", args.cache_dir], max_ctx=262144)
            print(f"  READY {ls:.2f}s | {ready} | GPU={gpu_stats()}", flush=True)
            try:
                for key, ids, sc, mg in t1_todo:
                    results["lossless_scaling"][key] = eval_task(proc, tok, ids, f"L_{key}", sc, max_gen=mg, check_none=True)
                    save_json(results)
            finally:
                stop_worker(proc)

        t2_todo = [
            (key, ids, tag) for key, ids, tag in [
                ("202k_track2_3needle", ids_200a, "L_202k_t2"),
                ("260k_track2_3needle", ids_260a, "L_260k_t2"),
            ] if key not in results["lossless_scaling"]
        ]
        if t2_todo:
            print("\n--- Lossless V13 Track II (--pf-sparse 200) @ 202.5K & 260.8K ---", flush=True)
            proc, ls, ready = start_worker(
                ["--kv-q8", "--pf-sparse", "200", "--cache-dir", args.cache_dir],
                max_ctx=262144,
            )
            print(f"  READY {ls:.2f}s | {ready} | GPU={gpu_stats()}", flush=True)
            try:
                for key, ids, tag in t2_todo:
                    results["lossless_scaling"][key] = eval_task(proc, tok, ids, tag, score_task_a, max_gen=256, check_none=True)
                    save_json(results)
            finally:
                stop_worker(proc)

    # 4. Crazy V13 262K (100% GPU-Resident KV, 0 PCIe DMA!) 4.1K -> 260.8K Track I Exact
    if not args.skip_crazy_long:
        c_todo = [
            (key, ids, sc, mg) for key, ids, sc, mg in [
                ("4k_track1_3needle",   ids_4a,   score_task_a, 256),
                ("48k_track1_3needle",  ids_48a,  score_task_a, 256),
                ("48k_track1_3hop",     ids_48b,  score_task_b, 256),
                ("48k_track1_20agg",    ids_48c,  score_task_c, 768),
                ("102k_track1_3needle", ids_100a, score_task_a, 256),
                ("102k_track1_3hop",    ids_100b, score_task_b, 256),
                ("102k_track1_20agg",   ids_100c, score_task_c, 768),
                ("202k_track1_3needle", ids_200a, score_task_a, 256),
                ("260k_track1_3needle", ids_260a, score_task_a, 256),
            ] if key not in results["crazy_scaling"]
        ]
        if c_todo:
            print("\n================ 4. V13 CRAZY 262K (100% GPU KV, 0 PCIe DMA!) 4.1K->260.8K ================", flush=True)
            proc, ls, ready = start_worker(["--crazy", "--kv-q8", "--cache-dir", args.cache_dir], max_ctx=262144)
            print(f"  READY {ls:.2f}s | {ready} | GPU={gpu_stats()}", flush=True)
            try:
                for key, ids, sc, mg in c_todo:
                    results["crazy_scaling"][key] = eval_task(proc, tok, ids, f"C_{key}", sc, max_gen=mg, check_none=True)
                    save_json(results)
            finally:
                stop_worker(proc)

    print("\nSaved V13 Final Results to", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
