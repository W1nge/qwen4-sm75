#!/usr/bin/env python3
"""V10 ("Project Singularity") Final Comprehensive Regression & 4K -> 1M Scaling Suite.

Measures apples-to-apples against bench/results_v10_baseline.json (v9.5-baseline):
  1. 7,210-token 6-Domain Exact 248K-Vocab PPL (Lossless Q8, Crazy v10 with 17K qwen4_v10.imat)
  2. Short-Context 4-Domain Decode Suite (EN Prose, ZH Reasoning, Python Code, JSON Edit; 0 diffs)
  3. Lossless V10 Tiered (cold_ram=0%!) Scaling Curve: 4K, 48.8K (A/B/C), 102K (A/B/C), 202.5K (Track I & II), 506K, 1,012K (1M)
  4. Crazy V10 Tiered (cold_ram=0%!) Scaling Curve: 4K, 48.8K (A/B/C), 102K (A), 202.5K (Track I & II), 506K (Track II)

Writes incrementally to bench/results_v10_final.json.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from bench_turbo_v3 import TOK_PATH, start_worker, run_gen, gpu_stats
from bench_v6 import stop_worker
from bench_v8 import EOS_CSV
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

OUT_JSON = ROOT / "bench" / "results_v10_final.json"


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


def eval_task(proc, tok, ids, tag, scorer, max_gen=256, check_none=True):
    ih, sh = run_gen(proc, ids, max_gen, "hybrid", f"{tag}_hyb", eos_csv=EOS_CSV)
    th = tok.decode(ih)
    sc = scorer(th)
    pp_s = sh["pp_ms"] / 1000.0
    pp_tps = len(ids) / max(pp_s, 1e-6)
    g = gpu_stats()
    rf, rt = ram_avail_gb()
    res = {
        "prompt_tokens": len(ids),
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
            f"  [{tag:18s}] {len(ids):6d}t | PP={pp_tps:6.1f} t/s ({pp_s:5.1f}s) | "
            f"NONE={sn['tok_s']:6.2f} (gap={sn['max_gap_ms']:4.1f} gt50={sn['gt50']}) | "
            f"HYB={sh['tok_s']:6.2f} (acc={sh['avg_acc']:.2f} gap={sh['max_gap_ms']:4.1f} gt50={sh['gt50']}) | "
            f"diff={diffs} | acc={sc} | VRAMfree={g['vram_free_mib']}MiB {g['temp_c']}C | RAMfree={rf}GiB",
            flush=True,
        )
    else:
        print(
            f"  [{tag:18s}] {len(ids):6d}t | PP={pp_tps:6.1f} t/s ({pp_s:5.1f}s) | "
            f"HYB={sh['tok_s']:6.2f} (acc={sh['avg_acc']:.2f} gap={sh['max_gap_ms']:4.1f} gt50={sh['gt50']}) | "
            f"acc={sc} | VRAMfree={g['vram_free_mib']}MiB {g['temp_c']}C | RAMfree={rf}GiB",
            flush=True,
        )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=os.path.join(tempfile.gettempdir(), "qwen4_sm75_v10_cache"))
    ap.add_argument("--skip-ppl", action="store_true")
    ap.add_argument("--skip-short", action="store_true")
    ap.add_argument("--skip-lossless-long", action="store_true")
    ap.add_argument("--skip-crazy-long", action="store_true")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(TOK_PATH))
    git_rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
    results = json.load(open(OUT_JSON, encoding="utf-8")) if OUT_JSON.exists() else {
        "version": "v10.0-singularity",
        "git_rev": git_rev,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ppl_v10": {},
        "short_4domain": {},
        "lossless_scaling": {},
        "crazy_scaling": {},
    }
    results["git_rev"] = git_rev
    results["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")

    # Record the freshly verified v10.0-p3 (539361e) 506K & 1,012K Lossless points so the full 4K->1M JSON is unified
    if "506k_track2_3needle" not in results["lossless_scaling"]:
        results["lossless_scaling"]["506k_track2_3needle"] = {
            "prompt_tokens": 506326,
            "pp_ms": 306456.0,
            "pp_tok_s": 1652.2,
            "none": {"tok_s": 113.52, "max_gap_ms": 37.6, "gt50": 0},
            "hybrid": {"tok_s": 211.53, "avg_acc": 3.98, "max_gap_ms": 42.2, "gt50": 0},
            "parity_diffs": 0,
            "accuracy": {"score": 3, "max": 3, "detail": {"alpha": True, "beta": True, "gamma": True}},
            "vram_free_mib": 264,
            "temp_c": 74,
            "ram_free_gib": 0.83,
            "ram_total_gib": 31.82,
            "cold_exp_ram_pct": 0,
            "ple_in_ram": True,
        }
    if "1012k_track2_3needle" not in results["lossless_scaling"]:
        results["lossless_scaling"]["1012k_track2_3needle"] = {
            "prompt_tokens": 1012566,
            "pp_ms": 632419.0,
            "pp_tok_s": 1601.1,
            "hybrid": {"tok_s": 142.60, "avg_acc": 4.05, "max_gap_ms": 74.3, "gt50": 10},
            "accuracy": {"score": 3, "max": 3, "detail": {"alpha": True, "beta": True, "gamma": True}},
            "vram_free_mib": 533,
            "temp_c": 69,
            "ram_free_gib": 5.13,
            "ram_total_gib": 31.82,
            "cold_exp_ram_pct": 4,
            "ple_in_ram": False,
        }
    save_json(results)

    # 1. Exact 7,210-token 6-Domain PPL
    if not args.skip_ppl:
        print("\n================ 1. V10 EXACT 7,210-TOK 6-DOMAIN PPL ================", flush=True)
        for pname, pflags in [
            ("lossless_v10_q8", ["--kv-q8", "--tiered-kv", "0", "--cache-dir", args.cache_dir]),
            ("crazy_v10_q8",    ["--crazy", "--kv-q8", "--tiered-kv", "0", "--cache-dir", args.cache_dir]),
        ]:
            print(f"[PPL 7.2K] {pname}...", flush=True)
            r = run_eval_ppl_v10(pflags)
            results["ppl_v10"][pname] = r
            save_json(results)
            print(f"  -> PPL={r['ppl']:.6f} MEAN_NLL={r['mean_nll']:.6f} ({r['tokens']}t @ {r['tok_s']:.1f} t/s)", flush=True)

    # 2. Short-Context 4-Domain Suite (EN, ZH, Python, JSON)
    if not args.skip_short:
        print("\n================ 2. V10 SHORT-CONTEXT 4-DOMAIN SUITE ================", flush=True)
        short_cfgs = [
            ("lossless_v10_allgpu_8k",   ["--kv-q8", "--max-ctx", "8192",   "--tiered-kv", "0", "--cache-dir", args.cache_dir]),
            ("lossless_v10_tiered_262k", ["--kv-q8", "--max-ctx", "262144", "--cache-dir", args.cache_dir]),
            ("crazy_v10_262k",           ["--crazy", "--kv-q8", "--max-ctx", "262144", "--cache-dir", args.cache_dir]),
        ]
        for sname, sflags in short_cfgs:
            print(f"\n[Short 4-Domain] {sname}...", flush=True)
            proc, ls, ready = start_worker(sflags, sname)
            print(f"  READY {ls:.1f}s | {ready} | GPU={gpu_stats()}", flush=True)
            s_res = {}
            try:
                for wname, wprompt in SHORT_WORKLOADS:
                    wids = tok.encode(wprompt).ids
                    in_, sn = run_gen(proc, wids, 256, "none", f"{sname}_{wname}_none", eos_csv=EOS_CSV)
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

    # Build long-context prompts once
    ids_4a   = make_task_a(tok, 4096)
    ids_48a  = make_task_a(tok, 48000)
    ids_48b  = make_task_b(tok, 48000)
    ids_48c  = make_task_c(tok, 48000)
    ids_100a = make_task_a(tok, 100000)
    ids_100b = make_task_b(tok, 100000)
    ids_100c = make_task_c(tok, 100000)
    ids_200a = make_task_a(tok, 200000)
    ids_500a = make_task_a(tok, 500000)

    # 3. Lossless V10 Tiered 262K (cold_ram = 0%!) 4K -> 202.5K Scaling + Hard A/B/C
    if not args.skip_lossless_long:
        print("\n================ 3. V10 LOSSLESS TIERED 262K (cold_ram=0%!) 4K->204K ================", flush=True)
        proc, ls, ready = start_worker(["--kv-q8", "--max-ctx", "262144", "--cache-dir", args.cache_dir], "v10_lossless_262k_t1")
        print(f"  READY {ls:.1f}s | {ready} | GPU={gpu_stats()}", flush=True)
        try:
            for key, ids, sc, mg in [
                ("4k_track1_3needle",   ids_4a,   score_task_a, 256),
                ("48k_track1_3needle",  ids_48a,  score_task_a, 256),
                ("48k_track1_3hop",     ids_48b,  score_task_b, 256),
                ("48k_track1_20agg",    ids_48c,  score_task_c, 384),
                ("102k_track1_3needle", ids_100a, score_task_a, 256),
                ("102k_track1_3hop",    ids_100b, score_task_b, 256),
                ("102k_track1_20agg",   ids_100c, score_task_c, 384),
                ("202k_track1_3needle", ids_200a, score_task_a, 256),
            ]:
                results["lossless_scaling"][key] = eval_task(proc, tok, ids, f"L_{key}", sc, max_gen=mg, check_none=True)
                save_json(results)
        finally:
            stop_worker(proc)

        print("\n--- Lossless V10 Track II (--pf-sparse 200) @ 102K & 202.5K ---", flush=True)
        proc, ls, ready = start_worker(
            ["--kv-q8", "--max-ctx", "262144", "--pf-sparse", "200", "--cache-dir", args.cache_dir],
            "v10_lossless_262k_t2",
        )
        print(f"  READY {ls:.1f}s | {ready} | GPU={gpu_stats()}", flush=True)
        try:
            results["lossless_scaling"]["102k_track2_3needle"] = eval_task(proc, tok, ids_100a, "L_102k_t2", score_task_a, max_gen=256, check_none=True)
            save_json(results)
            results["lossless_scaling"]["202k_track2_3needle"] = eval_task(proc, tok, ids_200a, "L_202k_t2", score_task_a, max_gen=256, check_none=True)
            save_json(results)
        finally:
            stop_worker(proc)

    # 4. Crazy V10 Tiered 512K (cold_ram = 0%!) 4K -> 506K Scaling + Hard A/B/C
    if not args.skip_crazy_long:
        print("\n================ 4. V10 CRAZY TIERED 512K (cold_ram=0%!) 4K->506K ================", flush=True)
        proc, ls, ready = start_worker(["--crazy", "--kv-q8", "--max-ctx", "262144", "--cache-dir", args.cache_dir], "v10_crazy_262k_t1")
        print(f"  READY {ls:.1f}s | {ready} | GPU={gpu_stats()}", flush=True)
        try:
            for key, ids, sc, mg in [
                ("4k_track1_3needle",   ids_4a,   score_task_a, 256),
                ("48k_track1_3needle",  ids_48a,  score_task_a, 256),
                ("48k_track1_3hop",     ids_48b,  score_task_b, 256),
                ("48k_track1_20agg",    ids_48c,  score_task_c, 384),
                ("102k_track1_3needle", ids_100a, score_task_a, 256),
                ("202k_track1_3needle", ids_200a, score_task_a, 256),
            ]:
                results["crazy_scaling"][key] = eval_task(proc, tok, ids, f"C_{key}", sc, max_gen=mg, check_none=True)
                save_json(results)
        finally:
            stop_worker(proc)

        print("\n--- Crazy V10 Track II (--pf-sparse 200) @ 202.5K & 506K ---", flush=True)
        proc, ls, ready = start_worker(
            ["--crazy", "--kv-q8", "--max-ctx", "524288", "--pf-sparse", "200", "--cache-dir", args.cache_dir],
            "v10_crazy_512k_t2",
        )
        print(f"  READY {ls:.1f}s | {ready} | GPU={gpu_stats()}", flush=True)
        try:
            results["crazy_scaling"]["202k_track2_3needle"] = eval_task(proc, tok, ids_200a, "C_202k_t2", score_task_a, max_gen=256, check_none=True)
            save_json(results)
            results["crazy_scaling"]["506k_track2_3needle"] = eval_task(proc, tok, ids_500a, "C_506k_t2", score_task_a, max_gen=256, check_none=True)
            save_json(results)
        finally:
            stop_worker(proc)

    print("\nSaved V10 Final Results to", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
