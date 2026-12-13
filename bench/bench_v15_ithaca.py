#!/usr/bin/env python3
"""V15 ("Return to Ithaca") Final Comprehensive 30-Benchmark Regression & 4K -> 262K Scaling Suite.

Measures 100% apples-to-apples against bench/results_v14_odyssey.json:
  Pre-check: CUDA kernel selftest (--kernel-selftest on BOTH Lossless & Crazy) + cuobjdump 0-stack / 0-spill verification.
  0. Exact Hardware CUDA-Graph Profile (T=1/4/8 Graphs + Sub-ms DFlash2 pos=81/2000 + 816t @ 200K Prefill)
  1. 7,210-token 6-Domain Exact 248K-Vocab PPL (Lossless Q8 <= 2.908933, Crazy Q8 <= 3.185071)
  2. Short-Context 4-Domain Decode Suite (EN Prose, ZH Reasoning, Python Code, JSON Edit; max_gen=256, 0 diffs)
  3. Lossless V15 Ithaca 262K (cold_ram=0%!, Single-Pass 816t GDN + Adaptive sub_T + Disjoint GDN Slab Aliasing,
       Zero-smW IMMA.8816 Prefill HC_up + Fused HC_down_silu_quant (-323 nodes), T>=17 Exact IMMA Prefill,
       512t HMMA Router T=5..16, Zero-SMEM Dead q_dp Skip, 100%-Occ 272-CTA DFlash2 LM + Vec8 Q4 Selector):
       Track I Exact: 4.1K (A), 48.7K (A/B/C), 101.7K (A/B/C), 202.5K (A), 260.8K (A)
       Track II (--pf-sparse 200): 202.5K (A), 260.8K (A)
  4. Crazy V15 Ithaca 262K (100% GPU-Resident KV, 0 PCIe DMA!, Hessian-Optimal hot_frac=0.40):
       Track I Exact: 4.1K (A), 48.7K (A/B/C), 101.7K (A/B/C), 202.5K (A), 260.8K (A)

Writes incrementally to bench/results_v15_ithaca.json and checks all 6 hard Ithaca release gates.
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

OUT_JSON = ROOT / "bench" / "results_v15_ithaca.json"
CUOBJDUMP = r"E:\strata-setup\cuda-portable\bin\cuobjdump.exe"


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


def check_binary_and_selftest(cache_dir: str):
    info = {}
    p_dump = subprocess.run([CUOBJDUMP, "--dump-resource-usage", str(ENGINE)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    nonzero_stacks = sum(1 for ln in p_dump.stdout.splitlines() if re.search(r"STACK:[1-9]", ln))
    info["cuobjdump_exit"] = p_dump.returncode
    info["nonzero_stacks"] = nonzero_stacks

    p_st_ll = subprocess.run(
        [str(ENGINE), "--kv-q8", "--max-ctx", "4096", "--cache-dir", cache_dir, "--kernel-selftest"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    p_st_cr = subprocess.run(
        [str(ENGINE), "--crazy", "--kv-q8", "--max-ctx", "4096", "--cache-dir", cache_dir, "--kernel-selftest"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    info["selftest_ll_exit"] = p_st_ll.returncode
    info["selftest_cr_exit"] = p_st_cr.returncode
    info["selftest_pass"] = (
        p_st_ll.returncode == 0 and "ALL PASS" in p_st_ll.stdout
        and p_st_cr.returncode == 0 and "ALL PASS" in p_st_cr.stdout
    )
    tail_ll = [ln for ln in p_st_ll.stdout.splitlines() if "[selftest]" in ln][-4:]
    tail_cr = [ln for ln in p_st_cr.stdout.splitlines() if "[selftest]" in ln][-4:]
    info["selftest_summary"] = tail_ll + tail_cr
    print(f"  [Precheck] NONZERO_STACKS={nonzero_stacks} | LL_exit={p_st_ll.returncode} CR_exit={p_st_cr.returncode} pass={info['selftest_pass']}", flush=True)
    for ln in info["selftest_summary"]:
        print(f"    {ln}", flush=True)
    return info


def run_profile_summary(cache_dir: str, extra_args):
    info = {}
    # Call 1: --profile (CUDA-Graph T=1/4/8 + Sub-ms DFlash2 Stage Profile at pos=81 & pos=2000)
    cmd1 = [
        str(ENGINE), "--kv-q8", "--max-ctx", "262144", "--cache-dir", cache_dir, "--profile",
    ] + extra_args
    p1 = subprocess.run(cmd1, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    cur_df2_pos = None
    for line in p1.stdout.splitlines():
        m = re.search(r"TRUE CUDA-Graph Differential Ablation \(T=(\d+), full=([0-9.]+) ms, (\d+) nodes\)", line)
        if m:
            info[f"graph_t{m.group(1)}_ms"] = float(m.group(2))
            info[f"graph_t{m.group(1)}_nodes"] = int(m.group(3))
        mp = re.search(r"\[dflash2-sm75\] Stage Profile \(n_ctx=\d+, pos=(\d+), vocab=(\d+)\)", line)
        if mp:
            cur_df2_pos = int(mp.group(1))
            info["df2_vocab"] = int(mp.group(2))
        md = re.search(r"SUM=([0-9.]+) ms \| Graph GPU=([0-9.]+) ms", line)
        if md and cur_df2_pos is not None:
            tag = "pos2000" if cur_df2_pos >= 1000 else f"pos{cur_df2_pos}"
            info[f"df2_{tag}_sum_ms"] = float(md.group(1))
            info[f"df2_{tag}_graph_ms"] = float(md.group(2))

    # Call 2: --profile-prefill 200000
    cmd2 = [
        str(ENGINE), "--kv-q8", "--max-ctx", "262144", "--cache-dir", cache_dir, "--profile-prefill", "200000",
    ] + extra_args
    p2 = subprocess.run(cmd2, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p2.stdout.splitlines():
        m2 = re.search(r"Un-synced full chunk wall time \(T=(\d+), pos=(\d+)\): ([0-9.]+) ms = ([0-9.]+) tok/s", line)
        if m2:
            info["pf_chunk_T"] = int(m2.group(1))
            info["pf_pos"] = int(m2.group(2))
            info["pf_wall_ms"] = float(m2.group(3))
            info["pf_tok_s"] = float(m2.group(4))
        mh = re.search(r"HC \(80x\)\s*:\s*([0-9.]+) ms", line)
        if mh:
            info["pf_hc_ms"] = float(mh.group(1))
        ms = re.search(r"QSA_attn\s*:\s*([0-9.]+) ms", line)
        if ms:
            info["pf_qsa_ms"] = float(ms.group(1))
        mg = re.search(r"MoE_GU\s*:\s*([0-9.]+) ms", line)
        if mg:
            info["pf_moe_gu_ms"] = float(mg.group(1))
        mn = re.search(r"MoE_DN\s*:\s*([0-9.]+) ms", line)
        if mn:
            info["pf_moe_dn_ms"] = float(mn.group(1))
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
        g2 = check_thermal(f"{tag}_post_none")
        res["temp_c"] = max(res["temp_c"], g2["temp_c"])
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
            f"diff={diffs} | acc={sc} | VRAMfree={g['vram_free_mib']}MiB {res['temp_c']}C | RAMfree={rf}GiB",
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


def evaluate_gates(results: dict):
    pre = results.get("precheck", {})
    ppl = results.get("ppl_v15", {})
    ll_ppl = ppl.get("lossless_v15_q8", {}).get("ppl", 99.0)
    cr_ppl = ppl.get("crazy_v15_q8", {}).get("ppl", 99.0)

    total_runs = 0
    zero_diff_runs = 0
    zero_gt50_runs = 0
    max_temp = 0
    acc_ok = True
    acc_failures = []

    for sname, sdict in results.get("short_4domain", {}).items():
        for wname, rec in sdict.items():
            total_runs += 1
            if rec.get("parity_diffs", -1) == 0:
                zero_diff_runs += 1
            if rec.get("none_gt50", 1) == 0 and rec.get("hyb_gt50", 1) == 0:
                zero_gt50_runs += 1

    for sec in ("lossless_scaling", "crazy_scaling"):
        for key, rec in results.get(sec, {}).items():
            total_runs += 1
            if rec.get("parity_diffs", -1) == 0:
                zero_diff_runs += 1
            h_gt = rec.get("hybrid", {}).get("gt50", 1)
            n_gt = rec.get("none", {}).get("gt50", 0)
            if h_gt == 0 and n_gt == 0:
                zero_gt50_runs += 1
            max_temp = max(max_temp, rec.get("temp_c", 0))
            sc = rec.get("accuracy", {})
            if "3needle" in key:
                if sc.get("score", 0) != 3:
                    acc_ok = False
                    acc_failures.append(f"{sec}.{key}:{sc}")
            elif "3hop" in key:
                if sc.get("score", 0) != 4:
                    acc_ok = False
                    acc_failures.append(f"{sec}.{key}:{sc}")
            elif "20agg" in key:
                if sc.get("sev5_hit", 0) != 5 or not sc.get("count_20_mentioned", False):
                    acc_ok = False
                    acc_failures.append(f"{sec}.{key}:{sc}")

    gates = {
        "gate1_zero_stacks_and_selftest": (pre.get("nonzero_stacks", 1) == 0 and pre.get("selftest_pass", False)),
        "gate2_zero_diff_28_of_28": (total_runs == 28 and zero_diff_runs == 28),
        "gate3_ppl_lossless_le_2.908933": (ll_ppl <= 2.908933),
        "gate3_ppl_crazy_le_3.185071": (cr_ppl <= 3.185071),
        "gate4_100pct_accuracy": acc_ok,
        "gate5_gt50_zero_28_of_28_and_temp_le_82c": (total_runs == 28 and zero_gt50_runs == 28 and max_temp <= 82),
        "summary": {
            "total_runs": total_runs,
            "zero_diff_runs": zero_diff_runs,
            "zero_gt50_runs": zero_gt50_runs,
            "max_temp_c": max_temp,
            "lossless_ppl": ll_ppl,
            "crazy_ppl": cr_ppl,
            "acc_failures": acc_failures,
        },
    }
    gates["all_passed"] = all(
        gates[k] for k in (
            "gate1_zero_stacks_and_selftest",
            "gate2_zero_diff_28_of_28",
            "gate3_ppl_lossless_le_2.908933",
            "gate3_ppl_crazy_le_3.185071",
            "gate4_100pct_accuracy",
            "gate5_gt50_zero_28_of_28_and_temp_le_82c",
        )
    )
    return gates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=os.path.join(tempfile.gettempdir(), "qwen4_v13_cache"))
    ap.add_argument("--skip-precheck", action="store_true")
    ap.add_argument("--skip-profile", action="store_true")
    ap.add_argument("--skip-ppl", action="store_true")
    ap.add_argument("--skip-short", action="store_true")
    ap.add_argument("--skip-lossless-long", action="store_true")
    ap.add_argument("--skip-crazy-long", action="store_true")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(TOK_PATH))
    git_rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
    results = json.load(open(OUT_JSON, encoding="utf-8")) if OUT_JSON.exists() else {
        "version": "v15.0-ithaca",
        "git_rev": git_rev,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "precheck": {},
        "profile_262k": {},
        "warm_load_s": {},
        "ppl_v15": {},
        "short_4domain": {},
        "lossless_scaling": {},
        "crazy_scaling": {},
    }
    results["git_rev"] = git_rev
    results["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_json(results)

    # Pre-check: 0 stacks & CUDA kernel selftest (Lossless + Crazy)
    if not args.skip_precheck and not results.get("precheck"):
        print("\n================ PRECHECK: 0-STACK + KERNEL SELFTEST (LL+CR) ================", flush=True)
        results["precheck"] = check_binary_and_selftest(args.cache_dir)
        save_json(results)
        if not results["precheck"]["selftest_pass"] or results["precheck"]["nonzero_stacks"] != 0:
            print("FATAL: Precheck failed!", flush=True)
            sys.exit(2)

    # 0. Hardware CUDA-Graph, Sub-ms DFlash2, & 200K Prefill Profile
    if not args.skip_profile:
        print("\n================ 0. V15 ITHACA CUDA-GRAPH, DFLASH2 & 200K PREFILL PROFILE ================", flush=True)
        for pname, extra in [("lossless_v15_262k", []), ("crazy_v15_262k", ["--crazy"])]:
            if pname in results["profile_262k"]:
                continue
            print(f"[Profile] {pname}...", flush=True)
            info = run_profile_summary(args.cache_dir, extra)
            results["profile_262k"][pname] = info
            save_json(results)
            print(f"  -> {info}", flush=True)

    # 1. Exact 7,210-token 6-Domain PPL
    if not args.skip_ppl:
        print("\n================ 1. V15 ITHACA EXACT 7,210-TOK 6-DOMAIN PPL ================", flush=True)
        for pname, pflags in [
            ("lossless_v15_q8", ["--kv-q8", "--tiered-kv", "0", "--cache-dir", args.cache_dir]),
            ("crazy_v15_q8",    ["--crazy", "--kv-q8", "--tiered-kv", "0", "--cache-dir", args.cache_dir]),
        ]:
            if pname in results["ppl_v15"]:
                continue
            print(f"[PPL 7.2K] {pname}...", flush=True)
            r = run_eval_ppl_v10(pflags)
            results["ppl_v15"][pname] = r
            save_json(results)
            print(f"  -> PPL={r['ppl']:.6f} MEAN_NLL={r['mean_nll']:.6f} ({r['tokens']}t @ {r['tok_s']:.1f} t/s)", flush=True)

    # 2. Short-Context 4-Domain Suite (EN, ZH, Python, JSON — apples-to-apples max_gen=256!)
    if not args.skip_short:
        print("\n================ 2. V15 ITHACA SHORT-CONTEXT 4-DOMAIN SUITE ================", flush=True)
        short_cfgs = [
            ("lossless_v15_262k", ["--kv-q8", "--cache-dir", args.cache_dir], 262144),
            ("crazy_v15_262k",    ["--crazy", "--kv-q8", "--cache-dir", args.cache_dir], 262144),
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

    # Build long-context prompts once (exact V12/V13/V14 target lengths + full 260.8K window!)
    ids_4a   = make_task_a(tok, 4096)
    ids_48a  = make_task_a(tok, 48000)
    ids_48b  = make_task_b(tok, 48000)
    ids_48c  = make_task_c(tok, 48000)
    ids_100a = make_task_a(tok, 100000)
    ids_100b = make_task_b(tok, 100000)
    ids_100c = make_task_c(tok, 100000)
    ids_200a = make_task_a(tok, 200000)
    ids_260a = make_task_a(tok, 257500)

    # 3. Lossless V15 Ithaca 262K (cold_ram=0%!) 4.1K -> 260.8K Track I Exact + Track II Sparse Prefill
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
            print("\n================ 3. V15 ITHACA LOSSLESS 262K (cold_ram=0%!) 4.1K->260.8K ================", flush=True)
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
            print("\n--- Lossless V15 Ithaca Track II (--pf-sparse 200) @ 202.5K & 260.8K ---", flush=True)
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

    # 4. Crazy V15 Ithaca 262K (100% GPU-Resident KV, 0 PCIe DMA!) 4.1K -> 260.8K Track I Exact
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
            print("\n================ 4. V15 ITHACA CRAZY 262K (100% GPU KV, 0 PCIe DMA!) 4.1K->260.8K ================", flush=True)
            proc, ls, ready = start_worker(["--crazy", "--kv-q8", "--cache-dir", args.cache_dir], max_ctx=262144)
            print(f"  READY {ls:.2f}s | {ready} | GPU={gpu_stats()}", flush=True)
            try:
                for key, ids, sc, mg in c_todo:
                    results["crazy_scaling"][key] = eval_task(proc, tok, ids, f"C_{key}", sc, max_gen=mg, check_none=True)
                    save_json(results)
            finally:
                stop_worker(proc)

    results["gates"] = evaluate_gates(results)
    save_json(results)
    print("\n================ V15 ITHACA HARD-GATE VERDICT ================", flush=True)
    print(json.dumps(results["gates"], indent=2), flush=True)
    print("\nSaved V15 Ithaca Final Results to", OUT_JSON, flush=True)
    if not results["gates"]["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
