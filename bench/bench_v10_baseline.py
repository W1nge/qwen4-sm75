#!/usr/bin/env python3
"""High-Precision V10 Golden Benchmark & Quest-Sparse Boundary Suite for qwen4-sm75.

Provides clean, non-refusal, high-signal benchmarks designed to guide V10 development:
  1. Multi-Domain Exact 248K-Vocab PPL (bench/ppl_corpus_v10.csv, 7,210 tokens across 6 domains)
  2. Short-Context 4-Domain Decode Suite (EN Prose, ZH Reasoning, Python Code, JSON Edit)
  3. Long-Context Task A: Non-Refusal 3-Needle Exact Extraction (15% / 50% / 85%)
  4. Long-Context Task B: Hard 3-Hop Cross-Reference Chain (15% -> 55% -> 85%, hidden pointers!)
  5. Long-Context Task C: Hard Dense 20-Event Global Aggregation (20 dispersed blocks @ 5%..95%)
     — Ultimate torture test for Quest Sparse K_top (64 / 101 / 160 / 256) vs 100% Exact Dense!

Saves structured JSON incrementally to bench/results_v10_baseline.json.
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
from bench_turbo_v3 import ENGINE, TOK_PATH, start_worker, run_gen, gpu_stats
from bench_v6 import stop_worker
from bench_v8 import clear_cache, EOS_CSV

ROOT = pathlib.Path(__file__).resolve().parent.parent
PPL_V10_CSV = ROOT / "bench" / "ppl_corpus_v10.csv"
OUT_JSON = ROOT / "bench" / "results_v10_baseline.json"

# --- Deterministic Non-Repetitive Telemetry Filler Generator (Zero Safety Refusal!) ---
_SUBSYS = ["COOLANT", "THRUSTER", "GYRO", "SOLAR", "BATTERY", "TRANSPONDER", "OPTICS", "RADIATOR", "VALVE", "PUMP"]
_SECTORS = ["NORTH", "SOUTH", "EAST", "WEST", "CORE", "DECK-A", "DECK-B", "RING-1", "RING-2", "BAY-4"]
_STATES = ["NOMINAL", "STABLE", "TRACKING", "CALIBRATED", "BALANCED", "VERIFIED", "ONLINE", "PASSIVE"]

def _filler_line(i: int) -> str:
    sub = _SUBSYS[i % len(_SUBSYS)]
    sec = _SECTORS[(i * 7 + 3) % len(_SECTORS)]
    st  = _STATES[(i * 11 + 5) % len(_STATES)]
    t_k = 270.0 + ((i * 37) % 450) * 0.1
    v_b = 44.0 + ((i * 53) % 600) * 0.01
    mhz = 110.0 + ((i * 89) % 500) * 0.1
    crc = ((i * 2654435761) ^ (i * 1013904223)) & 0xFFFF
    return f"[LOG-{i:05d}] sector={sec} unit={sub}-{(i % 9) + 1} status={st} temp={t_k:.1f}K volt={v_b:.2f}V freq={mhz:.1f}MHz crc={crc:04X}\n"


def _build_haystack(tok: Tokenizer, target_tokens: int, inserts: list, question: str) -> list:
    """inserts: list of (frac in (0,1), text_line). Returns exact token IDs (~target_tokens)."""
    header = "<|im_start|>user\nBelow is a continuous spacecraft engineering telemetry archive. Read carefully and answer the question at the end.\n\n"
    footer = f"\n{question}<|im_end|>\n<|im_start|>assistant\n<|thought|>\n</|thought|>\n"
    # Note: disable long thinking preamble? Wait: keep standard Qwen4 chat template so model answers naturally!
    footer = f"\n{question}<|im_end|>\n<|im_start|>assistant\n"
    h_ids = tok.encode(header).ids
    f_ids = tok.encode(footer).ids
    body_budget = max(512, target_tokens - len(h_ids) - len(f_ids))

    # Estimate ~28 tokens per filler line, then trim/grow cleanly to within ~1% of target_tokens
    sample_len = len(tok.encode(_filler_line(1234)).ids)
    est_lines = max(40, int(body_budget / max(1, sample_len)))

    # Map fractional positions to line indices
    ins_map = {}
    for frac, txt in inserts:
        li = max(2, min(est_lines - 3, int(round(frac * est_lines))))
        while li in ins_map:
            li += 1
        ins_map[li] = txt

    lines = []
    for i in range(est_lines):
        if i in ins_map:
            lines.append(ins_map[i])
        lines.append(_filler_line(i))
    body_ids = tok.encode("".join(lines)).ids

    # If slightly short, append more filler lines after last insert; if slightly long, rebuild with exact ratio
    if len(body_ids) > body_budget * 1.03 or len(body_ids) < body_budget * 0.97:
        scale = body_budget / max(1, len(body_ids))
        est_lines2 = max(40, int(round(est_lines * scale)))
        ins_map2 = {}
        for frac, txt in inserts:
            li = max(2, min(est_lines2 - 3, int(round(frac * est_lines2))))
            while li in ins_map2:
                li += 1
            ins_map2[li] = txt
        lines2 = []
        for i in range(est_lines2):
            if i in ins_map2:
                lines2.append(ins_map2[i])
            lines2.append(_filler_line(i))
        body_ids = tok.encode("".join(lines2)).ids

    return h_ids + body_ids + f_ids


# --- Task A: Non-Refusal 3-Needle Exact Recall ---
TASK_A_NEEDLES = [
    ("alpha", "ORBIT-7492-SIGMA"),
    ("beta",  "QUARTZ-8815-DELTA"),
    ("gamma", "NEBULA-3061-KAPPA"),
]
def make_task_a(tok: Tokenizer, target_tokens: int) -> list:
    inserts = [
        (0.15, "[ARCHIVE-NOTE] Subsystem Alpha-Prime telemetry identifier = ORBIT-7492-SIGMA, coolant target = 294.7K.\n"),
        (0.50, "[ARCHIVE-NOTE] Subsystem Beta-Core calibration checksum = QUARTZ-8815-DELTA, bus voltage = 47.82V.\n"),
        (0.85, "[ARCHIVE-NOTE] Subsystem Gamma-Node relay operator tag = NEBULA-3061-KAPPA, carrier frequency = 142.35MHz.\n"),
    ]
    q = (
        "Question: Extract all three archived engineering reference values (Alpha-Prime telemetry identifier and coolant target, "
        "Beta-Core calibration checksum and bus voltage, and Gamma-Node relay operator tag and carrier frequency), "
        "then write a concise 150-word operational margin summary across all three subsystems."
    )
    return _build_haystack(tok, target_tokens, inserts, q)

def score_task_a(text: str) -> dict:
    det = {k: (v in text) for k, v in TASK_A_NEEDLES}
    return {"score": sum(det.values()), "max": 3, "detail": det}


# --- Task B: Hard 3-Hop Cross-Reference Chain (Intermediate keys hidden from prompt!) ---
TASK_B_HOPS = [
    ("hop1_link",  "LINK-X42"),
    ("hop2_audit", "AUDIT-91"),
    ("hop3_code",  "ZENITH-5509-OMEGA"),
    ("hop3_temp",  "18.45"),
]
def make_task_b(tok: Tokenizer, target_tokens: int) -> list:
    inserts = [
        (0.15, "[ROUTING-RECORD] Station-K9 primary diagnostic chain starts here -> follow pointer token LINK-X42.\n"),
        (0.55, "[ROUTING-RECORD] Pointer token LINK-X42 resolves to Subsystem SECTOR-M7 -> inspect final audit key AUDIT-91.\n"),
        (0.85, "[ROUTING-RECORD] Final audit key AUDIT-91 records thermal margin = 18.45 C and final reference code = ZENITH-5509-OMEGA.\n"),
    ]
    q = (
        "Question: Starting from Station-K9, trace the multi-hop routing record chain step by step through the archive "
        "and report each intermediate token/key, the final reference code, and the exact thermal margin in Celsius."
    )
    return _build_haystack(tok, target_tokens, inserts, q)

def score_task_b(text: str) -> dict:
    det = {k: (v in text) for k, v in TASK_B_HOPS}
    return {"score": sum(det.values()), "max": 4, "detail": det}


# --- Task C: Hard Dense 20-Event Global Aggregation (Torture test for Quest Sparse!) ---
TASK_C_SEV5_IDS = ["AE-03", "AE-07", "AE-12", "AE-16", "AE-19"]
TASK_C_SEVS = [2, 3, 5, 1, 4, 2, 5, 3, 2, 4, 1, 5, 3, 2, 4, 5, 1, 3, 5, 2] # len=20, sum=62, count(sev==5)=5
def make_task_c(tok: Tokenizer, target_tokens: int) -> list:
    inserts = []
    for idx in range(20):
        frac = 0.04 + idx * (0.91 / 19.0) # evenly spread 4% .. 95%
        eid = f"AE-{idx+1:02d}"
        sev = TASK_C_SEVS[idx]
        inserts.append((frac, f"[ALERT-EVENT] id={eid} severity={sev} subsystem={_SUBSYS[idx % len(_SUBSYS)]} action=LOGGED\n"))
    q = (
        "Question: Scan the ENTIRE telemetry archive from beginning to end. "
        "1) List EVERY ALERT-EVENT id that has severity=5 (format: AE-XX). "
        "2) Report the exact total number of ALERT-EVENT entries across the entire archive. "
        "Be concise and output the exact list and total count first."
    )
    return _build_haystack(tok, target_tokens, inserts, q)

def score_task_c(text: str) -> dict:
    found_sev5 = {eid: (eid in text) for eid in TASK_C_SEV5_IDS}
    n_sev5 = sum(found_sev5.values())
    # Check if total count 20 is accurately reported
    count_20 = bool(re.search(r"\b20\b", text))
    return {"sev5_hit": n_sev5, "sev5_max": 5, "count_20_mentioned": count_20, "detail": found_sev5}


# --- Task D: Short-Context 4-Domain Suite ---
SHORT_WORKLOADS = [
    ("en_prose", "<|im_start|>user\nWrite a concise technical explanation of why batch-1 LLM decoding is memory-bandwidth bound while long-context prefill is compute bound on modern GPUs.<|im_end|>\n<|im_start|>assistant\n"),
    ("zh_reason", "<|im_start|>user\n从第一性原理出发，简洁分析为什么在22GB显存显卡上用CPU运行15%最冷MoE专家可以接近全GPU无损速度。<|im_end|>\n<|im_start|>assistant\n"),
    ("py_code", "<|im_start|>user\nWrite a clean, self-contained Python class implementing a thread-safe LRU cache with TTL expiration and O(1) get/put operations using OrderedDict, plus 3 unit tests.<|im_end|>\n<|im_start|>assistant\n"),
    ("json_edit", "<|im_start|>user\nConvert the following server config into a strict JSON object with fields host, port, max_ctx, kv_format, cold_exp_ram_pct, and speculative_mode, adding sensible defaults for RTX 2080 Ti 22GB: host=0.0.0.0, port=8000, ctx=262144, kv=Q8_0, cold=16, spec=hybrid.<|im_end|>\n<|im_start|>assistant\n"),
]


def run_eval_ppl_v10(extra_flags: list, corpus: pathlib.Path = PPL_V10_CSV) -> dict:
    cmd = [str(ENGINE), "--eval-ppl", str(corpus), "--max-ctx", "8192"] + list(extra_flags)
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    m = re.search(r"PPL=([0-9.]+)\s+MEAN_NLL=([0-9.]+)\s+TOKENS=(\d+)\s+MS=([0-9.]+)\s+TOK_S=([0-9.]+)", out)
    if not m:
        raise RuntimeError(f"eval-ppl failed (rc={res.returncode}):\n{out[-1200:]}")
    return {
        "ppl": float(m.group(1)),
        "mean_nll": float(m.group(2)),
        "tokens": int(m.group(3)),
        "ms": float(m.group(4)),
        "tok_s": float(m.group(5)),
    }


def save_json(data: dict):
    tmp = OUT_JSON.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(OUT_JSON)


def eval_long_task(proc, tok, ids, tag, scorer, max_gen=320):
    clear_cache(proc)
    ih, sh = run_gen(proc, ids, max_gen, "hybrid", f"{tag}_hyb", eos_csv=EOS_CSV)
    in_, sn = run_gen(proc, ids, max_gen, "none", f"{tag}_none", eos_csv=EOS_CSV)
    th = tok.decode(ih)
    diffs = sum(1 for a, b in zip(ih, in_) if a != b) + abs(len(ih) - len(in_))
    pp_s = sh["pp_ms"] / 1000.0
    g = gpu_stats()
    sc = scorer(th)
    return {
        "prompt_tokens": len(ids),
        "pp_ms": round(sh["pp_ms"], 1),
        "pp_tok_s": round(len(ids) / max(pp_s, 1e-6), 1),
        "none": {
            "tok_s": round(sn["tok_s"], 2),
            "max_gap_ms": round(sn["max_gap_ms"], 2),
            "gt50": sn.get("gt50", 0),
        },
        "hybrid": {
            "tok_s": round(sh["tok_s"], 2),
            "avg_acc": sh.get("avg_acc", 0.0),
            "max_gap_ms": round(sh["max_gap_ms"], 2),
            "gt50": sh.get("gt50", 0),
        },
        "parity_diffs": diffs,
        "accuracy": sc,
        "vram_free_mib": g["vram_free_mib"],
        "temp_c": g["temp_c"],
        "preview": th[:240],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=os.path.join(tempfile.gettempdir(), "qwen4_sm75_v10pre_cache"))
    ap.add_argument("--quest-sweep", action="store_true", help="Run Unknown #3 Quest Sparse K_top accuracy boundary sweep")
    ap.add_argument("--baseline", action="store_true", help="Run full high-precision V10 golden baseline")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(TOK_PATH))
    results = json.load(open(OUT_JSON, encoding="utf-8")) if OUT_JSON.exists() else {
        "version": "v9.5-to-v10-baseline",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ppl_v10": {},
        "quest_accuracy_sweep_48k": {},
        "short_4domain": {},
        "long_262k_hard": {},
    }

    if args.quest_sweep:
        print("\n================ STEP 4: QUEST SPARSE ACCURACY BOUNDARY SWEEP @ 48.8K ================", flush=True)
        ids_a = make_task_a(tok, 48000)
        ids_b = make_task_b(tok, 48000)
        ids_c = make_task_c(tok, 48000)
        print(f"48K prompts: TaskA={len(ids_a)}t | TaskB(3-hop)={len(ids_b)}t | TaskC(20-event agg)={len(ids_c)}t", flush=True)

        configs = [
            ("lossless_exact_dense",   ["--kv-q8", "--max-ctx", "262144", "--cold-exp-ram", "16", "--full-draft-head", "--prefix-cache-mb", "4096", "--cache-dir", args.cache_dir]),
            ("lossless_quest_k220",    ["--kv-q8", "--max-ctx", "262144", "--cold-exp-ram", "16", "--full-draft-head", "--qsa-sparse", "220", "--prefix-cache-mb", "4096", "--cache-dir", args.cache_dir]),
            ("lossless_quest_k160",    ["--kv-q8", "--max-ctx", "262144", "--cold-exp-ram", "16", "--full-draft-head", "--qsa-sparse", "160", "--prefix-cache-mb", "4096", "--cache-dir", args.cache_dir]),
            ("lossless_quest_k101",    ["--kv-q8", "--max-ctx", "262144", "--cold-exp-ram", "16", "--full-draft-head", "--qsa-sparse", "101", "--prefix-cache-mb", "4096", "--cache-dir", args.cache_dir]),
            ("lossless_quest_k64",     ["--kv-q8", "--max-ctx", "262144", "--cold-exp-ram", "16", "--full-draft-head", "--qsa-sparse", "64",  "--prefix-cache-mb", "4096", "--cache-dir", args.cache_dir]),
            ("crazy_exact_dense",      ["--crazy", "--kv-q8", "--max-ctx", "262144", "--prefix-cache-mb", "4096", "--cache-dir", args.cache_dir]),
            ("crazy_quest_k101",       ["--crazy", "--kv-q8", "--max-ctx", "262144", "--qsa-sparse", "101", "--prefix-cache-mb", "4096", "--cache-dir", args.cache_dir]),
        ]
        for cname, cflags in configs:
            print(f"\n--- Sweep: {cname} ---", flush=True)
            proc, ls, ready = start_worker(cflags, cname)
            print(f"  READY {ls:.1f}s | {ready} | GPU={gpu_stats()}", flush=True)
            try:
                ra = eval_long_task(proc, tok, ids_a, f"{cname}_A", score_task_a, max_gen=256)
                rb = eval_long_task(proc, tok, ids_b, f"{cname}_B", score_task_b, max_gen=256)
                rc = eval_long_task(proc, tok, ids_c, f"{cname}_C", score_task_c, max_gen=384)
                results["quest_accuracy_sweep_48k"][cname] = {"task_a_3needle": ra, "task_b_3hop": rb, "task_c_20event_agg": rc}
                save_json(results)
                print(f"  [A 3-Needle] {ra['accuracy']['score']}/3 | NONE={ra['none']['tok_s']} HYB={ra['hybrid']['tok_s']} diff={ra['parity_diffs']} gt50={ra['hybrid']['gt50']}", flush=True)
                print(f"  [B 3-Hop   ] {rb['accuracy']['score']}/4 ({rb['accuracy']['detail']}) | NONE={rb['none']['tok_s']} HYB={rb['hybrid']['tok_s']} diff={rb['parity_diffs']}", flush=True)
                print(f"  [C 20-Agg  ] sev5={rc['accuracy']['sev5_hit']}/5 count20={rc['accuracy']['count_20_mentioned']} | NONE={rc['none']['tok_s']} HYB={rc['hybrid']['tok_s']} diff={rc['parity_diffs']}", flush=True)
            finally:
                stop_worker(proc)

    if args.baseline:
        print("\n================ STEP 5: HIGH-PRECISION V10 GOLDEN BASELINE ================", flush=True)
        # 1. Exact 7,210-token Multi-Domain PPL across all 4 flagship configs!
        ppl_cfgs = [
            ("lossless_allgpu_q8",       ["--kv-q8", "--full-draft-head", "--cache-dir", args.cache_dir]),
            ("lossless_v95_coexec_c16",  ["--kv-q8", "--cold-exp-ram", "16", "--full-draft-head", "--cache-dir", args.cache_dir]),
            ("turbo_v8_q8",              ["--turbo", "--kv-q8", "--cache-dir", args.cache_dir]),
            ("crazy_v9_q8",              ["--crazy", "--kv-q8", "--cache-dir", args.cache_dir]),
        ]
        for pname, pflags in ppl_cfgs:
            print(f"[PPL 7.2K] {pname}...", flush=True)
            r = run_eval_ppl_v10(pflags)
            results["ppl_v10"][pname] = r
            save_json(results)
            print(f"  -> PPL={r['ppl']:.6f} MEAN_NLL={r['mean_nll']:.6f} ({r['tokens']}t @ {r['tok_s']:.1f} t/s)", flush=True)

        # 2. Short-context 4-domain suite: All-GPU Lossless vs v9.5 CoExec 262K (cold=16) vs Crazy v9 (262K)
        short_cfgs = [
            ("lossless_allgpu_8k",       ["--kv-q8", "--max-ctx", "8192",   "--full-draft-head", "--cache-dir", args.cache_dir]),
            ("lossless_v95_c16_262k",    ["--kv-q8", "--max-ctx", "262144", "--cold-exp-ram", "16", "--full-draft-head", "--cache-dir", args.cache_dir]),
            ("crazy_v9_262k",            ["--crazy", "--kv-q8", "--max-ctx", "262144", "--cache-dir", args.cache_dir]),
        ]
        for sname, sflags in short_cfgs:
            print(f"\n[Short 4-Domain] {sname}...", flush=True)
            proc, ls, ready = start_worker(sflags, sname)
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
                    print(f"  {wname:10s}: NONE={sn['tok_s']:6.2f} (gap={sn['max_gap_ms']:4.1f}) | HYB={sh['tok_s']:6.2f} (acc={sh['avg_acc']:.2f} gap={sh['max_gap_ms']:4.1f}) | diff={diffs}", flush=True)
                results["short_4domain"][sname] = s_res
                save_json(results)
            finally:
                stop_worker(proc)

        # 3. Hard 102K + 204K Lossless-Weights + Quest Sparse Flatline test (weight-lossless 262K horizontal curve!)
        print("\n[Long 102K/204K Weight-Lossless + Quest-160 Flatline Check]...", flush=True)
        ids_100a = make_task_a(tok, 100000)
        ids_100b = make_task_b(tok, 100000)
        ids_100c = make_task_c(tok, 100000)
        ids_200a = make_task_a(tok, 200000)
        proc, ls, ready = start_worker(
            ["--kv-q8", "--max-ctx", "262144", "--cold-exp-ram", "16", "--full-draft-head",
             "--qsa-sparse", "160", "--prefix-cache-mb", "7168", "--cache-dir", args.cache_dir],
            "lossless_v95_quest160"
        )
        try:
            r100a = eval_long_task(proc, tok, ids_100a, "lq160_100k_A", score_task_a, max_gen=256)
            r100b = eval_long_task(proc, tok, ids_100b, "lq160_100k_B", score_task_b, max_gen=256)
            r100c = eval_long_task(proc, tok, ids_100c, "lq160_100k_C", score_task_c, max_gen=384)
            r200a = eval_long_task(proc, tok, ids_200a, "lq160_200k_A", score_task_a, max_gen=256)
            results["long_262k_hard"]["lossless_v95_c16_quest160"] = {
                "100k_3needle": r100a, "100k_3hop": r100b, "100k_20agg": r100c, "200k_3needle": r200a,
            }
            save_json(results)
            for k, r in [("100k_A", r100a), ("100k_B", r100b), ("100k_C", r100c), ("200k_A", r200a)]:
                print(f"  {k}: PP={r['pp_tok_s']} | NONE={r['none']['tok_s']} HYB={r['hybrid']['tok_s']} diff={r['parity_diffs']} acc={r['accuracy']} free={r['vram_free_mib']}MiB", flush=True)
        finally:
            stop_worker(proc)

    print("\nSaved V10 baseline to", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
