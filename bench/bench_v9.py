#!/usr/bin/env python3
"""Full v9 ("Project Flatline") 0 -> 262K benchmark suite for qwen4-sm75 on RTX 2080 Ti 22GB.

Measures apples-to-apples 0 -> 262K scaling curves (4K, 48.8K, 102.0K, 204.1K, 261.2K)
with fixed --kv-q8 (Q8_0) KV cache across three cleanly separated tracks:
  1. Track I   : Lossless v9 262K  (--kv-q8 --max-ctx 262144 --cold-exp-ram 18 --full-draft-head)
                 100% weight-lossless UD-IQ4_XS + exact dense Q8_0 attention + UVA cold-expert pinning
  2. Track II-A: Crazy v9 Dense    (--crazy --kv-q8 --max-ctx 262144)
                 100% exact dense Q8_0 attention (k_qsa_imma_verify + k_qsa_hmma_f16_prefill)
  3. Track II-B: Crazy v9 Flatline (--crazy --kv-q8 --max-ctx 262144 --qsa-sparse 101)
                 68-SM Radix Quest Min/Max block-sparse QSA (136-split 1-wave exact saturation)

Also verifies:
  - Exact 248,320-vocab Perplexity on bench/ppl_corpus_v8.csv (Lossless v9 & Crazy v9 --kv-q8)
  - Bit-exact 0-diff parity between GPU-resident Lossless and Track I Cold-Expert UVA Lossless
  - Strict 0-diff internal parity (none == hybrid), 3/3 non-repetitive multi-needle recall,
    gt50 stall counters, VRAM headroom, and GPU thermals at every context length.

Saves incremental results to bench/results_v9.json.
"""
import json
import os
import pathlib
import sys
import tempfile
import time
from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from bench_turbo_v3 import TOK_PATH, start_worker, run_gen, gpu_stats
from bench_v6 import stop_worker
from bench_v8 import make_nonrep_multineedle, run_eval_ppl, clear_cache, EOS_CSV

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "bench" / "results_v9.json"

Q_ALL3 = (
    "Question: List all three critical values found in the logs (Alpha-Prime vault passcode, "
    "Beta-Core calibration checksum and bus voltage, and Gamma-Node operator code and relay frequency), "
    "then write a structured 200-word incident readiness report analyzing operational margins across all three subsystems."
)
NEEDLES = [
    ("alpha", "ORBIT-7492-SIGMA"),
    ("beta",  "QUARTZ-8815-DELTA"),
    ("gamma", "NEBULA-3061-KAPPA"),
]
TARGETS = [
    ("4k",   4096),
    ("48k",  48000),
    ("100k", 100000),
    ("200k", 200000),
    ("256k", 256000),
]


def save_json(data):
    tmp = OUT_JSON.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(OUT_JSON)


def check_needles(text: str):
    det = {k: (v in text) for k, v in NEEDLES}
    return sum(1 for ok in det.values() if ok), det


def run_track_curve(tok: Tokenizer, prompts: dict, track_name: str, extra_flags: list, results: dict):
    print(f"\n==================== {track_name} ====================", flush=True)
    proc, load_s, ready = start_worker(extra_flags, track_name)
    boot_gpu = gpu_stats()
    print(f"[{track_name}] READY in {load_s:.2f}s | {ready} | GPU={boot_gpu}", flush=True)

    track_res = {
        "flags": extra_flags,
        "load_s": round(load_s, 2),
        "ready_line": ready,
        "boot_gpu": boot_gpu,
        "points": {},
    }
    results["tracks"][track_name] = track_res
    save_json(results)

    try:
        for tag, ids in prompts.items():
            clear_cache(proc)
            n_prompt = len(ids)
            print(f"\n[{track_name}] --- {tag} ({n_prompt} prompt tokens) ---", flush=True)

            # Run hybrid FIRST so PrefixCache saves both engine KV+GDN AND DFlash2 ring;
            # then none restores in ~0.1-0.35s for 0-diff parity & pure bare decode speed!
            ih, sh = run_gen(proc, ids, 256, "hybrid", f"{track_name}_{tag}_hyb", eos_csv=EOS_CSV)
            th = tok.decode(ih)
            nh, dh = check_needles(th)
            pp_s = sh["pp_ms"] / 1000.0
            pp_tok_s = n_prompt / max(pp_s, 1e-6)
            sh["pp_tok_s"] = round(pp_tok_s, 1)

            in_, sn = run_gen(proc, ids, 256, "none", f"{track_name}_{tag}_none", eos_csv=EOS_CSV)
            tn = tok.decode(in_)
            nn, dn = check_needles(tn)
            diffs = sum(1 for a, b in zip(ih, in_) if a != b) + abs(len(ih) - len(in_))
            g = gpu_stats()

            pt = {
                "prompt_tokens": n_prompt,
                "pp_ms": round(sh["pp_ms"], 1),
                "ttft_s": round(pp_s, 2),
                "pp_tok_s": round(pp_tok_s, 1),
                "hybrid": {
                    "tok_s": round(sh["tok_s"], 2),
                    "n_gen": len(ih),
                    "avg_acc": sh.get("avg_acc", 0.0),
                    "max_gap_ms": round(sh["max_gap_ms"], 2),
                    "gt20": sh.get("gt20", 0),
                    "gt50": sh.get("gt50", 0),
                    "gt100": sh.get("gt100", 0),
                    "needles_hit": nh,
                    "needles_detail": dh,
                    "temp_c": sh.get("temp_c", g["temp_c"]),
                    "vram_free_mib": sh.get("vram_free_mib", g["vram_free_mib"]),
                },
                "none": {
                    "tok_s": round(sn["tok_s"], 2),
                    "n_gen": len(in_),
                    "restore_ms": round(sn["pp_ms"], 1),
                    "prefix_hit": sn.get("prefix_hit", 0),
                    "max_gap_ms": round(sn["max_gap_ms"], 2),
                    "gt20": sn.get("gt20", 0),
                    "gt50": sn.get("gt50", 0),
                    "gt100": sn.get("gt100", 0),
                    "needles_hit": nn,
                    "needles_detail": dn,
                    "temp_c": sn.get("temp_c", g["temp_c"]),
                    "vram_free_mib": sn.get("vram_free_mib", g["vram_free_mib"]),
                },
                "parity_diffs": diffs,
                "answer_preview": th[:260],
            }
            track_res["points"][tag] = pt
            save_json(results)
            print(
                f"  pp={pp_s:.2f}s ({pp_tok_s:.1f} t/s) | "
                f"NONE={sn['tok_s']:.2f} t/s (gap={sn['max_gap_ms']:.1f}ms gt50={sn['gt50']} hit={sn.get('prefix_hit',0)}) | "
                f"HYB={sh['tok_s']:.2f} t/s (gap={sh['max_gap_ms']:.1f}ms gt50={sh['gt50']} acc={sh.get('avg_acc',0):.2f}) | "
                f"needles={nh}/3 diffs={diffs} temp={g['temp_c']}C free={g['vram_free_mib']}MiB",
                flush=True,
            )
    finally:
        stop_worker(proc)


def main():
    t0 = time.perf_counter()
    tok = Tokenizer.from_file(str(TOK_PATH))
    cache_dir = os.path.join(tempfile.gettempdir(), "qwen4_sm75_v9_prof_cache")
    os.makedirs(cache_dir, exist_ok=True)

    prompts = {}
    for tag, tgt in TARGETS:
        prompts[tag] = make_nonrep_multineedle(tok, tgt, Q_ALL3)
    print(
        "[bench_v9] Prompt lengths: " + ", ".join(f"{k}={len(v)}t" for k, v in prompts.items()),
        flush=True,
    )

    results = {
        "version": "v9-flatline",
        "kv_format": "Q8_0",
        "max_ctx": 262144,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ppl_table": {},
        "lossless_uva_bit_exact_check": {},
        "tracks": {},
    }

    # 1. Exact 248K-vocab PPL Gate (ppl_corpus_v8.csv)
    print("\n==================== 1. Exact 248K-Vocab PPL Gate ====================", flush=True)
    ppl_ll = run_eval_ppl(["--kv-q8", "--cache", cache_dir])
    ppl_cz = run_eval_ppl(["--crazy", "--kv-q8", "--cache", cache_dir])
    results["ppl_table"]["lossless_v9_q8"] = ppl_ll
    results["ppl_table"]["crazy_v9_q8"] = ppl_cz
    print(f"  Lossless v9 (--kv-q8)      : PPL={ppl_ll['ppl']:.4f} tok_s={ppl_ll['tok_s']:.1f}", flush=True)
    print(f"  Crazy v9 (--crazy --kv-q8) : PPL={ppl_cz['ppl']:.4f} tok_s={ppl_cz['tok_s']:.1f}", flush=True)
    save_json(results)

    # 2. Track I Cold-Expert UVA vs All-GPU Lossless Bit-Exact 0-Diff Verification
    print("\n==================== 2. Lossless UVA Bit-Exact Check ====================", flush=True)
    short_p = tok.encode(
        "<|im_start|>user\nExplain the key trade-offs between FlashAttention-2 and Gated DeltaNet in long-context inference in 120 words.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        add_special_tokens=False,
    ).ids
    p_ref, l_ref, _ = start_worker(["--kv-q8", "--max-ctx", "8192", "--cache", cache_dir], "ll_gpu_ref")
    i_ref, s_ref = run_gen(p_ref, short_p, 128, "none", "ll_gpu_ref_none", eos_csv=EOS_CSV)
    stop_worker(p_ref)

    p_uva, l_uva, _ = start_worker(
        ["--kv-q8", "--max-ctx", "262144", "--cold-exp-ram", "18", "--full-draft-head", "--cache", cache_dir],
        "ll_uva_check",
    )
    i_uva, s_uva = run_gen(p_uva, short_p, 128, "none", "ll_uva_none", eos_csv=EOS_CSV)
    stop_worker(p_uva)
    diff_uva_ref = sum(1 for a, b in zip(i_ref, i_uva) if a != b) + abs(len(i_ref) - len(i_uva))
    results["lossless_uva_bit_exact_check"] = {
        "n_tokens": len(i_ref),
        "gpu_ref_tok_s": round(s_ref["tok_s"], 2),
        "uva_18pct_tok_s": round(s_uva["tok_s"], 2),
        "diff_vs_gpu_ref": diff_uva_ref,
    }
    print(
        f"  GPU-Ref={s_ref['tok_s']:.2f} t/s vs UVA-18%={s_uva['tok_s']:.2f} t/s | diff_vs_gpu_ref={diff_uva_ref}",
        flush=True,
    )
    save_json(results)

    # 3. Track II-B: Crazy v9 Flatline (--qsa-sparse 101) — Full 4K -> 261K Curve
    run_track_curve(
        tok, prompts, "crazy_v9_flatline",
        ["--crazy", "--kv-q8", "--max-ctx", "262144", "--qsa-sparse", "101",
         "--prefix-cache-mb", "7168", "--cache", cache_dir],
        results,
    )

    # 4. Track II-A: Crazy v9 Dense (100% Exact Dense Q8_0) — Full 4K -> 261K Curve
    run_track_curve(
        tok, prompts, "crazy_v9_dense",
        ["--crazy", "--kv-q8", "--max-ctx", "262144",
         "--prefix-cache-mb", "7168", "--cache", cache_dir],
        results,
    )

    # 5. Track I: Lossless v9 262K (--cold-exp-ram 18 --full-draft-head) — Full 4K -> 261K Curve
    run_track_curve(
        tok, prompts, "lossless_v9_262k",
        ["--kv-q8", "--max-ctx", "262144", "--cold-exp-ram", "18", "--full-draft-head",
         "--prefix-cache-mb", "7168", "--cache", cache_dir],
        results,
    )

    results["elapsed_s"] = round(time.perf_counter() - t0, 1)
    save_json(results)
    print(f"\n[bench_v9] ALL DONE in {results['elapsed_s']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
