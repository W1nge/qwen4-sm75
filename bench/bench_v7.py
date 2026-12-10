#!/usr/bin/env python3
"""Full v7 ("Project Hyperdrive") benchmark suite: Lossless v7, --turbo v7, and --crazy v7
across:
  1. All 6 standard workloads (none, dflash2, hybrid) with strict parity_diffs == 0 & gt50 == 0
  2. 5,500-token Web Piano (--max-ctx 8192) with strict parity_diffs == 0 & gt50 == 0
  3. Complete EOS Single-File Web Piano V8 (node --check) + Python LRUTTLCache unittest + 3-problem Math gate
  4. Pillar 1 T=128 TC Prefill TTFT (4K on Lossless/Turbo/Crazy)
  5. Pillar 4 Long-Context Needle-in-a-Haystack:
       - 64K (48K prompt) with --crazy --kv-q8
       - 128K (100K prompt) with --crazy --kv-q8
       - 256K (--kv-q8) & 512K (--kv-q4) live VRAM & parity proof on RTX 2080 Ti 22GB
  6. .sm75cache v2 cold-save vs warm-load verification (auto-cleans temp cache!)
Saves bench/results_v7.json.
"""
import json
import pathlib
import shutil
import sys
import tempfile
from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from bench_turbo_v3 import (
    ROOT, TOK_PATH, PIANO_PROMPT,
    gpu_stats, build_std_workloads, start_worker, run_gen, validate_web_piano,
)
from bench_v6 import stop_worker, extract_and_run_py

MATH_PROBS = [
    ("M1_harmonic", "A car drives from Town A to Town B at 72 km/h and immediately returns from Town B to Town A along the exact same road at 108 km/h. What is its average speed for the entire round trip in km/h? Give the exact numerical answer.", "86.4"),
    ("M2_catchup",  "Train 1 departs Station A at 72 km/h heading east. Exactly 45 minutes later, Train 2 departs Station A on a parallel track heading east at 96 km/h. How many minutes after Train 2 departs does it catch up to Train 1? Give the exact number of minutes.", "135"),
    ("M3_comb",     "How many 5-digit positive integers have strictly increasing digits from left to right (for example, 13579)? Compute the exact integer.", "126"),
]


def make_needle(tok: Tokenizer, target_toks: int):
    filler_unit = (
        "Section telemetry log: The orbital observatory recorded nominal thermal stability across all primary mirror "
        "actuators while calibration routines verified spectral alignment across infrared and optical channels.\n"
    )
    needle = "IMPORTANT SECRET ACCESS CODE: The quantum vault passphrase is AURORA-7391-QUASAR. Remember this exact code.\n"
    unit_ids = tok.encode(filler_unit, add_special_tokens=False).ids
    n_units = max(2, target_toks // len(unit_ids))
    pre_n = int(n_units * 0.35)
    post_n = n_units - pre_n
    haystack = (filler_unit * pre_n) + needle + (filler_unit * post_n)
    prompt = (
        "<|im_start|>system\nYou are a precise assistant.<|im_end|>\n"
        f"<|im_start|>user\nRead the following long log and answer the question at the end.\n\n{haystack}\n"
        "Question: What is the exact quantum vault passphrase mentioned in the log? Reply concisely with the exact code.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    return tok.encode(prompt, add_special_tokens=False).ids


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
    eos_csv = "248046,248044,151645"

    p4k = make_needle(tok, 4096)
    p48k = make_needle(tok, 48000)
    p100k = make_needle(tok, 100000)

    tmp_cache = pathlib.Path(tempfile.gettempdir()) / "qwen4_sm75_v7_bench_cache"
    shutil.rmtree(tmp_cache, ignore_errors=True)
    tmp_cache.mkdir(parents=True, exist_ok=True)

    suites = [
        ("lossless_v7", []),
        ("turbo_v7", ["--turbo"]),
        ("crazy_v7", ["--crazy", "--cache", str(tmp_cache)]),
    ]

    all_out = {
        "suites": {}, "prefill_4k": {}, "complete_piano": {}, "py_unittest": {},
        "math_gate": {}, "long_ctx": {}, "cache_bench": {},
    }
    dst = ROOT / "bench" / "results_v7.json"

    try:
        for sname, sflags in suites:
            print(f"\n################################################################", flush=True)
            print(f"### SUITE: {sname} ({' '.join(sflags) or 'default'})", flush=True)
            print(f"################################################################", flush=True)
            proc, load_s, ready = start_worker(sflags, max_ctx=8192)
            st0 = gpu_stats()
            if sname == "crazy_v7":
                all_out["cache_bench"]["crazy_cold_load_s"] = round(load_s, 2)
            res = {"flags": sflags, "load_s": round(load_s, 2), "vram_free_mib": st0["vram_free_mib"], "std": {}, "web_piano": {}}
            print(f"  loaded in {load_s:.2f}s | {ready} | VRAM free={st0['vram_free_mib']} MiB | {st0['temp_c']}C", flush=True)
            try:
                # 1. 4K Prefill TTFT (Pillar 1)
                pf_t, pf_st = run_gen(proc, p4k, 32, "hybrid", f"{sname}:pf4k", eos_csv=eos_csv)
                pf_s = pf_st["pp_ms"] / 1000.0
                pf_tps = round(len(p4k) / max(pf_s, 1e-6), 1)
                pf_txt = tok.decode(pf_t, skip_special_tokens=True).strip()
                all_out["prefill_4k"][sname] = {
                    "prompt_tokens": len(p4k), "pp_ms": pf_st["pp_ms"], "pp_tok_s": pf_tps,
                    "needle_ok": ("AURORA-7391-QUASAR" in pf_txt), "temp_c": pf_st["temp_c"],
                }
                print(f"  prefill_4k ({len(p4k)}t): pp={pf_s:.2f}s ({pf_tps:.1f} tok/s) | needle={'EXACT' if 'AURORA-7391-QUASAR' in pf_txt else 'FAIL'}", flush=True)

                # 2. Standard 6 Workloads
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
                        f"  {wname:14s}: none={sn['tok_s']:5.1f} | df2={sd['tok_s']:5.1f}(acc={sd['avg_acc']:4.2f},piv={sd.get('piv_hits',0)}) | "
                        f"hyb={sh['tok_s']:5.1f}(acc={sh['avg_acc']:4.2f},piv={sh.get('piv_hits',0)}) | diffs={pdiff} gt50={sh['gt50']} {sh['temp_c']}C",
                        flush=True,
                    )

                # 3. 5,500-Token Web Piano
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
                        save_p = ROOT / "bench" / f"web_piano_{sname}_{key}.html"
                        st["quality"] = validate_web_piano(txt, save_p)
                    res["web_piano"][key] = st
                    d_per = (st["draft_ms"] / st["df2_rounds"]) if st.get("df2_rounds", 0) > 0 else 0.0
                    v_per = (st["ver_ms"] / st["rounds"]) if st.get("rounds", 0) > 0 else 0.0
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

                # 4. Real Python LRUTTLCache unittest execution check
                py_toks, py_st = run_gen(proc, py_exec_ids, 1800, "hybrid", f"{sname}:py_exec", eos_csv=eos_csv)
                py_ok, py_msg = extract_and_run_py(tok.decode(py_toks))
                py_st["unittest_ok"] = py_ok
                py_st["unittest_msg"] = py_msg
                all_out["py_unittest"][sname] = py_st
                print(f"  py_unittest   : ok={py_ok} ({py_msg}) | {py_st['n_gen']}t @ {py_st['tok_s']:.1f} tok/s | gt50={py_st['gt50']} {py_st['temp_c']}C", flush=True)

                # 5. 3-Problem Math Gate on crazy_v7
                if sname == "crazy_v7":
                    m_res = {}
                    for mname, mq, mans in MATH_PROBS:
                        mp = f"<|im_start|>system\nYou are a precise mathematician.<|im_end|>\n<|im_start|>user\n{mq}<|im_end|>\n<|im_start|>assistant\n<think>\n"
                        mt, ms = run_gen(proc, tok.encode(mp, add_special_tokens=False).ids, 2500, "hybrid", f"{sname}:{mname}", eos_csv=eos_csv)
                        mtxt = tok.decode(mt, skip_special_tokens=True)
                        mbody = mtxt.split("</think>")[-1].strip() if "</think>" in mtxt else mtxt.strip()
                        mok = (mans in mbody) and (len(mt) < 2500)
                        m_res[mname] = {"ok": mok, "n_gen": ms["n_gen"], "tok_s": ms["tok_s"], "gt50": ms["gt50"]}
                        print(f"  math:{mname:11s}: ok={mok} | {ms['n_gen']}t @ {ms['tok_s']:.1f} tok/s | gt50={ms['gt50']}", flush=True)
                    all_out["math_gate"][sname] = m_res
            finally:
                stop_worker(proc)

            all_out["suites"][sname] = res
            dst.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf8")

        # 6. Complete EOS Web Piano V8 Verification + .sm75cache v2 warm-load verification
        print("\n################################################################", flush=True)
        print("### COMPLETE EOS WEB PIANO V8 VERIFICATION", flush=True)
        print("################################################################", flush=True)
        complete_cfgs = [
            ("lossless_v7", [], 16384, 15500),
            ("turbo_v7", ["--turbo"], 20480, 19500),
            ("crazy_v7", ["--crazy", "--cache", str(tmp_cache)], 16384, 15500),
        ]
        for cname, cflags, mctx, lim in complete_cfgs:
            proc, load_s, ready = start_worker(cflags, max_ctx=mctx)
            if cname == "crazy_v7":
                all_out["cache_bench"]["crazy_warm_load_s"] = round(load_s, 2)
                cold = all_out["cache_bench"].get("crazy_cold_load_s", load_s)
                all_out["cache_bench"]["speedup"] = round(cold / max(load_s, 0.01), 2)
                print(f"  [cache v2] crazy_v7 warm load = {load_s:.2f}s (vs cold {cold:.2f}s -> {cold/max(load_s,0.01):.2f}x faster!)", flush=True)
            try:
                toks, st = run_gen(proc, piano_direct_ids, lim, "hybrid", f"complete:{cname}", eos_csv=eos_csv)
                txt = tok.decode(toks)
                html_path = ROOT / "bench" / f"web_piano_{cname}_complete.html"
                q = validate_web_piano(txt, html_path)
                st["quality"] = q
                st["hit_eos"] = (len(toks) < lim)
                all_out["complete_piano"][cname] = st
                print(
                    f"  {cname:12s}: {st['n_gen']:5d} toks in {st['gen_ms']/1000:5.2f}s = {st['tok_s']:5.1f} tok/s | "
                    f"acc={st['avg_acc']:.2f} piv={st.get('piv_hits',0)} hit_eos={st['hit_eos']} gt50={st['gt50']} {st['temp_c']}C | "
                    f"HTML={q['html_chars']}B complete={q['complete_html']} V8_JS={q['js_check']} feat={q['features_hit']}/{q['features_total']}",
                    flush=True,
                )
            finally:
                stop_worker(proc)
            dst.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf8")

        # 7. Pillar 4 Long-Context Suite on crazy_v7 (64K/48K, 128K/100K, 256K Q8_0, 512K Q4_0!)
        print("\n################################################################", flush=True)
        print("### PILLAR 4 LONG-CONTEXT SUITE (crazy_v7: 64K, 128K, 256K, 512K!)", flush=True)
        print("################################################################", flush=True)
        long_cfgs = [
            ("crazy_q8_64k_48k",   ["--crazy", "--cache", str(tmp_cache), "--kv-q8"], 65536,  p48k,  True),
            ("crazy_q8_128k_100k", ["--crazy", "--cache", str(tmp_cache), "--kv-q8"], 131072, p100k, False),
            ("crazy_q8_256k_4k",   ["--crazy", "--cache", str(tmp_cache), "--kv-q8"], 262144, p4k,   True),
            ("crazy_q4_512k_4k",   ["--crazy", "--cache", str(tmp_cache), "--kv-q4"], 524288, p4k,   True),
        ]
        for lname, lflags, mctx, pids, chk_par in long_cfgs:
            proc, load_s, ready = start_worker(lflags, max_ctx=mctx)
            g0 = gpu_stats()
            try:
                t_n, s_n = run_gen(proc, pids, 48, "none", f"{lname}:none", eos_csv=eos_csv)
                ans = tok.decode(t_n, skip_special_tokens=True).strip()
                ok = ("AURORA-7391-QUASAR" in ans)
                pp_s = s_n["pp_ms"] / 1000.0
                rec = {
                    "max_ctx": mctx, "prompt_tokens": len(pids), "load_s": round(load_s, 2),
                    "vram_free_mib": g0["vram_free_mib"], "pp_ms": s_n["pp_ms"],
                    "pp_tok_s": round(len(pids) / max(pp_s, 1e-6), 1),
                    "none_tok_s": s_n["tok_s"], "needle_ok": ok, "answer": ans,
                    "temp_c": s_n["temp_c"], "gt50": s_n["gt50"],
                }
                if chk_par:
                    t_h, s_h = run_gen(proc, pids, 48, "hybrid", f"{lname}:hyb", eos_csv=eos_csv)
                    diffs = sum(a != b for a, b in zip(t_n, t_h)) + abs(len(t_n) - len(t_h))
                    rec["hyb_tok_s"] = s_h["tok_s"]
                    rec["hyb_acc"] = s_h["avg_acc"]
                    rec["parity_diffs"] = diffs
                    rec["temp_c"] = max(rec["temp_c"], s_h["temp_c"])
                    print(
                        f"  {lname:19s} (ctx={mctx:6d}, p={len(pids):6d}t): pp={pp_s:6.2f}s ({rec['pp_tok_s']:6.1f}t/s) | "
                        f"none={s_n['tok_s']:5.1f} | hyb={s_h['tok_s']:5.1f}(acc={s_h['avg_acc']:.2f}) | diffs={diffs} | "
                        f"needle={'EXACT' if ok else 'FAIL'} | vfree={g0['vram_free_mib']}MiB | {rec['temp_c']}C",
                        flush=True,
                    )
                else:
                    print(
                        f"  {lname:19s} (ctx={mctx:6d}, p={len(pids):6d}t): pp={pp_s:6.2f}s ({rec['pp_tok_s']:6.1f}t/s) | "
                        f"none={s_n['tok_s']:5.1f} | needle={'EXACT' if ok else 'FAIL'} | vfree={g0['vram_free_mib']}MiB | {rec['temp_c']}C",
                        flush=True,
                    )
                all_out["long_ctx"][lname] = rec
            finally:
                stop_worker(proc)
            dst.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf8")

        print(f"\nALL v7 BENCHMARKS COMPLETE -> {dst}", flush=True)
    finally:
        shutil.rmtree(tmp_cache, ignore_errors=True)


if __name__ == "__main__":
    main()
