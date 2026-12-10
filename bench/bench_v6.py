#!/usr/bin/env python3
"""Full v6 benchmark suite: Lossless v6, --turbo v6, and --crazy v6
across:
  1. All 6 standard workloads (none, dflash2, hybrid) with strict parity_diffs == 0
  2. 5,500-token Web Piano (--max-ctx 8192) with strict parity_diffs == 0 & gt50 == 0
  3. Complete EOS Single-File Web Piano V8 (node --check) + Python LRUTTLCache unittest execution
  4. 64K Long-Context Needle-in-a-Haystack Stress Test (--crazy --max-ctx 65536)
  5. Pillar 3 .sm75cache cold-save vs warm-load verification (auto-cleans temp cache!)
Saves bench/results_v6.json.
"""
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from bench_turbo_v3 import (
    ROOT, TOK_PATH, PIANO_PROMPT,
    gpu_stats, build_std_workloads, start_worker, run_gen, validate_web_piano,
)


def stop_worker(proc):
    try:
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=5)
    except Exception:
        proc.kill()


def extract_and_run_py(text: str):
    body = text.split("</think>")[-1] if "</think>" in text else text
    m = re.search(r"```python\s*(.*?)```", body, re.S | re.I)
    if not m:
        return False, "no_code_block"
    code = m.group(1).strip()
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf8") as tf:
        tf.write(code + "\n")
        p = pathlib.Path(tf.name)
    try:
        r = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=15)
        ok = (r.returncode == 0)
        msg = "PASS" if ok else ((r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else f"rc={r.returncode}")
        return ok, msg
    except Exception as e:
        return False, str(e)
    finally:
        p.unlink(missing_ok=True)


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

    tmp_cache = pathlib.Path(tempfile.gettempdir()) / "qwen4_sm75_v6_bench_cache"
    shutil.rmtree(tmp_cache, ignore_errors=True)
    tmp_cache.mkdir(parents=True, exist_ok=True)

    suites = [
        ("lossless_v6", []),
        ("turbo_v6", ["--turbo"]),
        ("crazy_v6", ["--crazy", "--cache", str(tmp_cache)]),
    ]

    all_out = {"suites": {}, "complete_piano": {}, "py_unittest": {}, "ctx64k": {}, "cache_bench": {}}
    dst = ROOT / "bench" / "results_v6.json"

    try:
        for sname, sflags in suites:
            print(f"\n################################################################", flush=True)
            print(f"### SUITE: {sname} ({' '.join(sflags) or 'default'})", flush=True)
            print(f"################################################################", flush=True)
            proc, load_s, ready = start_worker(sflags, max_ctx=8192)
            st0 = gpu_stats()
            if sname == "crazy_v6":
                all_out["cache_bench"]["crazy_cold_load_s"] = round(load_s, 2)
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
                        f"  {wname:14s}: none={sn['tok_s']:5.1f} | df2={sd['tok_s']:5.1f}(acc={sd['avg_acc']:4.2f},tr={sd.get('tree_rounds',0)}/{sd.get('alt_hits',0)},w={sd.get('wide_rounds',0)}) | "
                        f"hyb={sh['tok_s']:5.1f}(acc={sh['avg_acc']:4.2f},g={sh.get('graft_rounds',0)}/{sh.get('graft_hits',0)}) | diffs={pdiff} gt50={sh['gt50']} {sh['temp_c']}C",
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
                        save_p = ROOT / "bench" / f"web_piano_{sname}_{key}.html"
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

                # Real Python LRUTTLCache unittest execution check
                py_toks, py_st = run_gen(proc, py_exec_ids, 1500, "hybrid", f"{sname}:py_exec", eos_csv=eos_csv)
                py_ok, py_msg = extract_and_run_py(tok.decode(py_toks))
                py_st["unittest_ok"] = py_ok
                py_st["unittest_msg"] = py_msg
                all_out["py_unittest"][sname] = py_st
                print(f"  py_unittest   : ok={py_ok} ({py_msg}) | {py_st['n_gen']}t @ {py_st['tok_s']:.1f} tok/s | gt50={py_st['gt50']} {py_st['temp_c']}C", flush=True)
            finally:
                stop_worker(proc)

            all_out["suites"][sname] = res
            dst.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf8")

        # Complete EOS Web Piano V8 Verification on lossless_v6, turbo_v6, crazy_v6
        print("\n################################################################", flush=True)
        print("### COMPLETE EOS WEB PIANO V8 VERIFICATION", flush=True)
        print("################################################################", flush=True)
        complete_cfgs = [
            ("lossless_v6", [], 16384, 15500),
            ("turbo_v6", ["--turbo"], 20480, 19500),
            ("crazy_v6", ["--crazy", "--cache", str(tmp_cache)], 16384, 15500),
        ]
        for cname, cflags, mctx, lim in complete_cfgs:
            proc, load_s, ready = start_worker(cflags, max_ctx=mctx)
            if cname == "crazy_v6":
                all_out["cache_bench"]["crazy_warm_load_s"] = round(load_s, 2)
                cold = all_out["cache_bench"].get("crazy_cold_load_s", load_s)
                all_out["cache_bench"]["speedup"] = round(cold / max(load_s, 0.01), 2)
                print(f"  [cache] crazy_v6 warm load = {load_s:.2f}s (vs cold {cold:.2f}s -> {cold/max(load_s,0.01):.2f}x faster!)", flush=True)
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
                    f"acc={st['avg_acc']:.2f} w={st.get('wide_rounds',0)} g={st.get('graft_rounds',0)}/{st.get('graft_hits',0)} "
                    f"hit_eos={st['hit_eos']} gt50={st['gt50']} {st['temp_c']}C | "
                    f"HTML={q['html_chars']}B complete={q['complete_html']} V8_JS={q['js_check']} feat={q['features_hit']}/{q['features_total']}",
                    flush=True,
                )
            finally:
                stop_worker(proc)
            dst.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf8")

        # 64K Long-Context Needle-in-a-Haystack Stress Test on crazy_v6 (--max-ctx 65536)
        print("\n################################################################", flush=True)
        print("### 64K LONG-CONTEXT NEEDLE-IN-A-HAYSTACK (crazy_v6 --max-ctx 65536)", flush=True)
        print("################################################################", flush=True)
        proc64, load64, ready64 = start_worker(["--crazy", "--cache", str(tmp_cache)], max_ctx=65536)
        g64 = gpu_stats()
        print(f"  64K worker loaded in {load64:.2f}s | {ready64} | VRAM free={g64['vram_free_mib']} MiB | {g64['temp_c']}C", flush=True)
        try:
            filler_unit = (
                "Section telemetry log: The orbital observatory recorded nominal thermal stability across all primary mirror "
                "actuators while calibration routines verified spectral alignment across infrared and optical channels.\n"
            )
            needle = "IMPORTANT SECRET ACCESS CODE: The quantum vault passphrase is AURORA-7391-QUASAR. Remember this exact code.\n"
            unit_ids = tok.encode(filler_unit, add_special_tokens=False).ids
            n_units = 48000 // len(unit_ids)
            pre_n = int(n_units * 0.35)
            post_n = n_units - pre_n
            haystack = (filler_unit * pre_n) + needle + (filler_unit * post_n)
            prompt64 = (
                "<|im_start|>system\nYou are a precise assistant.<|im_end|>\n"
                f"<|im_start|>user\nRead the following long log and answer the question at the end.\n\n{haystack}\n"
                "Question: What is the exact quantum vault passphrase mentioned in the log? Reply concisely with the exact code.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            pids64 = tok.encode(prompt64, add_special_tokens=False).ids
            toks64, st64 = run_gen(proc64, pids64, 64, "hybrid", "ctx64k_needle", eos_csv=eos_csv)
            ans64 = tok.decode(toks64)
            st64["prompt_tokens"] = len(pids64)
            st64["answer"] = ans64
            st64["needle_ok"] = ("AURORA-7391-QUASAR" in ans64)
            st64["vram_free_mib"] = g64["vram_free_mib"]
            st64["load_s"] = round(load64, 2)
            st64["pp_tok_s"] = round(len(pids64) * 1000.0 / max(st64["pp_ms"], 1.0), 1)
            all_out["ctx64k"] = st64
            print(
                f"  64K RESULT: prompt={len(pids64)}t pp={st64['pp_ms']/1000:.2f}s ({st64['pp_tok_s']:.1f} tok/s) | "
                f"dec={st64['tok_s']:.1f} tok/s (acc={st64['avg_acc']:.2f}) | needle_ok={st64['needle_ok']} | "
                f"VRAM free={g64['vram_free_mib']} MiB | gt50={st64['gt50']} {st64['temp_c']}C | ans={ans64.strip()!r}",
                flush=True,
            )
        finally:
            stop_worker(proc64)
        dst.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf8")
        print(f"\nALL v6 BENCHMARKS COMPLETE -> {dst}", flush=True)
    finally:
        shutil.rmtree(tmp_cache, ignore_errors=True)


if __name__ == "__main__":
    main()
