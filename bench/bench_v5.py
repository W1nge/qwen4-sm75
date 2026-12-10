#!/usr/bin/env python3
"""Full v5 benchmark suite: Lossless v5, --turbo v5, --extreme v5
across all 6 standard workloads + 5,500-token Web Piano (--max-ctx 8192)
+ Complete EOS Web Piano (--max-ctx 12288) with strict parity_diffs==0 & V8 JS check!"""
import json
import pathlib
import sys
from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from bench_turbo_v3 import (
    ROOT, TOK_PATH, PIANO_PROMPT,
    gpu_stats, build_std_workloads, start_worker, run_gen, validate_web_piano,
)


def main():
    tok = Tokenizer.from_file(str(TOK_PATH))
    std_wls = build_std_workloads(tok)
    piano_think_s = f"<|im_start|>system\nYou are an expert web developer and audio engineer.<|im_end|>\n<|im_start|>user\n{PIANO_PROMPT}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    piano_direct_s = f"<|im_start|>system\nYou are an expert web developer and audio engineer.<|im_end|>\n<|im_start|>user\n{PIANO_PROMPT}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    piano_think_ids = tok.encode(piano_think_s, add_special_tokens=False).ids
    piano_direct_ids = tok.encode(piano_direct_s, add_special_tokens=False).ids
    eos_csv = "248046,248044,151645"

    suites = [
        ("lossless_v5", []),
        ("turbo_v5", ["--turbo"]),
        ("extreme_v5", ["--extreme"]),
    ]

    all_out = {"suites": {}, "complete_piano": {}}
    dst = ROOT / "bench" / "results_v5.json"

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
                pstr = f",p={sd.get('piv_rounds',0)}/{sd.get('piv_hits',0)}" if sd.get("piv_rounds", 0) > 0 else ""
                s2str = f",s2={sd.get('s2_rounds',0)}" if sd.get("s2_rounds", 0) > 0 else ""
                print(
                    f"  {wname:14s}: none={sn['tok_s']:5.1f} | df2={sd['tok_s']:5.1f}(acc={sd['avg_acc']:4.2f},tr={sd.get('tree_rounds',0)}/{sd.get('alt_hits',0)}{pstr}{s2str}) | "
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
                    save_p = ROOT / "bench" / f"web_piano_{sname}_{key}.html"
                    st["quality"] = validate_web_piano(txt, save_p)
                res["web_piano"][key] = st
                d_per = (st["draft_ms"] / st["df2_rounds"]) if st.get("df2_rounds", 0) > 0 else 0.0
                v_per = (st["ver_ms"] / st["rounds"]) if st.get("rounds", 0) > 0 else 0.0
                segs = " ".join(f"{s['range']}:{s['tok_s']}" for s in st.get("segments_1k", []))
                dstr = f" diffs={st['parity_diffs']}" if "parity_diffs" in st else ""
                tstr = f" tr={st.get('tree_rounds',0)}/{st.get('alt_hits',0)}" if st.get("tree_rounds", 0) > 0 else ""
                if st.get("piv_rounds", 0) > 0:
                    tstr += f"(p={st.get('piv_rounds',0)}/{st.get('piv_hits',0)})"
                if st.get("s2_rounds", 0) > 0:
                    tstr += f" s2={st.get('s2_rounds',0)}"
                qstr = ""
                if "quality" in st:
                    q = st["quality"]
                    qstr = f" | HTML={q['html_chars']}B complete={q['complete_html']} JS={q['js_check']} feat={q['features_hit']}/{q['features_total']}"
                print(
                    f"  piano:{key:13s}: {st['tok_s']:5.1f} tok/s ({st['n_gen']}t in {st['gen_ms']/1000:.2f}s) | "
                    f"acc={st['avg_acc']:4.2f} draft={d_per:4.2f}ms ver={v_per:5.2f}ms maxGap={st['max_gap_ms']:5.2f}ms "
                    f"gt50={st['gt50']}{tstr}{dstr} {st['temp_c']}C{qstr}",
                    flush=True,
                )
                if segs:
                    print(f"    segments: {segs}", flush=True)
        finally:
            try:
                proc.stdin.write("QUIT\n"); proc.stdin.flush(); proc.wait(timeout=5)
            except Exception:
                proc.kill()

        all_out["suites"][sname] = res
        dst.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf8")

    # Complete EOS Web Piano V8 Verification (--max-ctx 12288) on lossless_v5 & turbo_v5
    print("\n################################################################", flush=True)
    print("### COMPLETE EOS WEB PIANO V8 VERIFICATION (--max-ctx 12288)", flush=True)
    print("################################################################", flush=True)
    for cname, cflags in [("lossless_v5", []), ("turbo_v5", ["--turbo"])]:
        proc, load_s, ready = start_worker(cflags, max_ctx=12288)
        try:
            toks, st = run_gen(proc, piano_direct_ids, 11500, "hybrid", f"complete:{cname}", eos_csv=eos_csv)
            txt = tok.decode(toks)
            html_path = ROOT / "bench" / f"web_piano_{cname}_complete.html"
            q = validate_web_piano(txt, html_path)
            st["quality"] = q
            st["hit_eos"] = (len(toks) < 11500)
            all_out["complete_piano"][cname] = st
            print(
                f"  {cname:12s}: {st['n_gen']:5d} toks in {st['gen_ms']/1000:5.2f}s = {st['tok_s']:5.1f} tok/s | "
                f"acc={st['avg_acc']:.2f} tr={st.get('tree_rounds',0)}/{st.get('alt_hits',0)}(p={st.get('piv_rounds',0)}/{st.get('piv_hits',0)}) "
                f"s2={st.get('s2_rounds',0)} hit_eos={st['hit_eos']} gt50={st['gt50']} {st['temp_c']}C | "
                f"HTML={q['html_chars']}B complete={q['complete_html']} V8_JS={q['js_check']} feat={q['features_hit']}/{q['features_total']}",
                flush=True,
            )
        finally:
            try:
                proc.stdin.write("QUIT\n"); proc.stdin.flush(); proc.wait(timeout=5)
            except Exception:
                proc.kill()
        dst.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf8")

    print(f"\nALL v5 BENCHMARKS COMPLETE -> {dst}", flush=True)


if __name__ == "__main__":
    main()
