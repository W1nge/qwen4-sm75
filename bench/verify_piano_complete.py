#!/usr/bin/env python3
"""Run uncapped (7500-tok max, stop at EOS) direct Web Piano on lossless_v3, turbo, extreme
and verify complete HTML + real V8 `node --check` JavaScript syntax + all 7 features!"""
import json
import pathlib
import subprocess
import sys
from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from bench_turbo_v3 import PIANO_PROMPT, TOK_PATH, ROOT, start_worker, run_gen, validate_web_piano


def main():
    tok = Tokenizer.from_file(str(TOK_PATH))
    piano_direct_s = f"<|im_start|>system\nYou are an expert web developer and audio engineer.<|im_end|>\n<|im_start|>user\n{PIANO_PROMPT}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    pids = tok.encode(piano_direct_s, add_special_tokens=False).ids
    eos_csv = "248046,248044,151645"

    out = {}
    for sname, flags in [
        ("lossless_v3", []),
        ("turbo_q4k_top7", ["--gdn-fp16", "--core-lm-head", "--smart-w4", "--w4-hc", "--w4-lm", "--moe-topk", "7"]),
        ("turbo_q4k_top8", ["--gdn-fp16", "--core-lm-head", "--smart-w4", "--w4-hc", "--w4-lm"]),
    ]:
        proc, load_s, ready = start_worker(flags, max_ctx=12288)
        try:
            toks, st = run_gen(proc, pids, 11500, "hybrid", f"full_piano:{sname}", eos_csv=eos_csv)
            txt = tok.decode(toks)
            html_path = ROOT / "bench" / f"web_piano_{sname}_complete.html"
            q = validate_web_piano(txt, html_path)
            st["quality"] = q
            st["hit_eos"] = (len(toks) < 11500)
            out[sname] = st
            print(
                f"  {sname:12s}: {st['n_gen']:4d} toks in {st['gen_ms']/1000:5.2f}s = {st['tok_s']:5.1f} tok/s | "
                f"acc={st['avg_acc']:.2f} hit_eos={st['hit_eos']} gt50={st['gt50']} {st['temp_c']}C | "
                f"HTML={q['html_chars']}B complete={q['complete_html']} V8_JS={q['js_check']} feat={q['features_hit']}/{q['features_total']}",
                flush=True,
            )
            if not q["js_syntax_ok"] or q["features_hit"] < q["features_total"]:
                print(f"    details: {q}", flush=True)
        finally:
            try:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    dst = ROOT / "bench" / "results_piano_v8_verify.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf8")
    print(f"Saved -> {dst}", flush=True)


if __name__ == "__main__":
    main()
