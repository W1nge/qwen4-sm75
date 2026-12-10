#!/usr/bin/env python3
"""Re-test qwen4-sm75 with 32x KV-reuse GQA+batched FlashDecoding on the exact 5500-tok Web Piano task,
plus generate a complete directly playable single-file piano.html (enable_thinking=False)."""
import json
import pathlib
import re
import subprocess
import sys
import time
from tokenizers import Tokenizer

from run_web_piano import (
    ROOT, TOK_PATH, SM75_EXE, EOS_IDS, MAX_TOKENS, MAX_CTX, PIANO_PROMPT,
    gpu_temp, analyze_trace,
)


def run_one(proc, prompt_ids, mode, max_toks, tok):
    t0_c, _ = gpu_temp()
    eos_csv = ",".join(str(x) for x in sorted(EOS_IDS))
    pids_csv = ",".join(str(x) for x in prompt_ids)
    t_start = time.perf_counter()
    proc.stdin.write(f"GEN {max_toks} {mode} {eos_csv} {pids_csv}\n")
    proc.stdin.flush()
    toks, times, eng = [], [], {}
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("sm75 pipe closed")
        line = line.strip()
        if line.startswith("T "):
            toks.append(int(line[2:]))
            times.append((time.perf_counter() - t_start) * 1000.0)
        elif line.startswith("DONE "):
            for kv in line.split()[1:]:
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    try:
                        eng[k] = float(v) if "." in v else int(v)
                    except ValueError:
                        eng[k] = v
            break
        elif line.startswith("ERR "):
            raise RuntimeError(line)
    t1_c, vfree = gpu_temp()
    ana = analyze_trace(toks, times, tok)
    ana["engine_stats"] = eng
    ana["temp_c"] = t1_c
    ana["vram_free_mib"] = vfree
    return toks, ana


def main():
    tok = Tokenizer.from_file(str(TOK_PATH))
    render_think = (
        "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
        f"<|im_start|>user\n{PIANO_PROMPT}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )
    render_direct = (
        "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
        f"<|im_start|>user\n{PIANO_PROMPT}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    pids_think = tok.encode(render_think, add_special_tokens=False).ids
    pids_direct = tok.encode(render_direct, add_special_tokens=False).ids
    print(f"[retest] think_prompt={len(pids_think)} toks, direct_prompt={len(pids_direct)} toks | GPU={gpu_temp()}", flush=True)

    cmd = [
        str(SM75_EXE), "--serve",
        "--draft", "hybrid", "--draft-cap", "8", "--cursor-cap", "16", "--draft-conf", "0.35",
        "--max-ctx", str(MAX_CTX),
    ]
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
        text=True, encoding="utf-8", bufsize=1,
    )
    try:
        while True:
            l = proc.stdout.readline()
            if not l:
                raise RuntimeError("sm75 exited before READY")
            if l.strip().startswith("READY"):
                print(f"[retest] {l.strip()}", flush=True)
                break

        res_v2 = {}
        ref_toks = None
        for mode in ("hybrid", "dflash2", "none"):
            toks, ana = run_one(proc, pids_think, mode, MAX_TOKENS, tok)
            if mode == "hybrid":
                ref_toks = toks
            else:
                diffs = sum(1 for a, b in zip(ref_toks, toks) if a != b) + abs(len(ref_toks) - len(toks))
                ana["parity_diffs_vs_hybrid"] = diffs
            res_v2[mode] = ana
            print(
                f"  [sm75-v2:{mode:7s}] {ana['n_tokens']:4d} toks in {ana['decode_sec']:5.2f}s "
                f"({ana['decode_tps']:5.1f} tok/s) | p95={ana['gap_p95_ms']}ms max={ana['max_gap_ms']}ms "
                f"gt50={ana['gt50']} gt100={ana['gt100']} | {ana['temp_c']}C | "
                f"parity_diffs={ana.get('parity_diffs_vs_hybrid', 0)}",
                flush=True,
            )
            print("    segments:", ana["segments_1k"], flush=True)

        # Also generate a complete, directly playable piano.html (enable_thinking=False)!
        print("\n================ Direct Complete Web Piano Generation (enable_thinking=False) ================", flush=True)
        toks_dir, ana_dir = run_one(proc, pids_direct, "hybrid", MAX_TOKENS, tok)
        text_dir = tok.decode(toks_dir, skip_special_tokens=True)
        m = re.search(r"```html\s*(.*?)```", text_dir, re.S | re.I)
        html_dir = m.group(1).strip() if m else text_dir.strip()
        html_path = ROOT / "bench" / "web_piano.html"
        html_path.write_text(html_dir, encoding="utf-8")
        print(
            f"  [sm75-v2:direct ] {ana_dir['n_tokens']:4d} toks in {ana_dir['decode_sec']:5.2f}s "
            f"({ana_dir['decode_tps']:5.1f} tok/s) | avg_acc={ana_dir['engine_stats'].get('avg_acc')} | "
            f"p95={ana_dir['gap_p95_ms']}ms max={ana_dir['max_gap_ms']}ms gt50={ana_dir['gt50']} | "
            f"html={len(html_dir)} bytes | ends_with_html={('</html>' in html_dir.lower())} | {ana_dir['temp_c']}C",
            flush=True,
        )
        print("    segments:", ana_dir["segments_1k"], flush=True)

        # Merge into bench/results_web_piano.json
        p = ROOT / "bench" / "results_web_piano.json"
        existing = json.loads(p.read_text(encoding="utf8")) if p.exists() else {}
        existing["qwen4_sm75_lossless_v1_before_gqa_qsa"] = existing.get("qwen4_sm75_lossless")
        existing["qwen4_sm75_lossless"] = res_v2
        existing["qwen4_sm75_direct_piano"] = {
            **ana_dir,
            "html_bytes": len(html_dir),
            "complete_html": ("</html>" in html_dir.lower()),
        }
        p.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf8")
        print(f"\n[retest] Updated {p} and saved playable {html_path}", flush=True)
    finally:
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
