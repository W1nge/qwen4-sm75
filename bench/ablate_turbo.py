#!/usr/bin/env python3
"""Controlled speed + internal-parity + real-quality ablation of surgical levers."""
import argparse
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from tokenizers import Tokenizer

ROOT = pathlib.Path(r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\qwen4-sm75")
ENGINE = ROOT / "qwen4-sm75.exe"
TOK_PATH = pathlib.Path(r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase2-compact\chat-baseline\tokenizer\tokenizer.json")
BOLD_PROFILE_DIR = pathlib.Path(r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase3-dflash2-sm75\bench-bold-profile")
BOLD_LOOKUP_DIR = pathlib.Path(r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase3-dflash2-sm75\bench-bold-lookup")

MAX_TEMP_C = 82

CONFIGS = {
    "0_lossless_v3": [],
    "1_gdn_fp16": ["--gdn-fp16"],
    "2_core_lm": ["--core-lm-head"],
    "3_smart_w4": ["--smart-w4"],
    "4_iq4_dense": ["--iq4-dense"],
    "5_turbo_q4k": ["--gdn-fp16", "--core-lm-head", "--smart-w4"],
    "6_turbo_iq4": ["--gdn-fp16", "--core-lm-head", "--iq4-dense"],
    "7_turbo_q4k_hc": ["--gdn-fp16", "--core-lm-head", "--smart-w4", "--w4-hc"],
    "8_turbo_iq4_hclm": ["--gdn-fp16", "--core-lm-head", "--iq4-dense", "--w4-hc", "--w4-lm"],
    "9_q4k_top7": ["--gdn-fp16", "--core-lm-head", "--smart-w4", "--moe-topk", "7"],
    "10_q4k_top6": ["--gdn-fp16", "--core-lm-head", "--smart-w4", "--moe-topk", "6"],
    "11_q4k_drop095": ["--gdn-fp16", "--core-lm-head", "--smart-w4", "--moe-drop-w", "0.095"],
    "12_extreme_top6": ["--gdn-fp16", "--core-lm-head", "--iq4-dense", "--w4-hc", "--w4-lm", "--moe-topk", "6"],
    "13_q4k_hclm_top8": ["--gdn-fp16", "--core-lm-head", "--smart-w4", "--w4-hc", "--w4-lm"],
    "14_q4k_hclm_top7": ["--gdn-fp16", "--core-lm-head", "--smart-w4", "--w4-hc", "--w4-lm", "--moe-topk", "7"],
    "15_q4k_hclm_top6": ["--gdn-fp16", "--core-lm-head", "--smart-w4", "--w4-hc", "--w4-lm", "--moe-topk", "6"],
    "16_q4k_hclm_drop095": ["--gdn-fp16", "--core-lm-head", "--smart-w4", "--w4-hc", "--w4-lm", "--moe-drop-w", "0.095"],
    "17_q4k_hclm_drop105": ["--gdn-fp16", "--core-lm-head", "--smart-w4", "--w4-hc", "--w4-lm", "--moe-drop-w", "0.105"],
    "18_iq4_hclm_top7": ["--gdn-fp16", "--core-lm-head", "--iq4-dense", "--w4-hc", "--w4-lm", "--moe-topk", "7"],
    "19_iq4_hclm_top6": ["--gdn-fp16", "--core-lm-head", "--iq4-dense", "--w4-hc", "--w4-lm", "--moe-topk", "6"],
}


def gpu_stats():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,memory.free,power.draw", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    p = [x.strip() for x in out.split(",")]
    return {"temp_c": int(p[0]), "vram_used_mib": int(p[1]), "vram_free_mib": int(p[2]), "power_w": float(p[3])}


def check_thermal(label):
    st = gpu_stats()
    if st["temp_c"] > MAX_TEMP_C:
        raise RuntimeError(f"THERMAL ABORT at {label}: {st['temp_c']} C > {MAX_TEMP_C} C")
    return st


def build_std_workloads(tok: Tokenizer):
    bp_w = json.loads((BOLD_PROFILE_DIR / "workloads.json").read_text(encoding="utf8"))
    bl_w = json.loads((BOLD_LOOKUP_DIR / "workloads.json").read_text(encoding="utf8"))
    by_name = {r["name"]: r for r in bp_w["rows"]}
    for r in bl_w["rows"]:
        by_name[r["name"]] = r

    def make_chat(name, content, limit, effort="low"):
        s = f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>"
        return {"name": name, "ids": tok.encode(s, add_special_tokens=False).ids, "limit": limit}

    return [
        {"name": "count_a", "ids": by_name["count_a"]["ids"], "limit": 800},
        {"name": "story_a", "ids": by_name["story_a"]["ids"], "limit": 512},
        {"name": "edit_routes_a", "ids": by_name["edit_routes_a"]["ids"], "limit": 768},
        make_chat("en_free", "Explain clearly how GPU memory bandwidth limits LLM token generation and why speculative decoding breaks the ceiling. Write ~250 words.", 256),
        make_chat("zh_free", "请用中文清晰解释为什么大模型推理的解码阶段通常是显存带宽受限（memory-bandwidth bound），以及投机采样如何突破这一瓶颈。写大约250字。", 256),
        make_chat("py_code", "Write a clean, well-structured Python module implementing an LRU cache with TTL expiration, thread safety, and unit tests using unittest.", 384),
    ]


def start_worker(extra_args, max_ctx=4096):
    cmd = [
        str(ENGINE), "--serve",
        "--draft", "hybrid", "--draft-cap", "8", "--cursor-cap", "16",
        "--draft-conf", "0.35", "--max-ctx", str(max_ctx),
    ] + list(extra_args)
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
    while True:
        line = proc.stdout.readline()
        if not line:
            err = proc.stderr.read()
            raise RuntimeError(f"engine died before READY:\n{err[-1500:]}")
        if line.strip().startswith("READY"):
            load_s = time.perf_counter() - t0
            return proc, load_s, line.strip()


def run_gen(proc, pids, limit, mode, label):
    check_thermal(label)
    pids_csv = ",".join(str(x) for x in pids)
    proc.stdin.write(f"GEN {limit} {mode} none {pids_csv}\n")
    proc.stdin.flush()
    toks = []
    stats = {}
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("pipe closed")
        line = line.strip()
        if line.startswith("T "):
            toks.append(int(line[2:]))
        elif line.startswith("DONE "):
            for kv in line.split()[1:]:
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    stats[k] = float(v) if "." in v else int(v)
            break
        elif line.startswith("ERR "):
            raise RuntimeError(line)
    th = check_thermal(label + ":after")
    stats["temp_c"] = th["temp_c"]
    stats["vram_free_mib"] = th["vram_free_mib"]
    return toks, stats


def ngram_f1(a, b, n=3):
    if len(a) < n or len(b) < n:
        return 0.0
    ca = Counter(tuple(a[i:i + n]) for i in range(len(a) - n + 1))
    cb = Counter(tuple(b[i:i + n]) for i in range(len(b) - n + 1))
    ov = sum((ca & cb).values())
    if ov == 0:
        return 0.0
    return 2.0 * ov / (sum(ca.values()) + sum(cb.values()))


def check_py_syntax(text):
    m = re.search(r"```python\s*(.*?)```", text, re.S)
    code = m.group(1) if m else ""
    if not code:
        # Partial code block (may hit 384 token limit mid-file)
        m2 = re.search(r"```python\s*(.*)", text, re.S)
        code = m2.group(1) if m2 else ""
    if not code.strip():
        return "no_code"
    try:
        compile(code, "<py_code>", "exec")
        return "valid_full"
    except SyntaxError:
        # Try truncating last incomplete line (since limit=384 truncates mid-generation)
        lines = code.splitlines()
        for cut in range(len(lines) - 1, max(0, len(lines) - 8), -1):
            try:
                compile("\n".join(lines[:cut]), "<py_code>", "exec")
                return f"valid_prefix({cut}/{len(lines)}L)"
            except SyntaxError:
                pass
        return "syntax_err"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="Config names to run")
    ap.add_argument("--out", default=str(ROOT / "bench" / "ablation_turbo.json"))
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(TOK_PATH))
    wls = build_std_workloads(tok)
    out_path = pathlib.Path(args.out)
    results = json.loads(out_path.read_text(encoding="utf8")) if out_path.exists() else {}

    names = args.only if args.only else list(CONFIGS.keys())
    # Ensure baseline ref tokens exist if already saved, otherwise run 0_lossless_v3 first!
    ref_toks_by_wl = {}
    if "0_lossless_v3" in results and "_ref_toks" in results["0_lossless_v3"]:
        ref_toks_by_wl = results["0_lossless_v3"]["_ref_toks"]

    for cfg_name in names:
        extra = CONFIGS[cfg_name]
        print(f"\n==================== {cfg_name} ({' '.join(extra) or 'default'}) ====================", flush=True)
        proc, load_s, ready_line = start_worker(extra, max_ctx=4096)
        cfg_res = {"flags": extra, "load_s": round(load_s, 2), "ready": ready_line, "std": {}, "samples": {}}
        try:
            st0 = gpu_stats()
            cfg_res["vram_free_mib"] = st0["vram_free_mib"]
            print(f"  loaded in {load_s:.2f}s | VRAM free={st0['vram_free_mib']} MiB | {st0['temp_c']}C", flush=True)
            for wl in wls:
                wname = wl["name"]
                cfg_res["std"][wname] = {}
                local_ref = None
                for mode in ["none", "dflash2", "hybrid"]:
                    toks, st = run_gen(proc, wl["ids"], wl["limit"], mode, f"{cfg_name}:{wname}:{mode}")
                    if mode == "none":
                        local_ref = toks
                        diffs = 0
                        if cfg_name == "0_lossless_v3":
                            ref_toks_by_wl[wname] = toks
                    else:
                        diffs = sum(1 for a, b in zip(local_ref, toks) if a != b) + abs(len(local_ref) - len(toks))
                    st["parity_diffs"] = diffs
                    if wname in ref_toks_by_wl:
                        r = ref_toks_by_wl[wname]
                        eq = sum(1 for a, b in zip(r, toks) if a == b)
                        st["vs_lossless_eq"] = round(100.0 * eq / max(1, len(r)), 1)
                        st["vs_lossless_3g_f1"] = round(100.0 * ngram_f1(r, toks, 3), 1)
                    cfg_res["std"][wname][mode] = st
                # Decode & check quality on none output
                if wname in ("en_free", "zh_free", "py_code"):
                    txt = tok.decode(local_ref)
                    cfg_res["samples"][wname] = txt[:450]
                    if wname == "py_code":
                        cfg_res["std"][wname]["py_syntax"] = check_py_syntax(txt)
                sn = cfg_res["std"][wname]["none"]
                sd = cfg_res["std"][wname]["dflash2"]
                sh = cfg_res["std"][wname]["hybrid"]
                pdiff = sd["parity_diffs"] + sh["parity_diffs"]
                f1 = sn.get("vs_lossless_3g_f1", 100.0)
                eq = sn.get("vs_lossless_eq", 100.0)
                pys = f" py={cfg_res['std'][wname].get('py_syntax', '')}" if wname == "py_code" else ""
                print(
                    f"  {wname:14s}: none={sn['tok_s']:5.1f}  df2={sd['tok_s']:5.1f}(acc={sd['avg_acc']:4.2f})  "
                    f"hyb={sh['tok_s']:5.1f}(acc={sh['avg_acc']:4.2f}) | diffs={pdiff} eq={eq:5.1f}% 3gF1={f1:5.1f}% "
                    f"gt50={sh['gt50']} {sh['temp_c']}C{pys}",
                    flush=True,
                )
            if cfg_name == "0_lossless_v3":
                cfg_res["_ref_toks"] = ref_toks_by_wl
        finally:
            try:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

        # Summary averages
        w_names = [w["name"] for w in wls]
        avg_none = sum(cfg_res["std"][w]["none"]["tok_s"] for w in w_names) / len(w_names)
        avg_df2 = sum(cfg_res["std"][w]["dflash2"]["tok_s"] for w in w_names) / len(w_names)
        avg_hyb = sum(cfg_res["std"][w]["hybrid"]["tok_s"] for w in w_names) / len(w_names)
        avg_acc = sum(cfg_res["std"][w]["dflash2"]["avg_acc"] for w in w_names) / len(w_names)
        avg_f1 = sum(cfg_res["std"][w]["none"].get("vs_lossless_3g_f1", 100.0) for w in w_names) / len(w_names)
        tot_diffs = sum(cfg_res["std"][w]["dflash2"]["parity_diffs"] + cfg_res["std"][w]["hybrid"]["parity_diffs"] for w in w_names)
        cfg_res["summary"] = {
            "avg_none": round(avg_none, 2),
            "avg_df2": round(avg_df2, 2),
            "avg_hyb": round(avg_hyb, 2),
            "avg_df2_acc": round(avg_acc, 3),
            "avg_3g_f1": round(avg_f1, 1),
            "tot_parity_diffs": tot_diffs,
        }
        print(
            f"  >>> SUMMARY {cfg_name:18s}: none={avg_none:5.1f} | df2={avg_df2:5.1f} (acc={avg_acc:.2f}) | "
            f"hyb={avg_hyb:5.1f} | 3gF1={avg_f1:5.1f}% | parity_diffs={tot_diffs}",
            flush=True,
        )
        results[cfg_name] = cfg_res
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf8")

    print(f"\nSaved ablation results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
