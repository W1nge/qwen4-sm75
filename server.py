#!/usr/bin/env python3
"""OpenAI-compatible HTTP/SSE server for Qwen4-35B-A3B SM75 First-Principles Engine."""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tokenizers import Tokenizer

DEFAULT_ENGINE = str(pathlib.Path(__file__).resolve().parent / "qwen4-sm75.exe")
DEFAULT_TOKENIZER = r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase2-compact\chat-baseline\tokenizer\tokenizer.json"
DEFAULT_TRUNK = r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase2-ud-iq4xs\converted\trunk40.gguf"
DEFAULT_PLE = r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase2-ud-iq4xs\models\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
DEFAULT_DRAFT_PACK = r"C:\Users\Winge\Documents\Strata-Extreme-Optimization\phase3-dflash2-sm75\draft\qwen4-dflash2-q4-selector.pack"

EOS_IDS = [248046, 248044]  # <|im_end|>, <|endoftext|>
THINK_OPEN_ID = 248068      # <think>
THINK_CLOSE_ID = 248069     # </think>


def render_chat_prompt(messages, enable_thinking=True, reasoning_effort=None):
    parts = []
    has_system = any(m.get("role") == "system" for m in messages)
    if not has_system and reasoning_effort:
        parts.append(f"<|im_start|>system\nReasoning effort is set to {reasoning_effort}.<|im_end|>\n")
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if enable_thinking:
        parts.append("<|im_start|>assistant\n<think>\n")
    else:
        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


class Sm75Worker:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.ready = False
        self.mode_info = "unknown"
        self.df2_ready = False
        self.tok = Tokenizer.from_file(args.tokenizer)
        if args.crazy:
            self.model_name = "qwen4-35b-a3b-sm75-crazy"
        elif args.extreme:
            self.model_name = "qwen4-35b-a3b-sm75-extreme"
        elif args.turbo:
            self.model_name = "qwen4-35b-a3b-sm75-turbo"
        elif args.w4a8:
            self.model_name = "qwen4-35b-a3b-sm75-w4a8"
        else:
            self.model_name = "qwen4-35b-a3b-sm75"

        cmd = [
            args.engine,
            "--serve",
            "--trunk", args.trunk,
            "--ple", args.ple,
            "--draft-pack", args.draft_pack,
            "--draft", args.draft,
            "--draft-cap", str(args.draft_cap),
            "--cursor-cap", str(args.cursor_cap),
            "--draft-conf", str(args.draft_conf),
            "--max-ctx", str(args.max_ctx),
        ]
        if args.cache:
            cmd.extend(["--cache", args.cache])
        if args.prefix_cache_mb is not None:
            cmd.extend(["--prefix-cache-mb", str(args.prefix_cache_mb)])
        if args.crazy:
            cmd.append("--crazy")
        if args.crazy_v7:
            cmd.append("--crazy-v7")
        if args.crazy_v6:
            cmd.append("--crazy-v6")
        if args.moe_fwht:
            cmd.append("--moe-fwht")
        if args.moe_edge is not None:
            cmd.extend(["--moe-edge", str(args.moe_edge)])
        if args.turbo:
            cmd.append("--turbo")
        if args.extreme:
            cmd.append("--extreme")
        if args.kv_q8:
            cmd.append("--kv-q8")
        if args.kv_q4:
            cmd.append("--kv-q4")
        if args.qsa_sparse is not None:
            cmd.extend(["--qsa-sparse", str(args.qsa_sparse)])
        if args.cold_exp_ram is not None:
            cmd.extend(["--cold-exp-ram", str(args.cold_exp_ram)])
        if args.no_cpu_moe:
            cmd.append("--no-cpu-moe")
        if args.full_draft_head:
            cmd.append("--full-draft-head")
        if args.moe_iq3:
            cmd.append("--moe-iq3")
        if args.moe_iq3_q2:
            cmd.append("--moe-iq3-q2")
        if args.moe_q2:
            cmd.append("--moe-q2")
        if args.moe_iq2_mixed:
            cmd.append("--moe-iq2-mixed")
        if args.moe_iq2_gu:
            cmd.append("--moe-iq2-gu")
        if args.moe_iq2_mixed_gu:
            cmd.append("--moe-iq2-mixed-gu")
        if args.moe_imatrix:
            cmd.extend(["--moe-imatrix", args.moe_imatrix])
        if args.hot_frac is not None:
            cmd.extend(["--hot-frac", str(args.hot_frac)])
        if args.draft_iq3:
            cmd.append("--draft-iq3")
        if args.gdn_fp16:
            cmd.append("--gdn-fp16")
        if args.core_lm_head:
            cmd.append("--core-lm-head")
        if args.smart_w4:
            cmd.append("--smart-w4")
        if args.iq4_dense:
            cmd.append("--iq4-dense")
        if args.w4_hc:
            cmd.append("--w4-hc")
        if args.w4_lm:
            cmd.append("--w4-lm")
        if args.layer_topk:
            cmd.extend(["--layer-topk", args.layer_topk])
        if args.moe_topk is not None:
            cmd.extend(["--moe-topk", str(args.moe_topk)])
        if args.moe_drop_w is not None:
            cmd.extend(["--moe-drop-w", str(args.moe_drop_w)])
        if args.w4a8:
            cmd.append("--w4a8")
        if args.no_ple_ram:
            cmd.append("--no-ple-ram")

        print(f"[server] Launching engine: {' '.join(cmd)}", flush=True)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("qwen4-sm75.exe exited before READY")
            line = line.strip()
            if line.startswith("READY"):
                for kv in line.split()[1:]:
                    if "=" in kv:
                        k, v = kv.split("=", 1)
                        if k == "mode":
                            self.mode_info = v
                        elif k == "df2":
                            self.df2_ready = (v == "1")
                self.ready = True
                print(f"[server] Engine READY ({line})", flush=True)
                break

    def close(self):
        try:
            if self.proc and self.proc.poll() is None:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
        except Exception:
            if self.proc:
                self.proc.kill()

    def generate_stream(self, prompt_ids, max_tokens, draft_mode="default", stop_eos=True,
                        temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, repetition_penalty=1.0, seed=None):
        """Yields ('tok', token_id) and finally ('done', stats_dict)."""
        eos_csv = ",".join(str(x) for x in EOS_IDS) if stop_eos else "none"
        pids_csv = ",".join(str(x) for x in prompt_ids)
        cmd_line = f"GEN {int(max_tokens)} {draft_mode} {eos_csv} {pids_csv}\n"
        use_sample = (float(temperature) > 0.0) or (float(repetition_penalty) > 1.0 + 1e-6)
        if use_sample and seed is None:
            seed = int(time.time_ns() & 0x7FFFFFFFFFFFFFFF)

        with self.lock:
            if use_sample:
                samp_line = f"SAMPLE {float(temperature):.6f} {float(top_p):.6f} {int(top_k)} {float(min_p):.6f} {float(repetition_penalty):.6f} {int(seed)}\n"
                self.proc.stdin.write(samp_line)
                self.proc.stdin.flush()
                ack = self.proc.stdout.readline().strip()
                if ack != "OK":
                    raise RuntimeError(f"SAMPLE command failed: {ack}")
            self.proc.stdin.write(cmd_line)
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("Engine pipe closed unexpectedly")
                line = line.strip()
                if line.startswith("T "):
                    yield ("tok", int(line[2:]))
                elif line.startswith("DONE "):
                    stats = {}
                    for kv in line.split()[1:]:
                        if "=" in kv:
                            k, v = kv.split("=", 1)
                            try:
                                stats[k] = float(v) if "." in v else int(v)
                            except ValueError:
                                stats[k] = v
                    yield ("done", stats)
                    break
                elif line.startswith("ERR "):
                    raise RuntimeError(line[4:])


class IncrementalDecoder:
    """UTF-8-safe incremental BPE token decoder (no broken multi-byte glyphs)."""
    def __init__(self, tok: Tokenizer):
        self.tok = tok
        self.ids = []
        self.emitted = ""

    def push(self, tid: int) -> str:
        self.ids.append(tid)
        full = self.tok.decode(self.ids, skip_special_tokens=False)
        # Hold back trailing replacement char if a multi-byte UTF-8 sequence is mid-character
        if full.endswith("\ufffd"):
            return ""
        delta = full[len(self.emitted):]
        self.emitted = full
        return delta

    def flush(self) -> str:
        full = self.tok.decode(self.ids, skip_special_tokens=False)
        delta = full[len(self.emitted):]
        self.emitted = full
        return delta


def make_handler(worker: Sm75Worker):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {
                    "status": "ok" if worker.ready else "loading",
                    "model": worker.model_name,
                    "mode": worker.mode_info,
                    "dflash2": worker.df2_ready,
                })
            elif self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": worker.model_name,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "qwen4-sm75",
                    }],
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": f"bad json: {e}"})
                return

            if self.path == "/v1/chat/completions":
                self._handle_chat(req)
            elif self.path == "/v1/completions":
                self._handle_completion(req)
            else:
                self._send_json(404, {"error": "not found"})

        def _handle_chat(self, req):
            messages = req.get("messages", [])
            max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 1024)
            stream = bool(req.get("stream", False))
            enable_thinking = bool(req.get("enable_thinking", True))
            reasoning_effort = req.get("reasoning_effort")
            draft_mode = str(req.get("draft_mode", "default"))
            stop_eos = not bool(req.get("ignore_eos", False))
            temperature = float(req.get("temperature", 0.0) or 0.0)
            top_p = float(req.get("top_p", 1.0) if req.get("top_p") is not None else 1.0)
            top_k = int(req.get("top_k", 0) or 0)
            min_p = float(req.get("min_p", 0.0) or 0.0)
            repetition_penalty = float(req.get("repetition_penalty", 1.0) if req.get("repetition_penalty") is not None else 1.0)
            seed = req.get("seed", None)

            prompt_str = render_chat_prompt(messages, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort)
            prompt_ids = worker.tok.encode(prompt_str, add_special_tokens=False).ids
            if not prompt_ids:
                self._send_json(400, {"error": "empty prompt"})
                return

            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            in_think = enable_thinking
            dec_think = IncrementalDecoder(worker.tok)
            dec_ans = IncrementalDecoder(worker.tok)

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                def send_sse(payload):
                    data = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(data)
                    self.wfile.flush()

                stats = {}
                hit_eos = False
                for kind, val in worker.generate_stream(prompt_ids, max_tokens, draft_mode=draft_mode, stop_eos=stop_eos,
                                                        temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                                                        repetition_penalty=repetition_penalty, seed=seed):
                    if kind == "tok":
                        if val in EOS_IDS:
                            hit_eos = True
                            continue
                        if val == THINK_OPEN_ID:
                            in_think = True
                            continue
                        if val == THINK_CLOSE_ID:
                            rem = dec_think.flush()
                            if rem:
                                send_sse({
                                    "id": cid, "object": "chat.completion.chunk", "created": created,
                                    "model": worker.model_name,
                                    "choices": [{"index": 0, "delta": {"reasoning_content": rem}, "finish_reason": None}],
                                })
                            in_think = False
                            continue
                        if in_think:
                            txt = dec_think.push(val)
                            if txt:
                                send_sse({
                                    "id": cid, "object": "chat.completion.chunk", "created": created,
                                    "model": worker.model_name,
                                    "choices": [{"index": 0, "delta": {"reasoning_content": txt}, "finish_reason": None}],
                                })
                        else:
                            txt = dec_ans.push(val)
                            if txt:
                                send_sse({
                                    "id": cid, "object": "chat.completion.chunk", "created": created,
                                    "model": worker.model_name,
                                    "choices": [{"index": 0, "delta": {"content": txt}, "finish_reason": None}],
                                })
                    elif kind == "done":
                        stats = val

                rem = dec_ans.flush() if not in_think else dec_think.flush()
                if rem:
                    field = "reasoning_content" if in_think else "content"
                    send_sse({
                        "id": cid, "object": "chat.completion.chunk", "created": created,
                        "model": worker.model_name,
                        "choices": [{"index": 0, "delta": {field: rem}, "finish_reason": None}],
                    })

                finish = "stop" if hit_eos else "length"
                send_sse({
                    "id": cid, "object": "chat.completion.chunk", "created": created,
                    "model": worker.model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": int(stats.get("n_gen", 0)),
                        "total_tokens": len(prompt_ids) + int(stats.get("n_gen", 0)),
                    },
                    "timings": stats,
                })
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            # Non-streaming response
            stats = {}
            hit_eos = False
            for kind, val in worker.generate_stream(prompt_ids, max_tokens, draft_mode=draft_mode, stop_eos=stop_eos,
                                                    temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                                                    repetition_penalty=repetition_penalty, seed=seed):
                if kind == "tok":
                    if val in EOS_IDS:
                        hit_eos = True
                        continue
                    if val == THINK_OPEN_ID:
                        in_think = True
                        continue
                    if val == THINK_CLOSE_ID:
                        dec_think.flush()
                        in_think = False
                        continue
                    if in_think:
                        dec_think.push(val)
                    else:
                        dec_ans.push(val)
                elif kind == "done":
                    stats = val

            dec_think.flush()
            dec_ans.flush()
            msg = {"role": "assistant", "content": dec_ans.emitted.lstrip("\n")}
            if dec_think.emitted:
                msg["reasoning_content"] = dec_think.emitted.strip("\n")
            self._send_json(200, {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": worker.model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": "stop" if hit_eos else "length"}],
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": int(stats.get("n_gen", 0)),
                    "total_tokens": len(prompt_ids) + int(stats.get("n_gen", 0)),
                },
                "timings": stats,
            })

        def _handle_completion(self, req):
            prompt = str(req.get("prompt", ""))
            max_tokens = int(req.get("max_tokens", 128))
            draft_mode = str(req.get("draft_mode", "default"))
            stop_eos = not bool(req.get("ignore_eos", False))
            temperature = float(req.get("temperature", 0.0) or 0.0)
            top_p = float(req.get("top_p", 1.0) if req.get("top_p") is not None else 1.0)
            top_k = int(req.get("top_k", 0) or 0)
            min_p = float(req.get("min_p", 0.0) or 0.0)
            repetition_penalty = float(req.get("repetition_penalty", 1.0) if req.get("repetition_penalty") is not None else 1.0)
            seed = req.get("seed", None)
            prompt_ids = worker.tok.encode(prompt, add_special_tokens=False).ids
            dec = IncrementalDecoder(worker.tok)
            stats = {}
            hit_eos = False
            for kind, val in worker.generate_stream(prompt_ids, max_tokens, draft_mode=draft_mode, stop_eos=stop_eos,
                                                    temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                                                    repetition_penalty=repetition_penalty, seed=seed):
                if kind == "tok":
                    if val in EOS_IDS:
                        hit_eos = True
                        continue
                    dec.push(val)
                elif kind == "done":
                    stats = val
            dec.flush()
            self._send_json(200, {
                "id": f"cmpl-{uuid.uuid4().hex[:12]}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": worker.model_name,
                "choices": [{"index": 0, "text": dec.emitted, "finish_reason": "stop" if hit_eos else "length"}],
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": int(stats.get("n_gen", 0)),
                    "total_tokens": len(prompt_ids) + int(stats.get("n_gen", 0)),
                },
                "timings": stats,
            })

    return Handler


def main():
    ap = argparse.ArgumentParser(description="OpenAI-compatible server for Qwen4-35B-A3B SM75 engine")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--engine", default=DEFAULT_ENGINE)
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--trunk", default=DEFAULT_TRUNK)
    ap.add_argument("--ple", default=DEFAULT_PLE)
    ap.add_argument("--draft-pack", default=DEFAULT_DRAFT_PACK)
    ap.add_argument("--draft", default="hybrid", choices=["none", "dflash2", "cursor", "hybrid"])
    ap.add_argument("--draft-cap", type=int, default=8)
    ap.add_argument("--cursor-cap", type=int, default=16)
    ap.add_argument("--draft-conf", type=float, default=0.35)
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--prefix-cache-mb", type=int, default=2048)
    ap.add_argument("--crazy", action="store_true")
    ap.add_argument("--crazy-v7", action="store_true")
    ap.add_argument("--crazy-v6", action="store_true")
    ap.add_argument("--moe-fwht", action="store_true")
    ap.add_argument("--moe-edge", type=int, default=None)
    ap.add_argument("--turbo", action="store_true")
    ap.add_argument("--extreme", action="store_true")
    ap.add_argument("--kv-q8", action="store_true")
    ap.add_argument("--kv-q4", action="store_true")
    ap.add_argument("--qsa-sparse", type=int, default=None)
    ap.add_argument("--cold-exp-ram", type=int, default=None)
    ap.add_argument("--no-cpu-moe", action="store_true", help="Disable v9.5 CPU AVX-VNNI co-exec and force legacy GPU UVA cold experts")
    ap.add_argument("--full-draft-head", action="store_true")
    ap.add_argument("--moe-iq3", action="store_true")
    ap.add_argument("--moe-iq3-q2", action="store_true")
    ap.add_argument("--moe-q2", action="store_true")
    ap.add_argument("--moe-iq2-mixed", action="store_true")
    ap.add_argument("--moe-iq2-gu", action="store_true")
    ap.add_argument("--moe-iq2-mixed-gu", action="store_true")
    ap.add_argument("--moe-imatrix", default=None)
    ap.add_argument("--hot-frac", type=float, default=None)
    ap.add_argument("--draft-iq3", action="store_true")
    ap.add_argument("--gdn-fp16", action="store_true")
    ap.add_argument("--core-lm-head", action="store_true")
    ap.add_argument("--smart-w4", action="store_true")
    ap.add_argument("--iq4-dense", action="store_true")
    ap.add_argument("--w4-hc", action="store_true")
    ap.add_argument("--w4-lm", action="store_true")
    ap.add_argument("--layer-topk", default=None)
    ap.add_argument("--moe-topk", type=int, default=None)
    ap.add_argument("--moe-drop-w", type=float, default=None)
    ap.add_argument("--w4a8", action="store_true")
    ap.add_argument("--no-ple-ram", action="store_true")
    args = ap.parse_args()

    worker = Sm75Worker(args)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(worker))
    print(f"[server] Listening on http://{args.host}:{args.port}  (model={worker.model_name}, draft={args.draft})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[server] Shutting down...", flush=True)
    finally:
        httpd.server_close()
        worker.close()


if __name__ == "__main__":
    main()
