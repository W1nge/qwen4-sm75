#!/usr/bin/env python3
"""OpenAI-compatible HTTP/SSE server + live telemetry monitor console for Qwen4-35B-A3B SM75/SM80 Engine."""
import argparse
import array
import collections
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

IS_WIN = (os.name == "nt")
ROOT_DIR = pathlib.Path(__file__).resolve().parent
WEB_CONSOLE_PATH = ROOT_DIR / "web" / "console.html"
CONFIG_PATH = ROOT_DIR / "qwen4_config.json"
MODELS_DIR = ROOT_DIR / "models"


def detect_default_engine() -> str:
    cands = (
        ["qwen4-omni-fat.exe", "qwen4-sm75.exe"]
        if IS_WIN else
        ["qwen4-omni-fat", "qwen4-sm75"]
    )
    for name in cands:
        p = ROOT_DIR / name
        if p.is_file():
            return str(p)
    return str(ROOT_DIR / cands[-1])


DEFAULT_ENGINE = detect_default_engine()
DEFAULT_TOKENIZER = ""
DEFAULT_TRUNK = ""
DEFAULT_PLE = ""
DEFAULT_DRAFT_PACK = ""

EOS_IDS = [248046, 248044]  # <|im_end|>, <|endoftext|>
IM_START_ID = 248045        # <|im_start|>
IM_END_ID = 248046          # <|im_end|>
VISION_START_ID = 248053    # <|vision_start|>
VISION_END_ID = 248054      # <|vision_end|>
IMAGE_PAD_ID = 248056       # <|image_pad|>
VIDEO_PAD_ID = 248057       # <|video_pad|>
TOOL_CALL_OPEN_ID = 248058  # <tool_call>
TOOL_CALL_CLOSE_ID = 248059 # </tool_call>
THINK_OPEN_ID = 248068      # <think>
THINK_CLOSE_ID = 248069     # </think>
AUDIO_START_ID = 248070     # <|audio_start|>
AUDIO_END_ID = 248071       # <|audio_end|>
AUDIO_PAD_ID = 248076       # <|audio_pad|>

CTRL_ID_TO_STR = {
    IM_START_ID: "<|im_start|>",
    IM_END_ID: "<|im_end|>",
    VISION_START_ID: "<|vision_start|>",
    VISION_END_ID: "<|vision_end|>",
    IMAGE_PAD_ID: "<|image_pad|>",
    VIDEO_PAD_ID: "<|video_pad|>",
    TOOL_CALL_OPEN_ID: "<tool_call>",
    TOOL_CALL_CLOSE_ID: "</tool_call>",
    THINK_OPEN_ID: "<think>",
    THINK_CLOSE_ID: "</think>",
    AUDIO_START_ID: "<|audio_start|>",
    AUDIO_END_ID: "<|audio_end|>",
    AUDIO_PAD_ID: "<|audio_pad|>",
}

VALID_REASONING_EFFORTS = ("xhigh", "high", "low", "off")
_EFFORT_RANK = {"off": 0, "low": 1, "high": 2, "xhigh": 3}

MIRROR_BASES = {
    "hf-mirror": "https://hf-mirror.com",
    "huggingface": "https://huggingface.co",
}

OFFICIAL_MODEL_FILES = [
    {
        "role": "gguf1",
        "filename": "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "repo_path": "unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "size": 20516282464,
    },
    {
        "role": "gguf2",
        "filename": "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        "repo_path": "unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        "size": 11520258240,
    },
]

OFFICIAL_DFLASH2_FILES = [
    {
        "role": "df2_cfg",
        "filename": "dflash2_config.json",
        "repo_path": "RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/config.json",
        "size": 2072,
    },
    {
        "role": "df2_weights",
        "filename": "dflash2_model.safetensors",
        "repo_path": "RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors",
        "size": 790326352,
    },
]

OFFICIAL_TOKENIZER_FILE = {
    "role": "tokenizer",
    "filename": "tokenizer.json",
    "repo_path": "unsloth/Qwen4-35B-A3B/resolve/main/tokenizer.json",
    "size": 0,
}

DFLASH2_PACK_NAME = "qwen4-dflash2-q4-selector.pack"


def load_saved_config() -> dict:
    if not CONFIG_PATH.is_file():
        return {}
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_config(data: dict) -> None:
    tmp = CONFIG_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, CONFIG_PATH)


def get_disk_free_gb(target_dir: str) -> float:
    try:
        p = pathlib.Path(target_dir).expanduser()
        if not p.is_absolute():
            p = (ROOT_DIR / p).resolve()
        probe = p
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        usage = shutil.disk_usage(str(probe))
        return round(usage.free / (1024 ** 3), 2)
    except Exception:
        return 0.0


def recommend_vram_tier(vram_free_gb: float, vram_total_gb: float) -> tuple:
    eff = vram_free_gb if vram_free_gb >= 1.0 else vram_total_gb
    if eff <= 0.1:
        return ("Detecting", "等待检测本机 NVIDIA 显卡显存")
    if eff >= 29.0:
        return ("32GB+-FullGPU", "全显存 100% 无损权重 + 262K Q8_0 KV")
    if eff >= 22.5:
        return ("24GB-FullGPU", "全显存 100% 无损权重 + 262K Q8_0 KV")
    if eff >= 19.5:
        return ("22GB-Golden", "22 GB 黄金无损档位 + 262K 上下文")
    if eff >= 14.0:
        return ("16GB-HybridCold", "无损权重 + CPU AVX-VNNI 冷专家协同 + 64K KV")
    if eff >= 10.0:
        return ("12GB-Adaptive", "12 GB 省显存协同 + 共享草稿词表 + 64K KV")
    return ("Insufficient", "可用显存低于 10 GiB，请关闭占用显存的程序或手动开启重度卸载")


def scan_models(extra_dir: str = "") -> dict:
    search_dirs = []
    if extra_dir:
        p = pathlib.Path(extra_dir).expanduser()
        if not p.is_absolute():
            p = (ROOT_DIR / p).resolve()
        search_dirs.append(p)
    saved = load_saved_config()
    if saved.get("gguf"):
        gp = pathlib.Path(saved["gguf"]).parent
        if gp.is_dir():
            search_dirs.append(gp)
    search_dirs.extend([MODELS_DIR, ROOT_DIR])

    seen_dirs = set()
    gguf_files = []
    pack_files = []
    tokenizers = []
    seen_files = set()

    for d in search_dirs:
        try:
            rd = d.resolve()
        except Exception:
            continue
        if rd in seen_dirs or not rd.is_dir():
            continue
        seen_dirs.add(rd)
        try:
            entries = sorted(rd.iterdir(), key=lambda x: x.name.lower())
        except Exception:
            continue
        for ent in entries:
            if not ent.is_file():
                continue
            rp = str(ent.resolve())
            if rp in seen_files:
                continue
            seen_files.add(rp)
            lname = ent.name.lower()
            if lname.endswith(".gguf") and not lname.endswith("-00002-of-00002.gguf"):
                ple_ok = True
                if lname.endswith("-00001-of-00002.gguf"):
                    ple_cand = ent.with_name(ent.name[:-len("-00001-of-00002.gguf")] + "-00002-of-00002.gguf")
                    ple_ok = ple_cand.is_file()
                gguf_files.append({
                    "path": rp,
                    "name": ent.name,
                    "size_gb": round(ent.stat().st_size / (1024 ** 3), 2),
                    "has_ple_shard": ple_ok,
                    "is_shard1": lname.endswith("-00001-of-00002.gguf"),
                })
            elif lname.endswith(".pack"):
                pack_files.append({
                    "path": rp,
                    "name": ent.name,
                    "size_mb": round(ent.stat().st_size / (1024 ** 2), 1),
                })
            elif lname == "tokenizer.json":
                tokenizers.append(rp)

    gguf_files.sort(key=lambda x: (not x["is_shard1"], x["name"].lower()))
    target_dir = extra_dir or str(MODELS_DIR)
    return {
        "models_dir": str(MODELS_DIR),
        "target_dir": str(pathlib.Path(target_dir).expanduser()),
        "disk_free_gb": get_disk_free_gb(target_dir),
        "gguf_files": gguf_files,
        "pack_files": pack_files,
        "tokenizers": tokenizers,
        "saved_config": saved,
    }


def resolve_tokenizer_path(args, saved: dict = None) -> str:
    saved = saved if saved is not None else load_saved_config()
    for p in (args.tokenizer, saved.get("tokenizer", ""), os.environ.get("QWEN4_TOKENIZER", "")):
        if p and os.path.isfile(p):
            return p
    candidates = []
    model_path = args.gguf or args.trunk or saved.get("gguf", "")
    if model_path:
        mp = pathlib.Path(model_path).resolve()
        candidates.extend([
            mp.parent / "tokenizer.json",
            mp.parent.parent / "tokenizer.json",
            mp.parent / "tokenizer" / "tokenizer.json",
        ])
    candidates.extend([
        MODELS_DIR / "tokenizer.json",
        ROOT_DIR / "tokenizer.json",
    ])
    for c in candidates:
        if c.is_file():
            return str(c)
    return args.tokenizer or ""


def resolve_effective_paths(args) -> dict:
    """Unified discovery chain: CLI -> qwen4_config.json -> ./models/ scan -> env vars."""
    saved = load_saved_config()
    scanned = scan_models()

    # 1) Model GGUF
    gguf = args.gguf or args.trunk or ""
    if not gguf:
        cand = saved.get("gguf", "")
        if cand and os.path.isfile(cand):
            gguf = cand
    if not gguf and scanned["gguf_files"]:
        gguf = scanned["gguf_files"][0]["path"]
    if not gguf:
        env_g = os.environ.get("QWEN4_GGUF", "")
        if env_g and os.path.isfile(env_g):
            gguf = env_g

    # 2) PLE shard (optional explicit override; engine auto-detects -00002-of-00002.gguf)
    ple = args.ple or saved.get("ple", "") or os.environ.get("QWEN4_PLE", "")
    if ple and not os.path.isfile(ple):
        ple = ""

    # 3) DFlash2 pack
    draft_pack = ""
    if not args.no_dflash2:
        if args.draft_pack and os.path.isfile(args.draft_pack):
            draft_pack = args.draft_pack
        elif saved.get("draft_pack") and os.path.isfile(saved["draft_pack"]):
            draft_pack = saved["draft_pack"]
        elif scanned["pack_files"]:
            draft_pack = scanned["pack_files"][0]["path"]
        else:
            env_p = os.environ.get("QWEN4_DRAFT_PACK", "")
            if env_p and os.path.isfile(env_p):
                draft_pack = env_p

    # 4) Tokenizer
    tok = resolve_tokenizer_path(args, saved=saved)

    # 5) Cache dir (default ./.sm75cache unless --no-cache)
    cache_dir = args.cache
    if cache_dir is None and not getattr(args, "no_cache", False):
        cache_dir = saved.get("cache_dir") or str(ROOT_DIR / ".sm75cache")

    # 6) Optional saved mode preferences (CLI always wins)
    prefer_lossless = bool(args.prefer_lossless or saved.get("prefer_lossless", False))
    max_ctx = args.max_ctx if args.max_ctx is not None else saved.get("max_ctx", None)

    return {
        "gguf": gguf,
        "ple": ple,
        "draft_pack": draft_pack,
        "tokenizer": tok,
        "cache_dir": cache_dir,
        "prefer_lossless": prefer_lossless,
        "max_ctx": max_ctx,
        "scanned": scanned,
    }


def build_plain_tokenizer(tok_path: str):
    """Build a Rust-speed Tokenizer with added_tokens stripped (allow_special=false anti-injection!)."""
    from tokenizers import Tokenizer
    tok_full = Tokenizer.from_file(tok_path)
    with open(tok_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["added_tokens"] = []
    tok_plain = Tokenizer.from_str(json.dumps(data))
    return tok_full, tok_plain


def resolve_reasoning_effort(enable_thinking=None, reasoning_effort=None, cap_effort=None) -> str:
    """Resolve official Qwen4 reasoning effort in {'xhigh', 'high', 'low', 'off'}, with optional server ceiling."""
    eff = None
    if reasoning_effort is not None and str(reasoning_effort).strip() != "":
        raw = str(reasoning_effort).strip().lower()
        if raw in VALID_REASONING_EFFORTS:
            eff = raw
        elif raw == "medium":
            print("[server] NOTE: reasoning_effort='medium' is not in Qwen4 official set; mapping to 'high'", file=sys.stderr, flush=True)
            eff = "high"
        elif raw == "max":
            eff = "xhigh"
        elif raw in ("none", "disabled", "false", "0"):
            eff = "off"
        else:
            print(f"[server] NOTE: unknown reasoning_effort={reasoning_effort!r}; mapping to 'high'", file=sys.stderr, flush=True)
            eff = "high"

    if enable_thinking is False:
        res = "off"
    elif enable_thinking is True:
        if eff == "off":
            res = "off"
        else:
            res = eff if eff is not None else "high"
    else:
        res = eff if eff is not None else "high"

    if cap_effort in ("low", "high") and _EFFORT_RANK.get(res, 2) > _EFFORT_RANK[cap_effort]:
        res = cap_effort
    return res


def _norm_text_sig(text: str) -> str:
    return hashlib.sha256((text or "").strip().encode("utf-8")).hexdigest()


def _canonicalize_tool_calls(tool_calls) -> tuple:
    """Return (tuple_of_ids, canonical_sha256) invariant to JSON spacing and tool parameter key reordering."""
    if not tool_calls:
        return ((), "")
    ids = []
    norm = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        cid = tc.get("id")
        if cid:
            ids.append(str(cid))
        fn = tc.get("function")
        if isinstance(fn, dict):
            name = str(fn.get("name", ""))
            args = fn.get("arguments")
        else:
            name = str(tc.get("name", ""))
            args = tc.get("arguments")
            if args is None and "input" in tc:
                args = tc.get("input")
        if isinstance(args, str):
            stripped = args.strip()
            if not stripped:
                args = {}
            else:
                try:
                    parsed = json.loads(stripped)
                    args = parsed if isinstance(parsed, dict) else {"value": parsed}
                except Exception:
                    args = {"raw": args}
        elif args is None:
            args = {}
        norm.append((name, args))
    if not norm:
        return ((), "")
    payload = json.dumps(norm, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return (tuple(ids), hashlib.sha256(payload.encode("utf-8")).hexdigest())


class AssistantReplayCache:
    """Thread-safe LRU cache of raw generated assistant token IDs (V20.2.2).
    Prevents multi-turn prefix cache misses when agent clients (e.g. Claude Code) reorder tool parameter keys
    or normalize whitespace between </think>, text, and <tool_call>, while strictly falling back to the Jinja
    template whenever thinking/text/arguments are modified or cleared (e.g. clear_thinking).
    """

    def __init__(self, max_entries: int = 256, max_total_tokens: int = 2_000_000):
        self.max_entries = max(1, int(max_entries))
        self.max_total_tokens = max(1024, int(max_total_tokens))
        self._lock = threading.Lock()
        self._seq = 0
        self._total_tokens = 0
        self._entries = collections.OrderedDict()  # entry_id -> dict
        self._by_tool_ids = {}                     # tuple(tool_ids) -> entry_id
        self._by_content = {}                      # (think_sig, text_sig, tool_sig) -> entry_id
        self.hits = 0
        self.misses = 0

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._by_tool_ids.clear()
            self._by_content.clear()
            self._total_tokens = 0

    def _evict_entry_locked(self, eid: int):
        ent = self._entries.pop(eid, None)
        if ent is None:
            return
        self._total_tokens -= len(ent["ids"])
        tids = ent["tool_ids"]
        if tids and self._by_tool_ids.get(tids) == eid:
            del self._by_tool_ids[tids]
        ckey = ent["content_key"]
        if self._by_content.get(ckey) == eid:
            del self._by_content[ckey]

    def record(self, raw_ids, reasoning: str, content_str: str, tool_calls, effort_off: bool = False):
        body = list(raw_ids) if raw_ids else []
        while body and body[-1] in EOS_IDS:
            body.pop()
        if effort_off:
            after_think_open = [THINK_CLOSE_ID] + body
        else:
            after_think_open = body
        if not after_think_open or len(after_think_open) > self.max_total_tokens:
            return
        packed = array.array("I", after_think_open)
        think_sig = _norm_text_sig(reasoning)
        text_sig = _norm_text_sig(content_str)
        tool_ids, tool_sig = _canonicalize_tool_calls(tool_calls)
        ckey = (think_sig, text_sig, tool_sig)
        with self._lock:
            self._seq += 1
            eid = self._seq
            self._entries[eid] = {
                "ids": packed,
                "think_sig": think_sig,
                "text_sig": text_sig,
                "tool_sig": tool_sig,
                "tool_ids": tool_ids,
                "content_key": ckey,
            }
            self._total_tokens += len(packed)
            if tool_ids:
                self._by_tool_ids[tool_ids] = eid
            self._by_content[ckey] = eid
            while len(self._entries) > self.max_entries or self._total_tokens > self.max_total_tokens:
                old_eid = next(iter(self._entries))
                if old_eid == eid:
                    break
                self._evict_entry_locked(old_eid)

    def lookup(self, reasoning: str, content_str: str, tool_calls):
        think_sig = _norm_text_sig(reasoning)
        text_sig = _norm_text_sig(content_str)
        tool_ids, tool_sig = _canonicalize_tool_calls(tool_calls)
        ckey = (think_sig, text_sig, tool_sig)
        with self._lock:
            eid = self._by_tool_ids.get(tool_ids) if tool_ids else None
            ent = self._entries.get(eid) if eid is not None else None
            if ent is None or ent["content_key"] != ckey:
                eid = self._by_content.get(ckey)
                ent = self._entries.get(eid) if eid is not None else None
            if ent is not None and ent["content_key"] == ckey:
                self._entries.move_to_end(eid)
                self.hits += 1
                return ent["ids"]
            self.misses += 1
            return None


def _render_content_segments(content) -> list:
    """1:1 match to Qwen4 GGUF Jinja macro render_content(content), preserving media control token IDs."""
    if isinstance(content, str):
        return [content] if content else []
    if isinstance(content, list):
        segs = []
        for item in content:
            if isinstance(item, str):
                if item:
                    segs.append(item)
            elif isinstance(item, dict):
                t = item.get("type")
                if t == "text":
                    txt = item.get("text")
                    if txt:
                        segs.append(str(txt))
                elif t in ("image", "image_url"):
                    segs.extend([VISION_START_ID, IMAGE_PAD_ID, VISION_END_ID])
                elif t in ("video", "video_url"):
                    segs.extend([VISION_START_ID, VIDEO_PAD_ID, VISION_END_ID])
                elif t in ("audio", "audio_url"):
                    segs.extend([AUDIO_START_ID, AUDIO_PAD_ID, AUDIO_END_ID])
                elif "text" in item and t is None:
                    txt = item.get("text")
                    if txt:
                        segs.append(str(txt))
                else:
                    segs.append(json.dumps(item, ensure_ascii=False))
            elif item is not None:
                segs.append(json.dumps(item, ensure_ascii=False))
        return segs
    if content is not None:
        return [json.dumps(content, ensure_ascii=False)]
    return []


def _render_content_str(content) -> str:
    return render_segments_to_str(_render_content_segments(content))


def _render_reasoning_str(reasoning) -> str:
    """1:1 match to Qwen4 GGUF Jinja macro render_reasoning(reasoning)."""
    if isinstance(reasoning, str):
        return reasoning
    if isinstance(reasoning, list):
        out = []
        for item in reasoning:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict) and item.get("type") in (None, "text", "thinking"):
                out.append(str(item.get("text") or item.get("thinking") or ""))
            else:
                out.append(json.dumps(item, ensure_ascii=False))
        return "".join(out)
    if reasoning is not None:
        return json.dumps(reasoning, ensure_ascii=False)
    return ""


def _normalize_tool_spec(tool: dict) -> dict:
    if not isinstance(tool, dict):
        return {"type": "function", "function": {"name": str(tool), "parameters": {"type": "object", "properties": {}}}}
    if tool.get("type") == "function" and "function" in tool:
        return tool
    if "function" in tool:
        return {"type": "function", "function": tool["function"]}
    return {"type": "function", "function": tool}


def _render_tools_segments(tools: list) -> list:
    """1:1 match to Qwen4 GGUF Jinja macro render_tools(tools)."""
    segs = [
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
    ]
    for tool in tools:
        segs.append(json.dumps(_normalize_tool_spec(tool), ensure_ascii=False) + "\n")
    segs.append("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
    segs.append(TOOL_CALL_OPEN_ID)
    segs.append("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")
    segs.append(TOOL_CALL_CLOSE_ID)
    return segs


def _render_tool_calls_segments(tool_calls: list) -> list:
    """1:1 match to Qwen4 GGUF Jinja macro render_tool_calls(tool_calls), accepting JSON string or dict arguments."""
    segs = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        if isinstance(fn, dict):
            name = str(fn.get("name", ""))
            arguments = fn.get("arguments")
        else:
            name = str(tc.get("name", ""))
            arguments = tc.get("arguments")
        if isinstance(arguments, str):
            stripped = arguments.strip()
            if not stripped:
                arguments = {}
            else:
                try:
                    parsed = json.loads(stripped)
                    arguments = parsed if isinstance(parsed, dict) else {"value": parsed}
                except Exception:
                    arguments = {"raw": arguments}
        body = [f"\n<function={name}>\n"]
        if isinstance(arguments, dict):
            for arg_name, arg_value in arguments.items():
                k_str = arg_name if isinstance(arg_name, str) else json.dumps(arg_name, ensure_ascii=False)
                v_str = arg_value if isinstance(arg_value, str) else json.dumps(arg_value, ensure_ascii=False)
                body.append(f"<parameter={k_str}>\n{v_str}\n</parameter>\n")
        body.append("</function>\n")
        segs.append(TOOL_CALL_OPEN_ID)
        segs.append("".join(body))
        segs.append(TOOL_CALL_CLOSE_ID)
    return segs


def _reorder_tool_messages(messages: list) -> list:
    """1:1 match to Qwen4 GGUF Jinja tool-result reordering by preceding assistant tool_calls[].id."""
    out = []
    call_ids = []
    pending = []
    unresolved = False

    def flush_pending():
        nonlocal pending, unresolved
        if pending:
            if not unresolved:
                pending.sort(key=lambda item: item[0])
            for _, msg in pending:
                out.append(msg)
            pending = []
            unresolved = False

    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            flush_pending()
            if isinstance(msg, dict):
                if msg.get("role") == "assistant":
                    call_ids = []
                    for call in (msg.get("tool_calls") or []):
                        if isinstance(call, dict) and call.get("id") is not None:
                            call_ids.append(str(call["id"]))
                out.append(msg)
        else:
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, str) and (not isinstance(part, dict) or part.get("type") != "text"):
                        unresolved = True
            elif content is not None and not isinstance(content, str):
                unresolved = True
            cid = msg.get("tool_call_id")
            pos = None
            if cid is not None:
                cid_s = str(cid)
                for idx, call_id in enumerate(call_ids):
                    if call_id == cid_s:
                        pos = idx
                        break
            if pos is None:
                unresolved = True
            pending.append((pos if pos is not None else len(pending), msg))
    flush_pending()
    return out


def render_chat_segments(messages, enable_thinking=None, reasoning_effort=None,
                         tools=None, preserve_thinking=True, add_generation_prompt=True,
                         replay_cache=None, cap_effort=None) -> list:
    """1:1 official Qwen4 GGUF chat template producing anti-injection control-ID + text segments."""
    effort = resolve_reasoning_effort(enable_thinking=enable_thinking, reasoning_effort=reasoning_effort, cap_effort=cap_effort)
    keep_think = True if preserve_thinking is None else bool(preserve_thinking)
    segs = [IM_START_ID, f"system\nReasoning effort is set to {effort}."]
    if tools:
        segs.append("\n\n")
        segs.extend(_render_tools_segments(tools))
    segs.extend([IM_END_ID, "\n"])

    ordered = _reorder_tool_messages(messages or [])
    last_user = -1
    if not keep_think:
        for idx, m in enumerate(ordered):
            if m.get("role") == "user":
                last_user = idx

    for idx, m in enumerate(ordered):
        raw_role = m.get("role", "user")
        role = "system" if raw_role == "developer" else raw_role
        if role in ("system", "user"):
            segs.append(IM_START_ID)
            segs.append(f"{role}\n")
            segs.extend(_render_content_segments(m.get("content")))
            segs.append(IM_END_ID)
            segs.append("\n")
        elif role == "assistant":
            if not keep_think and idx < last_user:
                reasoning = ""
            elif "reasoning_content" in m and m["reasoning_content"] is not None:
                reasoning = _render_reasoning_str(m["reasoning_content"]).strip()
            elif "reasoning" in m and m["reasoning"] is not None:
                reasoning = _render_reasoning_str(m["reasoning"]).strip()
            else:
                reasoning = ""
            content_segs = _render_content_segments(m.get("content"))
            # Trim leading/trailing whitespace on assistant content (matches Jinja | trim)
            if len(content_segs) == 1 and isinstance(content_segs[0], str):
                content_segs = [content_segs[0].strip()] if content_segs[0].strip() else []
            elif content_segs:
                if isinstance(content_segs[0], str):
                    content_segs[0] = content_segs[0].lstrip()
                if isinstance(content_segs[-1], str):
                    content_segs[-1] = content_segs[-1].rstrip()
                content_segs = [s for s in content_segs if s != ""]
            replayed_ids = None
            if replay_cache is not None and all(isinstance(s, str) for s in content_segs):
                replayed_ids = replay_cache.lookup(reasoning, "".join(content_segs), m.get("tool_calls") or [])
            if replayed_ids is not None:
                segs.extend([IM_START_ID, "assistant\n", THINK_OPEN_ID, ("raw_ids", replayed_ids), IM_END_ID, "\n"])
            else:
                segs.extend([IM_START_ID, "assistant\n", THINK_OPEN_ID])
                if reasoning:
                    segs.append(reasoning)
                segs.append(THINK_CLOSE_ID)
                segs.extend(content_segs)
                if m.get("tool_calls"):
                    segs.extend(_render_tool_calls_segments(m["tool_calls"]))
                segs.extend([IM_END_ID, "\n"])
        elif role == "tool":
            segs.append(IM_START_ID)
            segs.append("tool\n")
            segs.extend(_render_content_segments(m.get("content")))
            segs.append("\n")
            segs.append(IM_END_ID)
            segs.append("\n")
        else:
            segs.append(IM_START_ID)
            segs.append(f"{role}\n")
            segs.extend(_render_content_segments(m.get("content")))
            segs.append(IM_END_ID)
            segs.append("\n")

    if add_generation_prompt:
        segs.extend([IM_START_ID, "assistant\n", THINK_OPEN_ID])
        if effort == "off":
            segs.append(THINK_CLOSE_ID)
    return segs


def render_segments_to_str(segments: list) -> str:
    parts = []
    for s in segments:
        if isinstance(s, int):
            parts.append(CTRL_ID_TO_STR.get(s, ""))
        elif isinstance(s, str) and s:
            parts.append(s)
    return "".join(parts)


def encode_chat_segments(tok_plain, segments: list) -> list:
    """Encode control IDs directly and contiguous text runs with allow_special=false (anti-injection + exact BPE)."""
    ids = []
    text_buf = []

    def flush_text():
        if text_buf:
            joined = "".join(text_buf)
            text_buf.clear()
            if joined:
                ids.extend(tok_plain.encode(joined, add_special_tokens=False).ids)

    for seg in segments:
        if isinstance(seg, int):
            flush_text()
            ids.append(seg)
        elif isinstance(seg, tuple) and len(seg) == 2 and seg[0] == "raw_ids":
            flush_text()
            ids.extend(seg[1])
        elif seg:
            text_buf.append(seg)
    flush_text()
    return ids


def render_chat_prompt(messages, enable_thinking=True, reasoning_effort=None, tools=None, preserve_thinking=True):
    return render_segments_to_str(
        render_chat_segments(
            messages, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort,
            tools=tools, preserve_thinking=preserve_thinking, add_generation_prompt=True,
        )
    )


def extract_tool_schemas(tools) -> dict:
    """Map tool_name -> {param_name: property_schema_dict} for schema-aware XML parameter coercion."""
    schemas = {}
    if not isinstance(tools, list):
        return schemas
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if not name:
            continue
        params = fn.get("parameters") or fn.get("input_schema") or {}
        props = params.get("properties") if isinstance(params, dict) else {}
        schemas[str(name)] = props if isinstance(props, dict) else {}
    return schemas


def _coerce_param_value(raw_val: str, prop_schema: dict):
    if not isinstance(prop_schema, dict):
        prop_schema = {}
    ptype = prop_schema.get("type")
    types = set()
    if isinstance(ptype, str):
        types.add(ptype)
    elif isinstance(ptype, list):
        types.update(str(x) for x in ptype)
    for key in ("anyOf", "oneOf"):
        alts = prop_schema.get(key)
        if isinstance(alts, list):
            for alt in alts:
                if isinstance(alt, dict) and isinstance(alt.get("type"), str):
                    types.add(alt["type"])

    # CRITICAL: If schema explicitly expects a string (e.g. Write.content HTML/code), NEVER json-parse it!
    if "string" in types and not (types & {"integer", "number", "boolean", "array", "object"}):
        return raw_val

    stripped = raw_val.strip()
    if "boolean" in types:
        low = stripped.lower()
        if low == "true":
            return True
        if low == "false":
            return False
    if "integer" in types:
        try:
            return int(stripped)
        except ValueError:
            try:
                v = json.loads(stripped)
                if isinstance(v, int) and not isinstance(v, bool):
                    return v
            except Exception:
                pass
    if "number" in types:
        try:
            return float(stripped)
        except ValueError:
            try:
                v = json.loads(stripped)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    return v
            except Exception:
                pass
    if "array" in types or "object" in types:
        try:
            v = json.loads(stripped)
            if ("array" in types and isinstance(v, list)) or ("object" in types and isinstance(v, dict)):
                return v
        except Exception:
            pass
    if "null" in types and stripped == "null":
        return None
    if not types:
        # Unknown schema: only coerce unambiguous JSON objects/arrays/bools/null
        if stripped in ("true", "false", "null") or (len(stripped) >= 2 and stripped[0] in "{[" and stripped[-1] in "}]"):
            try:
                return json.loads(stripped)
            except Exception:
                pass
    return raw_val


def parse_qwen4_tool_call(raw_xml: str, tool_schemas: dict = None) -> dict:
    """Parse Qwen4 native <function=NAME><parameter=K>V</parameter></function> (plus JSON fallback)."""
    text = (raw_xml or "").strip()
    if not text:
        return None
    # Strip optional outer <tool_call> / </tool_call>
    if text.startswith("<tool_call>"):
        text = text[len("<tool_call>"):].strip()
    if text.endswith("</tool_call>"):
        text = text[:-len("</tool_call>")].strip()

    m_fn = re.search(r"<function=([^>\r\n]+)>", text)
    if m_fn:
        name = m_fn.group(1).strip()
        body = text[m_fn.end():]
        end_idx = body.rfind("</function>")
        if end_idx >= 0:
            body = body[:end_idx]
        props = (tool_schemas or {}).get(name, {})
        args = {}
        for pm in re.finditer(r"<parameter=([^>\r\n]+)>\r?\n?(.*?)(?:\r?\n)?</parameter>", body, re.DOTALL):
            pkey = pm.group(1).strip()
            pval_raw = pm.group(2)
            args[pkey] = _coerce_param_value(pval_raw, props.get(pkey, {}))
        return {
            "id": f"toolu_{uuid.uuid4().hex[:20]}",
            "name": name,
            "arguments": args,
        }

    # Graceful JSON fallback (e.g. {"name": "...", "arguments": {...}})
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and obj.get("name"):
                raw_args = obj.get("arguments", obj.get("input", {}))
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except Exception:
                        raw_args = {}
                return {
                    "id": f"toolu_{uuid.uuid4().hex[:20]}",
                    "name": str(obj["name"]),
                    "arguments": raw_args if isinstance(raw_args, dict) else {},
                }
        except Exception:
            pass
    return None


def resolve_sampling_params(req: dict, guard_enabled: bool = True, default_temp: float = 0.0) -> dict:
    """Extract sampling params; apply Qwen4 safety boundary (top_p=0.95, top_k=20) when temp>0 and neither top_p nor top_k is specified.
    For native Anthropic /v1/messages (Claude Code), default_temp=0.6 when temperature is omitted & guard_enabled=True,
    preventing endless greedy thinking loops under effort=xhigh while strictly honoring explicit temperature=0.
    """
    raw_temp = req.get("temperature")
    if raw_temp is None:
        temperature = float(default_temp) if guard_enabled else 0.0
    else:
        temperature = float(raw_temp)
    has_top_p = (req.get("top_p") is not None)
    has_top_k = (req.get("top_k") is not None)
    top_p = float(req["top_p"]) if has_top_p else 1.0
    top_k = int(req["top_k"]) if has_top_k else 0
    if guard_enabled and temperature > 0.0 and not has_top_p and not has_top_k:
        top_p = 0.95
        top_k = 20
    min_p = float(req.get("min_p") or 0.0)
    rep_pen = float(req["repetition_penalty"]) if req.get("repetition_penalty") is not None else 1.0
    seed = req.get("seed", None)
    return {
        "temperature": max(0.0, temperature),
        "top_p": min(1.0, max(0.0, top_p)),
        "top_k": max(0, top_k),
        "min_p": min(1.0, max(0.0, min_p)),
        "repetition_penalty": max(1.0, rep_pen),
        "seed": seed,
    }


def _extract_anthropic_tool_result_text(blk: dict) -> str:
    content = blk.get("content")
    if isinstance(content, str):
        txt = content
    elif isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                if p.get("type") == "text":
                    parts.append(str(p.get("text") or ""))
                else:
                    parts.append(json.dumps(p, ensure_ascii=False))
        txt = "\n".join(parts)
    elif content is None:
        txt = ""
    else:
        txt = json.dumps(content, ensure_ascii=False)
    if blk.get("is_error") and not txt.strip():
        return "Tool execution failed."
    return txt


def anthropic_to_internal(req: dict, cap_effort=None) -> dict:
    """Convert native Anthropic /v1/messages request into internal Qwen4 chat representation."""
    messages = []
    # 1. System prompt (string or list of blocks)
    sys_raw = req.get("system")
    if isinstance(sys_raw, str) and sys_raw:
        messages.append({"role": "system", "content": sys_raw})
    elif isinstance(sys_raw, list):
        sys_parts = []
        for b in sys_raw:
            if isinstance(b, str) and b:
                sys_parts.append(b)
            elif isinstance(b, dict) and b.get("type") == "text" and b.get("text"):
                sys_parts.append(str(b["text"]))
        if sys_parts:
            messages.append({"role": "system", "content": "\n\n".join(sys_parts)})

    # 2. Messages (handling thinking, text, tool_use, tool_result blocks)
    for m in (req.get("messages") or []):
        if not isinstance(m, dict):
            continue
        role = m.get("role", "user")
        content = m.get("content")
        if role == "assistant":
            if isinstance(content, str):
                messages.append({"role": "assistant", "content": content})
            elif isinstance(content, list):
                thinks = []
                texts = []
                tcalls = []
                for b in content:
                    if isinstance(b, str):
                        texts.append(b)
                    elif isinstance(b, dict):
                        bt = b.get("type")
                        if bt == "thinking":
                            if b.get("thinking"):
                                thinks.append(str(b["thinking"]))
                        elif bt == "text":
                            if b.get("text"):
                                texts.append(str(b["text"]))
                        elif bt == "tool_use":
                            tcalls.append({
                                "id": str(b.get("id") or f"toolu_{uuid.uuid4().hex[:16]}"),
                                "type": "function",
                                "function": {
                                    "name": str(b.get("name") or ""),
                                    "arguments": b.get("input") if isinstance(b.get("input"), dict) else {},
                                },
                            })
                amsg = {"role": "assistant", "content": "".join(texts)}
                if thinks:
                    amsg["reasoning_content"] = "\n".join(thinks)
                if tcalls:
                    amsg["tool_calls"] = tcalls
                messages.append(amsg)
            else:
                messages.append({"role": "assistant", "content": ""})
        elif role == "user":
            if isinstance(content, str):
                messages.append({"role": "user", "content": content})
            elif isinstance(content, list):
                tool_msgs = []
                user_parts = []
                for b in content:
                    if isinstance(b, str):
                        user_parts.append({"type": "text", "text": b})
                    elif isinstance(b, dict):
                        bt = b.get("type")
                        if bt == "tool_result":
                            tool_msgs.append({
                                "role": "tool",
                                "tool_call_id": str(b.get("tool_use_id") or ""),
                                "content": _extract_anthropic_tool_result_text(b),
                            })
                        elif bt == "text":
                            user_parts.append({"type": "text", "text": str(b.get("text") or "")})
                        elif bt in ("image", "image_url"):
                            user_parts.append({"type": "image"})
                        else:
                            user_parts.append({"type": "text", "text": json.dumps(b, ensure_ascii=False)})
                # Emit tool results immediately after assistant tool_calls, followed by any user follow-up text!
                messages.extend(tool_msgs)
                if user_parts:
                    if all(p.get("type") == "text" for p in user_parts):
                        joined = "\n".join(p["text"] for p in user_parts if p["text"])
                        if joined or not tool_msgs:
                            messages.append({"role": "user", "content": joined})
                    else:
                        messages.append({"role": "user", "content": user_parts})
            else:
                messages.append({"role": "user", "content": ""})
        else:
            messages.append({"role": role, "content": content if content is not None else ""})

    # 3. Tools & tool_choice
    tc = req.get("tool_choice")
    disable_tools = isinstance(tc, dict) and tc.get("type") == "none"
    tools = []
    if not disable_tools and isinstance(req.get("tools"), list):
        for t in req["tools"]:
            if not isinstance(t, dict) or not t.get("name"):
                continue
            tools.append({
                "type": "function",
                "function": {
                    "name": str(t["name"]),
                    "description": str(t.get("description") or ""),
                    "parameters": t.get("input_schema") if isinstance(t.get("input_schema"), dict) else {"type": "object", "properties": {}},
                },
            })

    # 4. Thinking & reasoning effort
    thinking_cfg = req.get("thinking")
    out_cfg = req.get("output_config")
    effort_in = out_cfg.get("effort") if isinstance(out_cfg, dict) else None
    if effort_in is None:
        effort_in = req.get("reasoning_effort")
    enable_thinking = None
    if isinstance(thinking_cfg, dict):
        ttype = str(thinking_cfg.get("type") or "").lower()
        if ttype == "disabled":
            enable_thinking = False
        elif ttype in ("enabled", "adaptive"):
            enable_thinking = True
    effort = resolve_reasoning_effort(enable_thinking=enable_thinking, reasoning_effort=effort_in, cap_effort=cap_effort)

    # 5. Stop sequences
    stops = req.get("stop_sequences")
    stop_list = [str(s) for s in stops if isinstance(s, str) and s] if isinstance(stops, list) else []

    return {
        "messages": messages,
        "tools": tools,
        "enable_thinking": (effort != "off"),
        "reasoning_effort": effort,
        "preserve_thinking": bool(req.get("preserve_thinking", True)),
        "stop_sequences": stop_list,
    }


class TelemetryHub:
    """Thread-safe live telemetry state shared between engine, GPU poller, and Web Console."""

    def __init__(self, args, model_name: str, is_demo: bool = False):
        self.lock = threading.Lock()
        self.started_at = time.time()
        self.ready_at = None
        self.state = "demo" if is_demo else "loading"
        self.error_msg = ""
        self.load_stage = {"step": 5 if is_demo else 0, "total": 5, "label": "准备就绪" if is_demo else "正在启动引擎进程", "detail": ""}

        host_disp = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
        self.engine_info = {
            "model_name": model_name,
            "draft_mode": args.draft,
            "max_ctx": args.max_ctx or 0,
            "prefix_cache_mb": args.prefix_cache_mb if (args.prefix_cache_mb is not None and args.prefix_cache_mb >= 0) else 0,
            "endpoint": f"http://{host_disp}:{args.port}/v1",
            "console_url": f"http://{host_disp}:{args.port}/",
            "gpu_label": "",
            "arch": "",
            "sm_count": 0,
            "l2_mb": 0.0,
            "prefill_chunk": 0,
            "ptx_path": "",
            "vram_tier": "",
            "mode_label": "Lossless-UD-IQ4_XS",
            "kv_mode": "Q4_0" if args.kv_q4 else ("Q8_0" if args.kv_q8 else "Auto"),
            "sparse_qsa": f"K_top={args.qsa_sparse}" if args.qsa_sparse else "Auto",
            "ple_gib": 0.0,
            "weights_gib": 0.0,
            "kv_gib": 0.0,
            "dflash2_mib": 0.0,
            "dflash2_ready": False,
            "graph_nodes": 0,
        }
        self.gpu = {
            "available": False,
            "name": "",
            "vram_used_mb": 0.0,
            "vram_total_mb": 0.0,
            "util_pct": 0.0,
            "temp_c": 0.0,
            "power_w": 0.0,
            "power_limit_w": 0.0,
            "sm_clock_mhz": 0.0,
        }
        self.setup_info = {
            "models_dir": str(MODELS_DIR),
            "disk_free_gb": get_disk_free_gb(str(MODELS_DIR)),
            "missing_reason": "",
            "gguf_files": [],
            "pack_files": [],
            "tokenizers": [],
            "saved_config": load_saved_config(),
            "current_paths": {},
        }
        self.download = {
            "active": False,
            "stage": "idle",
            "current_file": "",
            "file_idx": 0,
            "file_total": 0,
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "file_downloaded_bytes": 0,
            "file_total_bytes": 0,
            "speed_mb_s": 0.0,
            "eta_s": 0.0,
            "mirror": "hf-mirror",
            "target_dir": str(MODELS_DIR),
            "error": "",
        }
        self.active_gen = None
        self.sparkline = collections.deque(maxlen=64)
        self.history = collections.deque(maxlen=30)
        self.logs = collections.deque(maxlen=80)
        self.totals = {
            "requests": 0,
            "prompt_tokens": 0,
            "generated_tokens": 0,
            "peak_tok_s": 0.0,
        }
        self._stop = threading.Event()
        if is_demo:
            self._populate_demo_data()
        else:
            self._gpu_thread = threading.Thread(target=self._poll_gpu_loop, daemon=True)
            self._gpu_thread.start()

    def _populate_demo_data(self):
        now = time.time()
        self.ready_at = now
        self.gpu = {
            "available": True,
            "name": "NVIDIA A100-SXM4-40GB",
            "vram_used_mb": 22068.0,
            "vram_total_mb": 40960.0,
            "util_pct": 84.0,
            "temp_c": 56.0,
            "power_w": 248.0,
            "power_limit_w": 400.0,
            "sm_clock_mhz": 1410.0,
        }
        self.engine_info.update({
            "gpu_label": "NVIDIA A100-SXM4-40GB",
            "arch": "sm_80",
            "sm_count": 108,
            "l2_mb": 40.0,
            "prefill_chunk": 1296,
            "ptx_path": "SM80-WideMMA",
            "vram_tier": "32GB+-FullGPU",
            "mode_label": "Lossless-UD-IQ4_XS",
            "kv_mode": "Q8_0",
            "sparse_qsa": "Quest Dual-32t (K_top=101)",
            "max_ctx": 262144,
            "ple_gib": 10.73,
            "weights_gib": 18.49,
            "kv_gib": 2.66,
            "dflash2_mib": 409.0,
            "dflash2_ready": True,
            "graph_nodes": 363,
            "prefix_cache_mb": 4096,
        })
        samples = [
            ("req-a100-01", now - 210, 128,   256, 34.3,  754.2, 338.8, 3.11, 0.84, 7.96, 15.2, 82, 0,     "hybrid"),
            ("req-a100-02", now - 165, 256,   384, 41.2, 1468.8, 260.8, 2.16, 0.85, 7.82, 16.4, 178, 0,    "hybrid"),
            ("req-a100-03", now - 120, 512,   512, 58.6, 1249.0, 410.0, 3.64, 0.84, 8.11, 14.8, 141, 128,  "hybrid"),
            ("req-a100-04", now - 80,  16384, 256, 2438.7, 654.2, 391.3, 3.63, 0.86, 8.22, 15.1, 71, 0,   "hybrid"),
            ("req-a100-05", now - 42,  65536, 256, 11933.3, 743.8, 344.2, 3.26, 0.88, 8.45, 16.2, 79, 0,  "hybrid"),
            ("req-a100-06", now - 12,  260000, 256, 83052.2, 679.4, 376.8, 3.53, 0.89, 8.51, 15.9, 73, 0, "hybrid"),
        ]
        for (rid, ts, pt, ng, pp_ms, gen_ms, tok_s, acc, d_ms, v_ms, gap, rnds, phit, mode) in samples:
            pp_tok_s = (pt / (pp_ms / 1000.0)) if pp_ms > 0 else 0.0
            self.history.append({
                "id": rid, "ts": ts, "prompt_tokens": pt, "n_gen": ng,
                "pp_ms": pp_ms, "pp_tok_s": round(pp_tok_s, 1), "gen_ms": gen_ms,
                "tok_s": tok_s, "avg_acc": acc, "draft_ms": d_ms, "ver_ms": v_ms,
                "max_gap_ms": gap, "rounds": rnds, "prefix_hit": phit, "mode": mode,
            })
            self.sparkline.append({"t": int(ts * 1000), "tok_s": tok_s})
            self.totals["requests"] += 1
            self.totals["prompt_tokens"] += pt
            self.totals["generated_tokens"] += ng
            self.totals["peak_tok_s"] = max(self.totals["peak_tok_s"], tok_s)
        self.logs.extend([
            "[qwen4-sm75] GPU: NVIDIA A100-SXM4-40GB (sm_80, 108 SMs, L2=40.0 MiB, auto prefill_chunk=1296)",
            "[qwen4-sm75] PLE 100% RAM-resident: 10.73 GiB loaded in 0.91 s (12.62 GB/s)",
            "[qwen4-sm75] Loaded repacked GPU weights from .sm75cache (18.49 GiB) in 4.25 s (4.67 GB/s)",
            "[qwen4-sm75] v11 Pillar 0: 100% GPU-Resident 256K KV (2.66 GiB KV fits in 20.48 GiB free VRAM)",
            "[dflash2-sm75] Loaded & repacked in 1.58 s | VRAM=409 MiB (Draft 0.84 ms/rnd)",
            "[qwen4-sm75] Captured T=1 CUDA Graph (363 nodes) + T=2..16 Verify CUDA Graphs",
            "[serve] READY mode=lossless df2=1 prefix_cache_mb=4096 (ui-demo preview)",
        ])

    def stop(self):
        self._stop.set()

    def _poll_gpu_loop(self):
        cmd = [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit,clocks.sm",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                kw = {"stdout": subprocess.PIPE, "stderr": subprocess.DEVNULL, "text": True, "timeout": 2.0}
                if IS_WIN:
                    kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
                p = subprocess.run(cmd, **kw)
                if p.returncode == 0 and p.stdout.strip():
                    parts = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]
                    if len(parts) >= 8:
                        def pf(s):
                            try:
                                return float(s)
                            except ValueError:
                                return 0.0
                        with self.lock:
                            self.gpu = {
                                "available": True,
                                "name": parts[0],
                                "vram_used_mb": pf(parts[1]),
                                "vram_total_mb": pf(parts[2]),
                                "util_pct": pf(parts[3]),
                                "temp_c": pf(parts[4]),
                                "power_w": pf(parts[5]),
                                "power_limit_w": pf(parts[6]),
                                "sm_clock_mhz": pf(parts[7]),
                            }
                            if not self.engine_info["gpu_label"]:
                                self.engine_info["gpu_label"] = parts[0]
            except Exception:
                pass
            self._stop.wait(1.5)

    def ingest_stderr_line(self, line: str):
        clean = line.rstrip("\r\n")
        if not clean:
            return
        with self.lock:
            self.logs.append(clean)
            m = re.search(r"GPU:\s*([^(]+)\((sm_\d+),\s*(\d+)\s*SMs,\s*L2=([0-9.]+)\s*MiB(?:,\s*auto prefill_chunk=(\d+))?", clean)
            if m:
                self.engine_info["gpu_label"] = m.group(1).strip()
                self.engine_info["arch"] = m.group(2)
                self.engine_info["sm_count"] = int(m.group(3))
                self.engine_info["l2_mb"] = float(m.group(4))
                if m.group(5):
                    self.engine_info["prefill_chunk"] = int(m.group(5))
                if not self.engine_info["ptx_path"]:
                    try:
                        cc = int(m.group(2).replace("sm_", ""))
                        self.engine_info["ptx_path"] = f"SM{cc}-WideMMA" if cc >= 80 else "SM75-Turing"
                    except ValueError:
                        pass
                self.load_stage = {"step": 1, "total": 5, "label": "初始化设备与内存映射", "detail": clean}
            m = re.search(r"\[vram-planner\]\s+Tier=([^\s|]+)\s*\|\s*PTX=([^\s|]+).*?kv=([^\s]+)\s+ctx=(\d+)", clean)
            if m:
                self.engine_info["vram_tier"] = m.group(1)
                self.engine_info["ptx_path"] = m.group(2)
                self.engine_info["kv_mode"] = m.group(3)
                self.engine_info["max_ctx"] = int(m.group(4))
            m = re.search(r"mode=([^\s]+).*?kv=([^\s]+)", clean)
            if m:
                self.engine_info["mode_label"] = m.group(1)
                self.engine_info["kv_mode"] = m.group(2)
            m = re.search(r"PLE 100% RAM-resident:\s*([0-9.]+)\s*GiB", clean)
            if m:
                self.engine_info["ple_gib"] = float(m.group(1))
                self.load_stage = {"step": 2, "total": 5, "label": "PLE 查表已常驻内存，正在加载 GPU 权重", "detail": clean}
            m = re.search(r"Loaded repacked GPU weights from \.sm75cache \(([0-9.]+)\s*GiB\)", clean)
            if m:
                self.engine_info["weights_gib"] = float(m.group(1))
                self.load_stage = {"step": 3, "total": 5, "label": "GPU 权重缓存加载完成，正在分配 KV Cache", "detail": clean}
            m = re.search(r"100% GPU-Resident.*?KV \(([0-9.]+)\s*GiB", clean)
            if m:
                self.engine_info["kv_gib"] = float(m.group(1))
            m = re.search(r"Sparse QSA enabled:\s*(K_top=\d+)", clean)
            if m:
                self.engine_info["sparse_qsa"] = f"Quest Dual-32t ({m.group(1)})"
            m = re.search(r"\[dflash2-sm75\] Loaded.*?VRAM=([0-9.]+)\s*MiB", clean)
            if m:
                self.engine_info["dflash2_mib"] = float(m.group(1))
                self.engine_info["dflash2_ready"] = True
                self.load_stage = {"step": 4, "total": 5, "label": "DFlash2 草稿模型就绪，正在捕获 CUDA Graph", "detail": clean}
            m = re.search(r"Captured T=1 CUDA Graph \((\d+)\s*nodes", clean)
            if m:
                self.engine_info["graph_nodes"] = int(m.group(1))
                self.load_stage = {"step": 5, "total": 5, "label": "CUDA Graph 捕获完成，预热中", "detail": clean}

    def mark_setup(self, reason: str, scanned: dict = None, current_paths: dict = None):
        with self.lock:
            self.state = "setup"
            self.error_msg = ""
            if scanned:
                self.setup_info.update({
                    "models_dir": scanned.get("models_dir", str(MODELS_DIR)),
                    "disk_free_gb": scanned.get("disk_free_gb", get_disk_free_gb(str(MODELS_DIR))),
                    "gguf_files": scanned.get("gguf_files", []),
                    "pack_files": scanned.get("pack_files", []),
                    "tokenizers": scanned.get("tokenizers", []),
                    "saved_config": scanned.get("saved_config", load_saved_config()),
                })
            self.setup_info["missing_reason"] = reason
            if current_paths is not None:
                self.setup_info["current_paths"] = dict(current_paths)
            self.load_stage = {"step": 0, "total": 5, "label": "等待首次模型配置", "detail": reason}

    def mark_loading(self, detail: str = "正在启动引擎进程"):
        with self.lock:
            self.state = "loading"
            self.error_msg = ""
            self.load_stage = {"step": 0, "total": 5, "label": "正在启动引擎进程", "detail": detail}

    def update_download(self, **kwargs):
        with self.lock:
            self.download.update(kwargs)

    def mark_ready(self, mode_info: str, df2_ready: bool, prefix_cache_mb: int = None):
        with self.lock:
            self.state = "ready"
            self.error_msg = ""
            self.ready_at = time.time()
            self.engine_info["dflash2_ready"] = df2_ready
            if prefix_cache_mb is not None:
                self.engine_info["prefix_cache_mb"] = prefix_cache_mb
            self.load_stage = {"step": 5, "total": 5, "label": "引擎就绪", "detail": f"mode={mode_info} df2={int(df2_ready)}"}

    def mark_error(self, msg: str):
        with self.lock:
            self.state = "error"
            self.error_msg = msg
            self.logs.append(f"[server][error] {msg}")

    def begin_gen(self, req_id: str, prompt_tokens: int, draft_mode: str):
        now = time.time()
        with self.lock:
            if self.state != "demo":
                self.state = "generating"
            self.active_gen = {
                "id": req_id,
                "started_at": now,
                "first_tok_at": None,
                "last_sample_at": now,
                "last_sample_toks": 0,
                "prompt_tokens": prompt_tokens,
                "generated_tokens": 0,
                "live_tok_s": 0.0,
                "ttft_ms": 0.0,
                "draft_mode": draft_mode,
                "phase": "prefill",
            }

    def on_token(self):
        now = time.time()
        with self.lock:
            ag = self.active_gen
            if not ag:
                return
            ag["generated_tokens"] += 1
            if ag["first_tok_at"] is None:
                ag["first_tok_at"] = now
                ag["ttft_ms"] = round((now - ag["started_at"]) * 1000.0, 1)
                ag["phase"] = "decode"
                ag["last_sample_at"] = now
                ag["last_sample_toks"] = 1
            else:
                dt = now - ag["last_sample_at"]
                if dt >= 0.20:
                    dn = ag["generated_tokens"] - ag["last_sample_toks"]
                    inst = dn / dt if dt > 0 else 0.0
                    tot_dt = now - ag["first_tok_at"]
                    avg = (ag["generated_tokens"] - 1) / tot_dt if tot_dt > 0 else inst
                    ag["live_tok_s"] = round(avg, 1)
                    ag["last_sample_at"] = now
                    ag["last_sample_toks"] = ag["generated_tokens"]
                    self.sparkline.append({"t": int(now * 1000), "tok_s": round(inst, 1)})

    def finish_gen(self, req_id: str, prompt_tokens: int, stats: dict, draft_mode: str):
        now = time.time()
        with self.lock:
            self.active_gen = None
            if self.state == "generating":
                self.state = "ready"
            n_gen = int(stats.get("n_gen", 0))
            pp_ms = float(stats.get("pp_ms", 0.0))
            gen_ms = float(stats.get("gen_ms", 0.0))
            tok_s = float(stats.get("tok_s", 0.0))
            pp_tok_s = (prompt_tokens / (pp_ms / 1000.0)) if pp_ms > 0 else 0.0
            entry = {
                "id": req_id,
                "ts": now,
                "prompt_tokens": prompt_tokens,
                "n_gen": n_gen,
                "pp_ms": round(pp_ms, 1),
                "pp_tok_s": round(pp_tok_s, 1),
                "gen_ms": round(gen_ms, 1),
                "tok_s": round(tok_s, 1),
                "avg_acc": round(float(stats.get("avg_acc", 1.0)), 2),
                "draft_ms": round(float(stats.get("draft_ms", 0.0)), 2),
                "ver_ms": round(float(stats.get("ver_ms", 0.0)), 2),
                "max_gap_ms": round(float(stats.get("max_gap_ms", 0.0)), 1),
                "rounds": int(stats.get("rounds", 0)),
                "prefix_hit": int(stats.get("prefix_hit", 0)),
                "mode": draft_mode,
            }
            self.history.append(entry)
            if tok_s > 0:
                self.sparkline.append({"t": int(now * 1000), "tok_s": round(tok_s, 1)})
            self.totals["requests"] += 1
            self.totals["prompt_tokens"] += prompt_tokens
            self.totals["generated_tokens"] += n_gen
            self.totals["peak_tok_s"] = round(max(self.totals["peak_tok_s"], tok_s), 1)

    def snapshot(self) -> dict:
        with self.lock:
            tot_gb = (self.gpu["vram_total_mb"] / 1024.0) if self.gpu.get("available") else 0.0
            used_gb = (self.gpu["vram_used_mb"] / 1024.0) if self.gpu.get("available") else 0.0
            free_gb = max(0.0, tot_gb - used_gb)
            rec_tier, rec_desc = recommend_vram_tier(free_gb, tot_gb)
            setup_snap = dict(self.setup_info)
            setup_snap["recommended_tier"] = rec_tier
            setup_snap["recommended_desc"] = rec_desc
            setup_snap["vram_free_gb"] = round(free_gb, 2)
            setup_snap["vram_total_gb"] = round(tot_gb, 2)
            return {
                "ts": time.time(),
                "uptime_s": round(time.time() - self.started_at, 1),
                "state": self.state,
                "error_msg": self.error_msg,
                "load_stage": dict(self.load_stage),
                "engine": dict(self.engine_info),
                "gpu": dict(self.gpu),
                "setup": setup_snap,
                "download": dict(self.download),
                "active_gen": dict(self.active_gen) if self.active_gen else None,
                "sparkline": list(self.sparkline),
                "history": list(self.history),
                "totals": dict(self.totals),
                "logs": list(self.logs)[-40:],
            }


class ModelDownloader:
    """Zero-dependency resumable HTTP Range downloader + automatic DFlash2 packer."""

    def __init__(self, hub: TelemetryHub, worker: "Sm75Worker"):
        self.hub = hub
        self.worker = worker
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread = None

    def is_active(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def cancel(self) -> dict:
        self._cancel.set()
        self.hub.update_download(stage="cancelling")
        return {"ok": True, "message": "正在暂停下载，已下载分片已保留（支持断点续传）"}

    def build_plan(self, target_dir: pathlib.Path, mirror: str, include_dflash2: bool,
                   custom_files: list = None) -> list:
        if custom_files:
            return list(custom_files)
        base = MIRROR_BASES.get(mirror, MIRROR_BASES["hf-mirror"])
        items = []
        for f in OFFICIAL_MODEL_FILES:
            items.append({
                "role": f["role"],
                "filename": f["filename"],
                "url": f"{base}/{f['repo_path']}",
                "size": int(f["size"]),
            })
        if include_dflash2:
            pack_path = target_dir / DFLASH2_PACK_NAME
            if not pack_path.is_file():
                for f in OFFICIAL_DFLASH2_FILES:
                    items.append({
                        "role": f["role"],
                        "filename": f["filename"],
                        "url": f"{base}/{f['repo_path']}",
                        "size": int(f["size"]),
                    })
        # Only download tokenizer if neither bundled nor target_dir already has it
        has_tok = (
            (target_dir / "tokenizer.json").is_file()
            or (MODELS_DIR / "tokenizer.json").is_file()
            or (ROOT_DIR / "tokenizer.json").is_file()
        )
        if not has_tok:
            items.append({
                "role": OFFICIAL_TOKENIZER_FILE["role"],
                "filename": OFFICIAL_TOKENIZER_FILE["filename"],
                "url": f"{base}/{OFFICIAL_TOKENIZER_FILE['repo_path']}",
                "size": int(OFFICIAL_TOKENIZER_FILE["size"]),
            })
        return items

    def start(self, target_dir_str: str = "", mirror: str = "hf-mirror",
              include_dflash2: bool = True, auto_boot: bool = True,
              custom_files: list = None, min_free_gb: float = None) -> tuple:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return (False, "已有模型下载任务正在进行中")
            target_dir = pathlib.Path(target_dir_str).expanduser() if target_dir_str else MODELS_DIR
            if not target_dir.is_absolute():
                target_dir = (ROOT_DIR / target_dir).resolve()
            plan = self.build_plan(target_dir, mirror, include_dflash2, custom_files=custom_files)

            # Disk space pre-check (accounts for already-downloaded bytes + .part files)
            remaining_bytes = 0
            for item in plan:
                final_p = target_dir / item["filename"]
                part_p = target_dir / (item["filename"] + ".part")
                exp = int(item.get("size", 0))
                if final_p.is_file() and (exp <= 0 or final_p.stat().st_size == exp):
                    continue
                done_part = part_p.stat().st_size if part_p.is_file() else 0
                if exp > 0:
                    remaining_bytes += max(0, exp - done_part)
            need_gb = min_free_gb if min_free_gb is not None else (
                max(0.0, (remaining_bytes / (1024 ** 3)) + 2.5) if remaining_bytes > 0 else 0.0
            )
            free_gb = get_disk_free_gb(str(target_dir))
            if need_gb > 0.05 and free_gb > 0.0 and free_gb < need_gb:
                msg = (
                    f"目标目录可用空间不足：{target_dir} 仅剩 {free_gb:.1f} GiB，"
                    f"完成本次下载与打包至少需要 {need_gb:.1f} GiB，请更换其他磁盘目录。"
                )
                self.hub.update_download(active=False, stage="error", error=msg, target_dir=str(target_dir))
                return (False, msg)

            self._cancel.clear()
            total_bytes = sum(max(0, int(x.get("size", 0))) for x in plan)
            self.hub.update_download(
                active=True,
                stage="downloading",
                current_file=plan[0]["filename"] if plan else "",
                file_idx=1 if plan else 0,
                file_total=len(plan),
                downloaded_bytes=0,
                total_bytes=total_bytes,
                file_downloaded_bytes=0,
                file_total_bytes=int(plan[0].get("size", 0)) if plan else 0,
                speed_mb_s=0.0,
                eta_s=0.0,
                mirror=mirror,
                target_dir=str(target_dir),
                error="",
            )
            self._thread = threading.Thread(
                target=self._run,
                args=(target_dir, mirror, include_dflash2, auto_boot, plan),
                daemon=True,
            )
            self._thread.start()
            return (True, "下载任务已启动")

    def _download_one(self, item: dict, target_dir: pathlib.Path,
                      prior_bytes: int, total_bytes: int, idx: int, total_files: int):
        fname = item["filename"]
        url = item["url"]
        expected = int(item.get("size", 0))
        final_p = target_dir / fname
        part_p = target_dir / (fname + ".part")

        if final_p.is_file() and (expected <= 0 or final_p.stat().st_size == expected):
            fsize = final_p.stat().st_size
            self.hub.update_download(
                current_file=fname, file_idx=idx, file_total=total_files,
                downloaded_bytes=prior_bytes + fsize,
                file_downloaded_bytes=fsize, file_total_bytes=fsize,
            )
            return final_p, fsize

        max_retries = 6
        attempt = 0
        while True:
            if self._cancel.is_set():
                raise InterruptedError("cancelled")
            offset = part_p.stat().st_size if part_p.is_file() else 0
            if expected > 0 and offset > expected:
                part_p.unlink(missing_ok=True)
                offset = 0
            if expected > 0 and offset == expected:
                os.replace(part_p, final_p)
                return final_p, expected

            headers = {"User-Agent": "qwen4-omni/20.1"}
            if offset > 0:
                headers["Range"] = f"bytes={offset}-"
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    status = getattr(resp, "status", 200)
                    clen = resp.headers.get("Content-Length")
                    file_tot = expected
                    if status == 206:
                        mode = "ab"
                        if file_tot <= 0 and clen and clen.isdigit():
                            file_tot = offset + int(clen)
                    else:
                        # Server ignored Range header; restart cleanly from 0
                        mode = "wb"
                        offset = 0
                        if file_tot <= 0 and clen and clen.isdigit():
                            file_tot = int(clen)

                    t_win = time.time()
                    b_win = 0
                    cur = offset
                    self.hub.update_download(
                        current_file=fname, file_idx=idx, file_total=total_files,
                        downloaded_bytes=prior_bytes + cur,
                        total_bytes=max(total_bytes, prior_bytes + file_tot),
                        file_downloaded_bytes=cur, file_total_bytes=file_tot,
                    )
                    with open(part_p, mode) as fh:
                        while True:
                            if self._cancel.is_set():
                                fh.flush()
                                raise InterruptedError("cancelled")
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            fh.write(chunk)
                            n = len(chunk)
                            cur += n
                            b_win += n
                            now = time.time()
                            dt = now - t_win
                            if dt >= 0.4:
                                spd = (b_win / dt) / (1024 * 1024)
                                eff_tot = max(total_bytes, prior_bytes + file_tot)
                                rem = max(0, eff_tot - (prior_bytes + cur))
                                eta = (rem / (spd * 1024 * 1024)) if spd > 0.01 else 0.0
                                self.hub.update_download(
                                    downloaded_bytes=prior_bytes + cur,
                                    total_bytes=eff_tot,
                                    file_downloaded_bytes=cur,
                                    file_total_bytes=file_tot,
                                    speed_mb_s=round(spd, 2),
                                    eta_s=round(eta, 1),
                                )
                                t_win = now
                                b_win = 0
                    if expected > 0 and cur != expected:
                        raise IOError(f"incomplete download for {fname}: got {cur} / {expected} bytes")
                    os.replace(part_p, final_p)
                    self.hub.update_download(
                        downloaded_bytes=prior_bytes + cur,
                        file_downloaded_bytes=cur,
                        file_total_bytes=max(file_tot, cur),
                    )
                    return final_p, cur
            except InterruptedError:
                raise
            except urllib.error.HTTPError as he:
                if he.code == 416 and expected > 0 and part_p.is_file() and part_p.stat().st_size == expected:
                    os.replace(part_p, final_p)
                    return final_p, expected
                attempt += 1
                if attempt > max_retries:
                    raise RuntimeError(f"下载 {fname} 失败 (HTTP {he.code}): {he.reason}")
                time.sleep(min(16, 2 ** attempt))
            except Exception as e:
                attempt += 1
                if attempt > max_retries:
                    raise RuntimeError(f"下载 {fname} 失败: {e}")
                time.sleep(min(16, 2 ** attempt))

    def _run(self, target_dir: pathlib.Path, mirror: str, include_dflash2: bool,
             auto_boot: bool, plan: list):
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            total_bytes = sum(max(0, int(x.get("size", 0))) for x in plan)
            prior_bytes = 0
            downloaded = {}
            for i, item in enumerate(plan, start=1):
                path, sz = self._download_one(item, target_dir, prior_bytes, total_bytes, i, len(plan))
                downloaded[item["role"]] = path
                prior_bytes += sz

            # Auto-pack DFlash2 safetensors -> .pack and clean up temporary 754 MiB safetensors
            pack_path = target_dir / DFLASH2_PACK_NAME
            if include_dflash2 and not pack_path.is_file() and "df2_weights" in downloaded and "df2_cfg" in downloaded:
                self.hub.update_download(
                    stage="packing",
                    current_file=DFLASH2_PACK_NAME,
                    speed_mb_s=0.0,
                    eta_s=0.0,
                )
                packer = ROOT_DIR / "scripts" / "dflash2_pack.py"
                if not packer.is_file():
                    raise RuntimeError(f"DFlash2 打包脚本缺失: {packer}")
                tmp_pack = target_dir / (DFLASH2_PACK_NAME + ".tmp")
                p = subprocess.run(
                    [sys.executable, str(packer), str(downloaded["df2_weights"]),
                     str(downloaded["df2_cfg"]), str(tmp_pack), "--q4_0", "--q4_0-selector"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                )
                if p.returncode != 0 or not tmp_pack.is_file():
                    raise RuntimeError(f"DFlash2 打包失败 (exit={p.returncode}): {(p.stdout or '')[-300:]}")
                os.replace(tmp_pack, pack_path)
                # Clean up temporary raw safetensors & config to save ~754 MiB disk
                for role in ("df2_weights", "df2_cfg"):
                    try:
                        downloaded[role].unlink(missing_ok=True)
                    except Exception:
                        pass

            self.hub.update_download(active=False, stage="done", speed_mb_s=0.0, eta_s=0.0, error="")

            if auto_boot and "gguf1" in downloaded:
                tok_p = downloaded.get("tokenizer")
                tok_str = str(tok_p) if tok_p else resolve_tokenizer_path(self.worker.args)
                cfg_data = {
                    "gguf": str(downloaded["gguf1"]),
                    "draft_pack": str(pack_path) if pack_path.is_file() else "",
                    "tokenizer": tok_str,
                    "cache_dir": str(ROOT_DIR / ".sm75cache"),
                }
                self.worker.reconfigure_and_boot(cfg_data)
        except InterruptedError:
            self.hub.update_download(active=False, stage="cancelled", speed_mb_s=0.0, eta_s=0.0, error="")
        except Exception as e:
            self.hub.update_download(active=False, stage="error", speed_mb_s=0.0, eta_s=0.0, error=str(e))
            print(f"[download] ERROR: {e}", file=sys.stderr, flush=True)


class Sm75Worker:
    def __init__(self, args, hub: TelemetryHub):
        self.args = args
        self.hub = hub
        self.lock = threading.Lock()
        self.ready = False
        self.mode_info = "unknown"
        self.df2_ready = False
        self.proc = None
        self.tok = None
        self.tok_plain = None
        self.replay_cache = AssistantReplayCache()
        self.is_demo = bool(args.ui_demo)
        self._boot_gen = 0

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
        self.hub.engine_info["model_name"] = self.model_name

        if self.is_demo:
            self.ready = True
            self.mode_info = "lossless-demo"
            self.df2_ready = True
            return

        eff = resolve_effective_paths(self.args)
        if not eff["gguf"] or not os.path.isfile(eff["gguf"]) or not eff["tokenizer"] or not os.path.isfile(eff["tokenizer"]):
            reason = "未检测到本地 Qwen4-35B-A3B 模型文件，请通过下方一键下载或手动指定本地 GGUF 路径。"
            if eff["gguf"] and os.path.isfile(eff["gguf"]) and (not eff["tokenizer"] or not os.path.isfile(eff["tokenizer"])):
                reason = "已检测到 GGUF 模型，但缺少 tokenizer.json，请指定分词器路径或点击一键补齐。"
            self.hub.mark_setup(reason, scanned=eff["scanned"], current_paths={
                "gguf": eff["gguf"], "draft_pack": eff["draft_pack"],
                "tokenizer": eff["tokenizer"], "cache_dir": eff["cache_dir"] or "",
            })
            print(f"[server] Setup mode active: {reason}", flush=True)
            return

        self._boot_thread = threading.Thread(target=self._boot_engine, args=(self._boot_gen,), daemon=True)
        self._boot_thread.start()

    def _stop_proc(self):
        proc = self.proc
        self.proc = None
        self.ready = False
        if proc and proc.poll() is None:
            try:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def reconfigure_and_boot(self, cfg_data: dict) -> tuple:
        gguf = str(cfg_data.get("gguf") or "").strip()
        if not gguf or not os.path.isfile(gguf):
            return (False, f"模型 GGUF 文件不存在: {gguf}")
        draft_pack = str(cfg_data.get("draft_pack") or "").strip()
        if draft_pack and not os.path.isfile(draft_pack):
            return (False, f"DFlash2 加速包文件不存在: {draft_pack}")
        tok = str(cfg_data.get("tokenizer") or "").strip()
        if not tok:
            # Auto-discover tokenizer next to gguf or in bundled models/
            gp = pathlib.Path(gguf).resolve()
            for c in (gp.parent / "tokenizer.json", MODELS_DIR / "tokenizer.json", ROOT_DIR / "tokenizer.json"):
                if c.is_file():
                    tok = str(c)
                    break
        if not tok or not os.path.isfile(tok):
            return (False, f"找不到 tokenizer.json（请放入 ./models/tokenizer.json 或手动指定）: {tok}")

        saved = load_saved_config()
        saved["gguf"] = str(pathlib.Path(gguf).resolve())
        saved["draft_pack"] = str(pathlib.Path(draft_pack).resolve()) if draft_pack else ""
        saved["tokenizer"] = str(pathlib.Path(tok).resolve())
        if "cache_dir" in cfg_data and cfg_data["cache_dir"] is not None:
            saved["cache_dir"] = str(cfg_data["cache_dir"]).strip()
        elif not saved.get("cache_dir"):
            saved["cache_dir"] = str(ROOT_DIR / ".sm75cache")
        if "prefer_lossless" in cfg_data:
            saved["prefer_lossless"] = bool(cfg_data["prefer_lossless"])
        if "max_ctx" in cfg_data:
            mc = cfg_data["max_ctx"]
            saved["max_ctx"] = int(mc) if (mc is not None and str(mc).strip() != "" and int(mc) > 0) else None
        save_config(saved)

        with self.lock:
            self._boot_gen += 1
            gen = self._boot_gen
            self._stop_proc()
            self.replay_cache.clear()
            self.args.gguf = saved["gguf"]
            self.args.trunk = ""
            self.args.ple = ""
            self.args.draft_pack = saved["draft_pack"]
            self.args.no_dflash2 = (not bool(saved["draft_pack"])) or bool(cfg_data.get("no_dflash2", False))
            self.args.tokenizer = saved["tokenizer"]
            if saved.get("cache_dir"):
                self.args.cache = saved["cache_dir"]
            if "prefer_lossless" in cfg_data:
                self.args.prefer_lossless = bool(cfg_data["prefer_lossless"])
            if "max_ctx" in cfg_data:
                self.args.max_ctx = saved["max_ctx"]
            self.hub.mark_loading("配置已保存，正在拉起推理引擎...")
            self._boot_thread = threading.Thread(target=self._boot_engine, args=(gen,), daemon=True)
            self._boot_thread.start()
        return (True, "配置已保存，引擎启动中")

    def _boot_engine(self, boot_gen: int = 0):
        try:
            eff = resolve_effective_paths(self.args)
            tok_path = eff["tokenizer"]
            if not tok_path or not os.path.isfile(tok_path):
                raise RuntimeError(f"Tokenizer file not found: {tok_path!r} (pass --tokenizer /path/to/tokenizer.json)")
            self.tok, self.tok_plain = build_plain_tokenizer(tok_path)

            args = self.args
            model_path = eff["gguf"]
            if not model_path or not os.path.isfile(model_path):
                raise RuntimeError(
                    f"Model GGUF not found: {model_path!r} "
                    "(pass --gguf /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)"
                )
            if not os.path.isfile(args.engine):
                raise RuntimeError(f"Engine binary not found: {args.engine!r}")
            eff_ctx = eff["max_ctx"]
            cmd = [
                args.engine,
                "--serve",
                "--gguf", model_path,
                "--draft", args.draft,
                "--draft-cap", str(args.draft_cap),
                "--cursor-cap", str(args.cursor_cap),
                "--draft-conf", str(args.draft_conf),
                "--max-ctx", str(eff_ctx if eff_ctx is not None else 0),
            ]
            if eff["ple"]:
                cmd.extend(["--ple", eff["ple"]])
            if args.no_dflash2 or not eff["draft_pack"]:
                cmd.append("--no-dflash2")
            else:
                cmd.extend(["--draft-pack", eff["draft_pack"]])
            if eff["cache_dir"]:
                os.makedirs(eff["cache_dir"], exist_ok=True)
                cmd.extend(["--cache", eff["cache_dir"]])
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
            if args.qsa_sparse_adapt is not None:
                cmd.extend(["--qsa-sparse-adapt", str(args.qsa_sparse_adapt)])
            if args.qsa_sparse_max is not None:
                cmd.extend(["--qsa-sparse-max", str(args.qsa_sparse_max)])
            if args.pf_sparse is not None:
                cmd.extend(["--pf-sparse", str(args.pf_sparse)])
            if args.prefill_chunk is not None:
                cmd.extend(["--prefill-chunk", str(args.prefill_chunk)])
            if args.tiered_kv is not None:
                cmd.extend(["--tiered-kv", str(args.tiered_kv)])
            if args.ram_budget_gb is not None:
                cmd.extend(["--ram-budget-gb", str(args.ram_budget_gb)])
            if args.cold_exp_ram is not None:
                cmd.extend(["--cold-exp-ram", str(args.cold_exp_ram)])
            if args.no_auto_vram:
                cmd.append("--no-auto-vram")
            if args.vram_cap_gb is not None:
                cmd.extend(["--vram-cap-gb", str(args.vram_cap_gb)])
            if eff["prefer_lossless"]:
                cmd.append("--prefer-lossless")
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
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )

            def _pump_stderr():
                for err_line in self.proc.stderr:
                    sys.stderr.write(err_line)
                    sys.stderr.flush()
                    self.hub.ingest_stderr_line(err_line)

            threading.Thread(target=_pump_stderr, daemon=True).start()

            while True:
                line = self.proc.stdout.readline()
                if not line:
                    if boot_gen != self._boot_gen:
                        return
                    raise RuntimeError("qwen4-sm75 exited before READY (check engine logs)")
                line = line.strip()
                if line.startswith("READY"):
                    pc_mb = None
                    for kv in line.split()[1:]:
                        if "=" in kv:
                            k, v = kv.split("=", 1)
                            if k == "mode":
                                self.mode_info = v
                            elif k == "df2":
                                self.df2_ready = (v == "1")
                            elif k == "prefix_cache_mb":
                                try:
                                    pc_mb = int(v)
                                except ValueError:
                                    pass
                    self.ready = True
                    self.hub.mark_ready(self.mode_info, self.df2_ready, pc_mb)
                    print(f"[server] Engine READY ({line})", flush=True)
                    break
        except Exception as e:
            if boot_gen != self._boot_gen:
                return
            self.hub.mark_error(str(e))
            print(f"[server] ERROR: {e}", file=sys.stderr, flush=True)

    def close(self):
        self.hub.stop()
        self._stop_proc()

    def generate_stream(self, prompt_ids, max_tokens, draft_mode="default", stop_eos=True,
                        temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, repetition_penalty=1.0, seed=None,
                        req_id=None, cancel_flag=None):
        """Yields ('tok', token_id) and finally ('done', stats_dict).
        Pass cancel_flag=[False] and set cancel_flag[0]=True to abort early on stop_sequence or client disconnect!
        """
        if not self.ready:
            raise RuntimeError("Engine is still loading")
        rid = req_id or f"req-{uuid.uuid4().hex[:8]}"
        eff_mode = self.args.draft if draft_mode == "default" else draft_mode
        eos_csv = ",".join(str(x) for x in EOS_IDS) if stop_eos else "none"
        pids_csv = ",".join(str(x) for x in prompt_ids)
        cmd_line = f"GEN {int(max_tokens)} {draft_mode} {eos_csv} {pids_csv}\n"
        use_sample = (float(temperature) > 0.0) or (float(repetition_penalty) > 1.0 + 1e-6)
        if use_sample and seed is None:
            seed = int(time.time_ns() & 0x7FFFFFFFFFFFFFFF)

        with self.lock:
            self.hub.begin_gen(rid, len(prompt_ids), eff_mode)
            stats = {}
            sent_stop = False
            try:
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
                    if cancel_flag and cancel_flag[0] and not sent_stop:
                        try:
                            self.proc.stdin.write("STOP\n")
                            self.proc.stdin.flush()
                        except Exception:
                            pass
                        sent_stop = True
                    line = self.proc.stdout.readline()
                    if not line:
                        raise RuntimeError("Engine pipe closed unexpectedly")
                    line = line.strip()
                    if line.startswith("T "):
                        self.hub.on_token()
                        if not sent_stop:
                            yield ("tok", int(line[2:]))
                            if cancel_flag and cancel_flag[0] and not sent_stop:
                                try:
                                    self.proc.stdin.write("STOP\n")
                                    self.proc.stdin.flush()
                                except Exception:
                                    pass
                                sent_stop = True
                    elif line.startswith("DONE "):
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
            finally:
                # If caller exited generator early without reaching DONE, drain pipe cleanly before releasing lock!
                if not stats and self.proc and self.proc.poll() is None:
                    if not sent_stop:
                        try:
                            self.proc.stdin.write("STOP\n")
                            self.proc.stdin.flush()
                        except Exception:
                            pass
                    try:
                        while True:
                            ln = self.proc.stdout.readline()
                            if not ln or ln.startswith("DONE ") or ln.startswith("ERR "):
                                break
                    except Exception:
                        pass
                self.hub.finish_gen(rid, len(prompt_ids), stats, eff_mode)


class IncrementalDecoder:
    """O(1) UTF-8-safe incremental ByteLevel BPE decoder (eliminates O(N^2) slowdown on 100K+ thinking blocks!)."""
    def __init__(self, tok, keep_full: bool = True):
        self.tok = tok
        self.keep_full = keep_full
        self._pending = []
        self._chunks = [] if keep_full else None
        self._emitted_cache = None

    @property
    def emitted(self) -> str:
        if not self.keep_full:
            return ""
        if self._emitted_cache is None:
            self._emitted_cache = "".join(self._chunks)
        return self._emitted_cache

    def push(self, tid: int) -> str:
        self._pending.append(tid)
        piece = self.tok.decode(self._pending, skip_special_tokens=False)
        # Hold back strictly while trailing multi-byte UTF-8 char is incomplete (bounded <= 12 tokens -> O(1)!)
        if piece.endswith("\ufffd") and len(self._pending) < 12:
            return ""
        self._pending.clear()
        if piece and self.keep_full:
            self._chunks.append(piece)
            self._emitted_cache = None
        return piece

    def flush(self) -> str:
        if not self._pending:
            return ""
        piece = self.tok.decode(self._pending, skip_special_tokens=False)
        self._pending.clear()
        if piece and self.keep_full:
            self._chunks.append(piece)
            self._emitted_cache = None
        return piece


class Qwen4StreamParser:
    """Unified streaming/non-streaming parser for Qwen4 thinking, text, <tool_call>, and stop_sequences."""

    def __init__(self, tok, in_think: bool = True, tool_schemas: dict = None, stop_sequences: list = None):
        self.tok = tok
        self.tool_schemas = tool_schemas or {}
        self.has_tools = bool(self.tool_schemas)
        self.stop_sequences = [s for s in (stop_sequences or []) if isinstance(s, str) and s]
        self.max_stop_hold = max((len(s) - 1 for s in self.stop_sequences), default=0)

        self.state = "think" if in_think else "text"
        self.strip_leading_nl = (not in_think)
        self.dec_think = IncrementalDecoder(tok, keep_full=False)
        self.dec_text = IncrementalDecoder(tok, keep_full=False)
        self.dec_tc = IncrementalDecoder(tok, keep_full=True)
        self.text_pending = ""
        self.text_tc_mode = False
        self.text_tc_buf = ""

        self.hit_eos = False
        self.stopped_by = None
        self.should_stop = False
        self.tool_calls_emitted = 0

    def _emit_text_chunk(self, chunk: str, events: list, is_final: bool = False):
        if chunk:
            if self.strip_leading_nl:
                chunk = chunk.lstrip("\n")
                if chunk:
                    self.strip_leading_nl = False
            if chunk:
                self.text_pending += chunk

        # Also catch literal text-encoded <tool_call>...</tool_call> fallback when tools are enabled
        while self.has_tools:
            if not self.text_tc_mode:
                idx = self.text_pending.find("<tool_call>")
                if idx >= 0:
                    before = self.text_pending[:idx]
                    self.text_pending = self.text_pending[idx + len("<tool_call>"):]
                    if before:
                        self._flush_stop_checked(before, events, force=True)
                    if self.should_stop:
                        return
                    self.text_tc_mode = True
                    self.text_tc_buf = ""
                    continue
                break
            else:
                self.text_tc_buf += self.text_pending
                self.text_pending = ""
                end_idx = self.text_tc_buf.find("</tool_call>")
                if end_idx >= 0:
                    raw_xml = self.text_tc_buf[:end_idx]
                    rem = self.text_tc_buf[end_idx + len("</tool_call>"):]
                    self.text_tc_mode = False
                    self.text_tc_buf = ""
                    tc = parse_qwen4_tool_call(raw_xml, self.tool_schemas)
                    if tc:
                        self.tool_calls_emitted += 1
                        events.append(("tool_call", tc))
                    self.strip_leading_nl = True
                    self.text_pending = rem.lstrip("\n")
                    if self.text_pending:
                        self.strip_leading_nl = False
                    continue
                if is_final and self.text_tc_buf.strip():
                    tc = parse_qwen4_tool_call(self.text_tc_buf, self.tool_schemas)
                    if tc:
                        self.tool_calls_emitted += 1
                        events.append(("tool_call", tc))
                    self.text_tc_mode = False
                    self.text_tc_buf = ""
                return

        if not self.text_pending:
            return

        # Check stop_sequences in text_pending
        if self.stop_sequences:
            best_idx = None
            best_seq = None
            for seq in self.stop_sequences:
                pos = self.text_pending.find(seq)
                if pos >= 0 and (best_idx is None or pos < best_idx):
                    best_idx = pos
                    best_seq = seq
            if best_idx is not None:
                before = self.text_pending[:best_idx]
                if before:
                    events.append(("text", before))
                self.text_pending = ""
                self.stopped_by = best_seq
                self.should_stop = True
                return

        if is_final:
            if self.text_pending:
                events.append(("text", self.text_pending))
                self.text_pending = ""
            return

        # Hold back minimum tail required for stop_sequences OR partial "<tool_call>" prefix
        hold = self.max_stop_hold
        if self.has_tools:
            tag = "<tool_call>"
            max_p = min(len(tag) - 1, len(self.text_pending))
            for k in range(max_p, 0, -1):
                if self.text_pending.endswith(tag[:k]):
                    hold = max(hold, k)
                    break
        if hold == 0:
            events.append(("text", self.text_pending))
            self.text_pending = ""
        elif len(self.text_pending) > hold:
            cut = len(self.text_pending) - hold
            events.append(("text", self.text_pending[:cut]))
            self.text_pending = self.text_pending[cut:]

    def _flush_stop_checked(self, text: str, events: list, force: bool = False):
        if not text:
            return
        if self.stop_sequences:
            best_idx = None
            best_seq = None
            for seq in self.stop_sequences:
                pos = text.find(seq)
                if pos >= 0 and (best_idx is None or pos < best_idx):
                    best_idx = pos
                    best_seq = seq
            if best_idx is not None:
                if best_idx > 0:
                    events.append(("text", text[:best_idx]))
                self.stopped_by = best_seq
                self.should_stop = True
                return
        events.append(("text", text))

    def feed(self, tid: int) -> list:
        events = []
        if self.should_stop:
            return events
        if tid in EOS_IDS:
            self.hit_eos = True
            return events
        if tid == THINK_OPEN_ID:
            if self.state == "text":
                rem = self.dec_text.flush()
                self._emit_text_chunk(rem, events, is_final=True)
                self.dec_text = IncrementalDecoder(self.tok, keep_full=False)
            self.state = "think"
            return events
        if tid == THINK_CLOSE_ID:
            if self.state == "think":
                rem = self.dec_think.flush()
                if rem:
                    events.append(("thinking", rem))
                self.dec_think = IncrementalDecoder(self.tok, keep_full=False)
            self.state = "text"
            self.strip_leading_nl = True
            return events
        if tid == TOOL_CALL_OPEN_ID:
            if self.state == "think":
                rem = self.dec_think.flush()
                if rem:
                    events.append(("thinking", rem))
                self.dec_think = IncrementalDecoder(self.tok, keep_full=False)
            elif self.state == "text":
                rem = self.dec_text.flush()
                self._emit_text_chunk(rem, events, is_final=True)
                self.dec_text = IncrementalDecoder(self.tok, keep_full=False)
            if self.should_stop:
                return events
            self.state = "tool_call"
            self.dec_tc = IncrementalDecoder(self.tok, keep_full=True)
            return events
        if tid == TOOL_CALL_CLOSE_ID:
            if self.state == "tool_call":
                self.dec_tc.flush()
                tc = parse_qwen4_tool_call(self.dec_tc.emitted, self.tool_schemas)
                if tc:
                    self.tool_calls_emitted += 1
                    events.append(("tool_call", tc))
                self.dec_tc = IncrementalDecoder(self.tok, keep_full=True)
                self.state = "text"
                self.strip_leading_nl = True
            return events

        if self.state == "think":
            txt = self.dec_think.push(tid)
            if txt:
                events.append(("thinking", txt))
        elif self.state == "tool_call":
            self.dec_tc.push(tid)
        else:
            txt = self.dec_text.push(tid)
            if txt:
                self._emit_text_chunk(txt, events, is_final=False)
        return events

    def finish(self) -> list:
        events = []
        if self.should_stop:
            return events
        if self.state == "think":
            rem = self.dec_think.flush()
            if rem:
                events.append(("thinking", rem))
        elif self.state == "tool_call":
            self.dec_tc.flush()
            tc = parse_qwen4_tool_call(self.dec_tc.emitted, self.tool_schemas)
            if tc:
                self.tool_calls_emitted += 1
                events.append(("tool_call", tc))
            elif self.dec_tc.emitted.strip():
                self._emit_text_chunk(self.dec_tc.emitted, events, is_final=True)
        else:
            rem = self.dec_text.flush()
            self._emit_text_chunk(rem, events, is_final=True)
        return events


class MonitorHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def make_handler(worker: Sm75Worker, hub: TelemetryHub, downloader: ModelDownloader, shutdown_event: threading.Event):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            # Silence high-frequency telemetry polling from cluttering terminal logs
            if args and isinstance(args[0], str) and ("/api/status" in args[0] or "/api/events" in args[0]):
                return
            sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, path: pathlib.Path):
            if not path.is_file():
                self._send_json(404, {"error": f"console UI missing: {path}"})
                return
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            route = self.path.split("?", 1)[0]
            if route in ("/", "/console", "/index.html"):
                self._send_html(WEB_CONSOLE_PATH)
            elif route == "/api/status":
                self._send_json(200, hub.snapshot())
            elif route == "/api/scan_models":
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                extra_dir = (qs.get("dir") or [""])[0].strip()
                res = scan_models(extra_dir=extra_dir)
                self._send_json(200, res)
            elif route == "/api/events":
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                try:
                    while not shutdown_event.is_set():
                        snap = hub.snapshot()
                        payload = f"data: {json.dumps(snap, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(payload)
                        self.wfile.flush()
                        shutdown_event.wait(0.35 if (snap["active_gen"] or snap["download"]["active"]) else 1.2)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return
            elif route == "/health":
                self._send_json(200, {
                    "status": "ok" if worker.ready else hub.state,
                    "model": worker.model_name,
                    "mode": worker.mode_info,
                    "dflash2": worker.df2_ready,
                })
            elif route == "/v1/models":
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

            route = self.path.split("?", 1)[0]
            if route == "/api/configure":
                ok, msg = worker.reconfigure_and_boot(req if isinstance(req, dict) else {})
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
                return
            elif route == "/api/download/start":
                if not isinstance(req, dict):
                    req = {}
                ok, msg = downloader.start(
                    target_dir_str=str(req.get("target_dir") or "").strip(),
                    mirror=str(req.get("mirror") or "hf-mirror").strip(),
                    include_dflash2=bool(req.get("include_dflash2", True)),
                    auto_boot=bool(req.get("auto_boot", True)),
                    custom_files=req.get("test_files") if isinstance(req.get("test_files"), list) else None,
                    min_free_gb=float(req["min_free_gb"]) if req.get("min_free_gb") is not None else None,
                )
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
                return
            elif route == "/api/download/cancel":
                self._send_json(200, downloader.cancel())
                return

            if not worker.ready:
                self._send_json(503, {"error": f"Engine is not ready yet (state={hub.state})."})
                return

            if route == "/v1/chat/completions":
                if worker.is_demo:
                    self._handle_demo_chat(req)
                else:
                    self._handle_chat(req)
            elif route == "/v1/messages":
                self._handle_anthropic_messages(req)
            elif route == "/v1/messages/count_tokens":
                self._handle_anthropic_count_tokens(req)
            elif route == "/v1/completions":
                self._handle_completion(req)
            else:
                self._send_json(404, {"error": "not found"})

        def _handle_demo_chat(self, req):
            messages = req.get("messages", [])
            stream = bool(req.get("stream", False))
            enable_thinking = bool(req.get("enable_thinking", True))
            draft_mode = str(req.get("draft_mode", "hybrid"))
            req_max = int(req.get("max_tokens") or req.get("max_completion_tokens") or 0)
            demo_ctx = int(hub.engine_info.get("max_ctx") or worker.args.max_ctx or 262144)
            eff_max = req_max if req_max > 0 else demo_ctx
            temperature = float(req.get("temperature", 0.0) or 0.0)
            top_p = float(req.get("top_p", 1.0) if req.get("top_p") is not None else 1.0)
            top_k = int(req.get("top_k", 0) or 0)
            min_p = float(req.get("min_p", 0.0) or 0.0)
            rep_pen = float(req.get("repetition_penalty", 1.0) if req.get("repetition_penalty") is not None else 1.0)
            cid = f"chatcmpl-{uuid.uuid4().hex[:10]}"
            created = int(time.time())
            user_text = ""
            for m in reversed(messages):
                if m.get("role") == "user":
                    user_text = str(m.get("content", ""))
                    break
            prompt_tokens = max(24, len(user_text) * 2)
            think_chunks = [
                f"检查当前引擎配置：UD-IQ4_XS 无损权重，262K Q8_0 全显存 KV，最大输出上限 {eff_max:,} tokens，",
                f"采样参数 Temp={temperature:.2f} / Top-P={top_p:.2f} / Top-K={top_k} / Min-P={min_p:.2f} / Rep={rep_pen:.2f}，",
                "DFlash2 单轮 0.84 ms，准备返回清晰简洁的演示回复。"
            ] if enable_thinking else []
            ans_chunks = [
                "当前运行在 UI 演示模式（未占用本地 GPU 显存）。\n\n",
                f"本次请求参数已完整透传：最大输出 {eff_max:,} tokens · 模式 {draft_mode} · Temp {temperature:.2f} · Top-P {top_p:.2f} · Top-K {top_k}。\n",
                "实际启动 server.py 接入 qwen4-sm75 后，这里会直接流式输出 Qwen4-35B-A3B 的真实思考过程与正文，",
                "同时实时刷新吞吐波形图、DFlash2 推测接受率（avg_acc）、显存占用与请求历史。"
            ]

            hub.begin_gen(cid, prompt_tokens, draft_mode)
            t0 = time.time()
            n_gen = 0
            if stream:
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                client_gone = False
                def send_sse(payload):
                    nonlocal client_gone
                    if client_gone:
                        return
                    try:
                        self.wfile.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        client_gone = True

                time.sleep(0.08)
                for chunk in think_chunks:
                    if client_gone:
                        break
                    for _ in chunk:
                        n_gen += 1
                        hub.on_token()
                    send_sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": worker.model_name,
                              "choices": [{"index": 0, "delta": {"reasoning_content": chunk}, "finish_reason": None}]})
                    time.sleep(0.12)
                for chunk in ans_chunks:
                    if client_gone:
                        break
                    for _ in chunk:
                        n_gen += 1
                        hub.on_token()
                    send_sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": worker.model_name,
                              "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}]})
                    time.sleep(0.14)
                gen_ms = max(120.0, (time.time() - t0) * 1000.0)
                tok_s = 378.4 if draft_mode != "none" else 181.2
                stats = {"n_gen": n_gen, "pp_ms": 34.2, "gen_ms": round(gen_ms, 1), "tok_s": tok_s,
                         "rounds": max(1, n_gen // 4), "avg_acc": 3.64 if draft_mode != "none" else 1.0,
                         "draft_ms": 0.84 if draft_mode != "none" else 0.0, "ver_ms": 7.96, "max_gap_ms": 14.9, "prefix_hit": 0}
                hub.finish_gen(cid, prompt_tokens, stats, draft_mode)
                if not client_gone:
                    send_sse({
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": worker.model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": n_gen, "total_tokens": prompt_tokens + n_gen},
                        "timings": stats,
                    })
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        pass
                return

            stats = {"n_gen": 96, "pp_ms": 34.2, "gen_ms": 254.0, "tok_s": 378.0, "rounds": 27, "avg_acc": 3.56,
                     "draft_ms": 0.84, "ver_ms": 7.96, "max_gap_ms": 14.9, "prefix_hit": 0}
            hub.finish_gen(cid, prompt_tokens, stats, draft_mode)
            self._send_json(200, {
                "id": cid, "object": "chat.completion", "created": created, "model": worker.model_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "reasoning_content": "".join(think_chunks), "content": "".join(ans_chunks)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 96, "total_tokens": prompt_tokens + 96},
                "timings": stats,
            })

        def _handle_chat(self, req):
            messages = req.get("messages", [])
            req_max = req.get("max_tokens")
            if req_max is None:
                req_max = req.get("max_completion_tokens")
            stream = bool(req.get("stream", False))
            enable_thinking = req.get("enable_thinking", None)
            if enable_thinking is not None:
                enable_thinking = bool(enable_thinking)
            reasoning_effort = req.get("reasoning_effort") or None
            preserve_thinking = bool(req.get("preserve_thinking", True))
            draft_mode = str(req.get("draft_mode", "default"))
            stop_eos = not bool(req.get("ignore_eos", False))

            # Tools & tool_choice
            tool_choice = req.get("tool_choice")
            raw_tools = req.get("tools") if isinstance(req.get("tools"), list) else []
            tools = [] if tool_choice == "none" else raw_tools
            tool_schemas = extract_tool_schemas(tools)

            # Stop sequences
            raw_stop = req.get("stop")
            if isinstance(raw_stop, str) and raw_stop:
                stop_sequences = [raw_stop]
            elif isinstance(raw_stop, list):
                stop_sequences = [str(s) for s in raw_stop if isinstance(s, str) and s]
            else:
                stop_sequences = []

            guard_on = not bool(getattr(worker.args, "no_default_sampling_guard", False))
            cap_effort = getattr(worker.args, "cap_effort", None)
            sp = resolve_sampling_params(req, guard_enabled=guard_on)
            effort = resolve_reasoning_effort(enable_thinking=enable_thinking, reasoning_effort=reasoning_effort, cap_effort=cap_effort)
            eff_thinking = (effort != "off")

            replay_cache = getattr(worker, "replay_cache", None)
            segments = render_chat_segments(
                messages,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                tools=tools if tools else None,
                preserve_thinking=preserve_thinking,
                add_generation_prompt=True,
                replay_cache=replay_cache,
                cap_effort=cap_effort,
            )
            prompt_ids = encode_chat_segments(worker.tok_plain, segments)
            if not prompt_ids:
                self._send_json(400, {"error": "empty prompt"})
                return
            eff_ctx_limit = int(hub.engine_info.get("max_ctx") or worker.args.max_ctx or 65536)
            rem_ctx = max(1, eff_ctx_limit - len(prompt_ids) - 1)
            if req_max is None or int(req_max) <= 0:
                max_tokens = rem_ctx
            else:
                max_tokens = min(int(req_max), rem_ctx)

            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            parser = Qwen4StreamParser(
                worker.tok,
                in_think=eff_thinking,
                tool_schemas=tool_schemas,
                stop_sequences=stop_sequences,
            )
            cancel_flag = [False]

            if stream:
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                client_gone = False
                def send_sse(payload):
                    nonlocal client_gone
                    if client_gone:
                        return
                    try:
                        data = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(data)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        client_gone = True
                        cancel_flag[0] = True

                tc_idx = 0
                raw_gen_ids = []
                rec_think = []
                rec_text = []
                rec_tcs = []
                def emit_events(ev_list):
                    nonlocal tc_idx
                    for ev_type, ev_val in ev_list:
                        if ev_type == "thinking":
                            rec_think.append(ev_val)
                            send_sse({
                                "id": cid, "object": "chat.completion.chunk", "created": created,
                                "model": worker.model_name,
                                "choices": [{"index": 0, "delta": {"reasoning_content": ev_val}, "finish_reason": None}],
                            })
                        elif ev_type == "text":
                            rec_text.append(ev_val)
                            send_sse({
                                "id": cid, "object": "chat.completion.chunk", "created": created,
                                "model": worker.model_name,
                                "choices": [{"index": 0, "delta": {"content": ev_val}, "finish_reason": None}],
                            })
                        elif ev_type == "tool_call":
                            rec_tcs.append(ev_val)
                            send_sse({
                                "id": cid, "object": "chat.completion.chunk", "created": created,
                                "model": worker.model_name,
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": tc_idx,
                                            "id": ev_val["id"],
                                            "type": "function",
                                            "function": {
                                                "name": ev_val["name"],
                                                "arguments": json.dumps(ev_val["arguments"], ensure_ascii=False),
                                            },
                                        }]
                                    },
                                    "finish_reason": None,
                                }],
                            })
                            tc_idx += 1

                stats = {}
                for kind, val in worker.generate_stream(
                    prompt_ids, max_tokens, draft_mode=draft_mode, stop_eos=stop_eos,
                    temperature=sp["temperature"], top_p=sp["top_p"], top_k=sp["top_k"],
                    min_p=sp["min_p"], repetition_penalty=sp["repetition_penalty"],
                    seed=sp["seed"], req_id=cid, cancel_flag=cancel_flag,
                ):
                    if kind == "tok":
                        raw_gen_ids.append(val)
                        evs = parser.feed(val)
                        if evs:
                            emit_events(evs)
                        if parser.should_stop or client_gone:
                            cancel_flag[0] = True
                    elif kind == "done":
                        stats = val

                rem_evs = parser.finish()
                if rem_evs and not client_gone:
                    emit_events(rem_evs)
                if replay_cache is not None and not client_gone and parser.stopped_by is None and raw_gen_ids:
                    replay_cache.record(
                        raw_gen_ids, "".join(rec_think), "".join(rec_text), rec_tcs,
                        effort_off=(not eff_thinking),
                    )

                prefix_hit = int(stats.get("prefix_hit", 0))
                if parser.tool_calls_emitted > 0:
                    finish = "tool_calls"
                elif parser.hit_eos or parser.stopped_by is not None:
                    finish = "stop"
                else:
                    finish = "length"

                send_sse({
                    "id": cid, "object": "chat.completion.chunk", "created": created,
                    "model": worker.model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": int(stats.get("n_gen", 0)),
                        "total_tokens": len(prompt_ids) + int(stats.get("n_gen", 0)),
                        "prompt_tokens_details": {"cached_tokens": prefix_hit},
                    },
                    "timings": stats,
                })
                if not client_gone:
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        pass
                return

            # Non-streaming OpenAI /v1/chat/completions
            raw_gen_ids = []
            think_parts = []
            text_parts = []
            tool_calls_out = []
            stats = {}

            def collect_events(ev_list):
                for ev_type, ev_val in ev_list:
                    if ev_type == "thinking":
                        think_parts.append(ev_val)
                    elif ev_type == "text":
                        text_parts.append(ev_val)
                    elif ev_type == "tool_call":
                        tool_calls_out.append({
                            "id": ev_val["id"],
                            "type": "function",
                            "function": {
                                "name": ev_val["name"],
                                "arguments": json.dumps(ev_val["arguments"], ensure_ascii=False),
                            },
                        })

            for kind, val in worker.generate_stream(
                prompt_ids, max_tokens, draft_mode=draft_mode, stop_eos=stop_eos,
                temperature=sp["temperature"], top_p=sp["top_p"], top_k=sp["top_k"],
                min_p=sp["min_p"], repetition_penalty=sp["repetition_penalty"],
                seed=sp["seed"], req_id=cid, cancel_flag=cancel_flag,
            ):
                if kind == "tok":
                    raw_gen_ids.append(val)
                    collect_events(parser.feed(val))
                    if parser.should_stop:
                        cancel_flag[0] = True
                elif kind == "done":
                    stats = val
            collect_events(parser.finish())
            if replay_cache is not None and parser.stopped_by is None and raw_gen_ids:
                replay_cache.record(
                    raw_gen_ids, "".join(think_parts), "".join(text_parts), tool_calls_out,
                    effort_off=(not eff_thinking),
                )

            prefix_hit = int(stats.get("prefix_hit", 0))
            full_text = "".join(text_parts)
            full_think = "".join(think_parts).strip("\n")
            msg = {"role": "assistant", "content": full_text if (full_text or not tool_calls_out) else None}
            if full_think:
                msg["reasoning_content"] = full_think
            if tool_calls_out:
                msg["tool_calls"] = tool_calls_out
            if tool_calls_out:
                finish = "tool_calls"
            elif parser.hit_eos or parser.stopped_by is not None:
                finish = "stop"
            else:
                finish = "length"
            self._send_json(200, {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": worker.model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": int(stats.get("n_gen", 0)),
                    "total_tokens": len(prompt_ids) + int(stats.get("n_gen", 0)),
                    "prompt_tokens_details": {"cached_tokens": prefix_hit},
                },
                "timings": stats,
            })

        def _handle_anthropic_count_tokens(self, req):
            if worker.is_demo or worker.tok_plain is None:
                self._send_json(200, {"input_tokens": max(1, len(json.dumps(req)) // 4)})
                return
            cap_effort = getattr(worker.args, "cap_effort", None)
            replay_cache = getattr(worker, "replay_cache", None)
            conv = anthropic_to_internal(req, cap_effort=cap_effort)
            segments = render_chat_segments(
                conv["messages"],
                enable_thinking=conv["enable_thinking"],
                reasoning_effort=conv["reasoning_effort"],
                tools=conv["tools"] if conv["tools"] else None,
                preserve_thinking=conv["preserve_thinking"],
                add_generation_prompt=True,
                replay_cache=replay_cache,
                cap_effort=cap_effort,
            )
            prompt_ids = encode_chat_segments(worker.tok_plain, segments)
            self._send_json(200, {"input_tokens": len(prompt_ids)})

        def _handle_anthropic_messages(self, req):
            if worker.is_demo:
                self._send_json(503, {"type": "error", "error": {"type": "api_error", "message": "Anthropic API unavailable in --ui-demo mode"}})
                return
            cap_effort = getattr(worker.args, "cap_effort", None)
            replay_cache = getattr(worker, "replay_cache", None)
            conv = anthropic_to_internal(req, cap_effort=cap_effort)
            req_model = str(req.get("model") or worker.model_name)
            stream = bool(req.get("stream", False))
            req_max = req.get("max_tokens")
            draft_mode = str(req.get("draft_mode", "default"))
            guard_on = not bool(getattr(worker.args, "no_default_sampling_guard", False))
            default_temp = float(getattr(worker.args, "default_temp", 0.6))
            sp = resolve_sampling_params(req, guard_enabled=guard_on, default_temp=default_temp)

            segments = render_chat_segments(
                conv["messages"],
                enable_thinking=conv["enable_thinking"],
                reasoning_effort=conv["reasoning_effort"],
                tools=conv["tools"] if conv["tools"] else None,
                preserve_thinking=conv["preserve_thinking"],
                add_generation_prompt=True,
                replay_cache=replay_cache,
                cap_effort=cap_effort,
            )
            prompt_ids = encode_chat_segments(worker.tok_plain, segments)
            if not prompt_ids:
                self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "empty prompt"}})
                return

            eff_ctx_limit = int(hub.engine_info.get("max_ctx") or worker.args.max_ctx or 65536)
            rem_ctx = max(1, eff_ctx_limit - len(prompt_ids) - 1)
            if req_max is None or int(req_max) <= 0:
                max_tokens = min(8192, rem_ctx)
            else:
                max_tokens = min(int(req_max), rem_ctx)

            msg_id = f"msg_{uuid.uuid4().hex[:20]}"
            tool_schemas = extract_tool_schemas(conv["tools"])
            parser = Qwen4StreamParser(
                worker.tok,
                in_think=conv["enable_thinking"],
                tool_schemas=tool_schemas,
                stop_sequences=conv["stop_sequences"],
            )
            cancel_flag = [False]

            if stream:
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                client_gone = False
                def send_ev(ev_name: str, payload: dict):
                    nonlocal client_gone
                    if client_gone:
                        return
                    try:
                        raw_ev = f"event: {ev_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(raw_ev)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        client_gone = True
                        cancel_flag[0] = True

                send_ev("message_start", {
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": req_model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": len(prompt_ids),
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": 0,
                            "output_tokens": 0,
                        },
                    },
                })

                block_idx = -1
                open_block_type = None  # None | "thinking" | "text"
                raw_gen_ids = []
                rec_think = []
                rec_text = []
                rec_tcs = []

                def close_open_block():
                    nonlocal open_block_type
                    if open_block_type is None:
                        return
                    if open_block_type == "thinking":
                        send_ev("content_block_delta", {
                            "type": "content_block_delta",
                            "index": block_idx,
                            "delta": {"type": "signature_delta", "signature": "qwen4_local"},
                        })
                    send_ev("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                    open_block_type = None

                def emit_anthropic_events(ev_list):
                    nonlocal block_idx, open_block_type
                    for ev_type, ev_val in ev_list:
                        if ev_type == "thinking":
                            rec_think.append(ev_val)
                            if open_block_type != "thinking":
                                close_open_block()
                                block_idx += 1
                                open_block_type = "thinking"
                                send_ev("content_block_start", {
                                    "type": "content_block_start",
                                    "index": block_idx,
                                    "content_block": {"type": "thinking", "thinking": ""},
                                })
                            send_ev("content_block_delta", {
                                "type": "content_block_delta",
                                "index": block_idx,
                                "delta": {"type": "thinking_delta", "thinking": ev_val},
                            })
                        elif ev_type == "text":
                            rec_text.append(ev_val)
                            if open_block_type != "text":
                                close_open_block()
                                block_idx += 1
                                open_block_type = "text"
                                send_ev("content_block_start", {
                                    "type": "content_block_start",
                                    "index": block_idx,
                                    "content_block": {"type": "text", "text": ""},
                                })
                            send_ev("content_block_delta", {
                                "type": "content_block_delta",
                                "index": block_idx,
                                "delta": {"type": "text_delta", "text": ev_val},
                            })
                        elif ev_type == "tool_call":
                            rec_tcs.append(ev_val)
                            close_open_block()
                            block_idx += 1
                            send_ev("content_block_start", {
                                "type": "content_block_start",
                                "index": block_idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": ev_val["id"],
                                    "name": ev_val["name"],
                                    "input": {},
                                },
                            })
                            send_ev("content_block_delta", {
                                "type": "content_block_delta",
                                "index": block_idx,
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": json.dumps(ev_val["arguments"], ensure_ascii=False),
                                },
                            })
                            send_ev("content_block_stop", {"type": "content_block_stop", "index": block_idx})

                stats = {}
                for kind, val in worker.generate_stream(
                    prompt_ids, max_tokens, draft_mode=draft_mode, stop_eos=True,
                    temperature=sp["temperature"], top_p=sp["top_p"], top_k=sp["top_k"],
                    min_p=sp["min_p"], repetition_penalty=sp["repetition_penalty"],
                    seed=sp["seed"], req_id=msg_id, cancel_flag=cancel_flag,
                ):
                    if kind == "tok":
                        raw_gen_ids.append(val)
                        evs = parser.feed(val)
                        if evs:
                            emit_anthropic_events(evs)
                        if parser.should_stop or client_gone:
                            cancel_flag[0] = True
                    elif kind == "done":
                        stats = val

                rem_evs = parser.finish()
                if rem_evs and not client_gone:
                    emit_anthropic_events(rem_evs)
                if not client_gone:
                    close_open_block()
                if replay_cache is not None and not client_gone and parser.stopped_by is None and raw_gen_ids:
                    replay_cache.record(
                        raw_gen_ids, "".join(rec_think), "".join(rec_text), rec_tcs,
                        effort_off=(not conv["enable_thinking"]),
                    )

                prefix_hit = int(stats.get("prefix_hit", 0))
                n_gen = int(stats.get("n_gen", 0))
                if parser.tool_calls_emitted > 0:
                    stop_reason = "tool_use"
                elif parser.stopped_by is not None:
                    stop_reason = "stop_sequence"
                elif parser.hit_eos:
                    stop_reason = "end_turn"
                else:
                    stop_reason = "max_tokens"

                send_ev("message_delta", {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": parser.stopped_by},
                    "usage": {
                        "input_tokens": max(0, len(prompt_ids) - prefix_hit),
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": prefix_hit,
                        "output_tokens": n_gen,
                    },
                })
                send_ev("message_stop", {"type": "message_stop"})
                return

            # Non-streaming Anthropic /v1/messages
            raw_gen_ids = []
            think_parts = []
            text_parts = []
            tool_blocks = []
            stats = {}

            def collect_anth(ev_list):
                for ev_type, ev_val in ev_list:
                    if ev_type == "thinking":
                        think_parts.append(ev_val)
                    elif ev_type == "text":
                        text_parts.append(ev_val)
                    elif ev_type == "tool_call":
                        tool_blocks.append({
                            "type": "tool_use",
                            "id": ev_val["id"],
                            "name": ev_val["name"],
                            "input": ev_val["arguments"],
                        })

            for kind, val in worker.generate_stream(
                prompt_ids, max_tokens, draft_mode=draft_mode, stop_eos=True,
                temperature=sp["temperature"], top_p=sp["top_p"], top_k=sp["top_k"],
                min_p=sp["min_p"], repetition_penalty=sp["repetition_penalty"],
                seed=sp["seed"], req_id=msg_id, cancel_flag=cancel_flag,
            ):
                if kind == "tok":
                    raw_gen_ids.append(val)
                    collect_anth(parser.feed(val))
                    if parser.should_stop:
                        cancel_flag[0] = True
                elif kind == "done":
                    stats = val
            collect_anth(parser.finish())
            if replay_cache is not None and parser.stopped_by is None and raw_gen_ids:
                replay_cache.record(
                    raw_gen_ids, "".join(think_parts), "".join(text_parts), tool_blocks,
                    effort_off=(not conv["enable_thinking"]),
                )

            content_blocks = []
            full_think = "".join(think_parts).strip("\n")
            full_text = "".join(text_parts)
            if full_think:
                content_blocks.append({"type": "thinking", "thinking": full_think, "signature": "qwen4_local"})
            if full_text or (not tool_blocks and not full_think):
                content_blocks.append({"type": "text", "text": full_text})
            content_blocks.extend(tool_blocks)

            prefix_hit = int(stats.get("prefix_hit", 0))
            n_gen = int(stats.get("n_gen", 0))
            if tool_blocks:
                stop_reason = "tool_use"
            elif parser.stopped_by is not None:
                stop_reason = "stop_sequence"
            elif parser.hit_eos:
                stop_reason = "end_turn"
            else:
                stop_reason = "max_tokens"

            self._send_json(200, {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": req_model,
                "content": content_blocks,
                "stop_reason": stop_reason,
                "stop_sequence": parser.stopped_by,
                "usage": {
                    "input_tokens": max(0, len(prompt_ids) - prefix_hit),
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": prefix_hit,
                    "output_tokens": n_gen,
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
            cid = f"cmpl-{uuid.uuid4().hex[:12]}"
            stats = {}
            hit_eos = False
            for kind, val in worker.generate_stream(prompt_ids, max_tokens, draft_mode=draft_mode, stop_eos=stop_eos,
                                                    temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                                                    repetition_penalty=repetition_penalty, seed=seed, req_id=cid):
                if kind == "tok":
                    if val in EOS_IDS:
                        hit_eos = True
                        continue
                    dec.push(val)
                elif kind == "done":
                    stats = val
            dec.flush()
            self._send_json(200, {
                "id": cid,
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


def can_open_browser() -> bool:
    if IS_WIN or sys.platform == "darwin":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def main():
    ap = argparse.ArgumentParser(description="OpenAI-compatible server + monitor console for Qwen4-35B-A3B engine")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--engine", default=DEFAULT_ENGINE)
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--gguf", default=None, help="Standard Unsloth/llama.cpp Qwen4 GGUF (auto-detects -00002-of-00002.gguf PLE)")
    ap.add_argument("--trunk", default=DEFAULT_TRUNK)
    ap.add_argument("--ple", default=DEFAULT_PLE)
    ap.add_argument("--draft-pack", default=DEFAULT_DRAFT_PACK)
    ap.add_argument("--draft", default="hybrid", choices=["none", "dflash2", "cursor", "hybrid"])
    ap.add_argument("--draft-cap", type=int, default=8)
    ap.add_argument("--cursor-cap", type=int, default=16)
    ap.add_argument("--draft-conf", type=float, default=0.35)
    ap.add_argument("--max-ctx", type=int, default=None, help="Context window override (default: Auto-VRAM optimal)")
    ap.add_argument("--cache", default=None, help="Persistent .sm75cache directory (default: ./.sm75cache)")
    ap.add_argument("--no-cache", action="store_true", help="Disable persistent .sm75cache")
    ap.add_argument("--download-models", action="store_true", help="Download official GGUF (+DFlash2) before starting")
    ap.add_argument("--download-only", action="store_true", help="Download models and exit without starting server")
    ap.add_argument("--mirror", default="hf-mirror", choices=["hf-mirror", "huggingface"], help="Model download source")
    ap.add_argument("--models-dir", default=str(MODELS_DIR), help="Target directory for --download-models")
    ap.add_argument("--prefix-cache-mb", type=int, default=-1, help="Host-RAM prefix cache budget in MiB (-1=auto by available RAM, 0=off)")
    ap.add_argument("--no-default-sampling-guard", action="store_true", help="Disable automatic top_p=0.95/top_k=20 guard when temperature>0 and top_p/top_k omitted")
    ap.add_argument("--default-temp", type=float, default=0.6, help="Default temperature for Anthropic /v1/messages when client omits temperature (default: 0.6; try 0.4 for higher stochastic acc, 0 for greedy)")
    ap.add_argument("--cap-effort", default=None, choices=["low", "high"], help="Optional ceiling for client reasoning_effort (e.g. --cap-effort high caps xhigh -> high)")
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
    ap.add_argument("--qsa-sparse-adapt", type=int, default=None)
    ap.add_argument("--qsa-sparse-max", type=int, default=None)
    ap.add_argument("--pf-sparse", type=int, default=None)
    ap.add_argument("--prefill-chunk", type=int, default=None)
    ap.add_argument("--tiered-kv", type=int, default=None)
    ap.add_argument("--ram-budget-gb", type=int, default=None)
    ap.add_argument("--no-dflash2", action="store_true")
    ap.add_argument("--cold-exp-ram", type=int, default=None)
    ap.add_argument("--no-auto-vram", action="store_true", help="Disable V20 Auto-VRAM Planner")
    ap.add_argument("--vram-cap-gb", type=float, default=None, help="Simulate smaller VRAM cap in GiB (e.g. 12 or 16)")
    ap.add_argument("--prefer-lossless", action="store_true", help="Prefer Lossless + CPU cold offload over IQ3_S on 12 GB GPUs")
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
    ap.add_argument("--open-ui", dest="open_ui", action="store_true", default=True, help="Automatically open the web monitor console in default browser")
    ap.add_argument("--no-ui", dest="open_ui", action="store_false", help="Do not auto-open browser on startup")
    ap.add_argument("--ui-demo", action="store_true", help="Start web monitor console in zero-GPU preview mode (no model loaded)")
    args = ap.parse_args()

    shutdown_event = threading.Event()
    hub = TelemetryHub(args, model_name="qwen4-35b-a3b-sm75", is_demo=args.ui_demo)
    worker = Sm75Worker(args, hub)
    downloader = ModelDownloader(hub, worker)

    if args.download_models or args.download_only:
        ok, msg = downloader.start(
            target_dir_str=args.models_dir,
            mirror=args.mirror,
            include_dflash2=(not args.no_dflash2),
            auto_boot=(not args.download_only),
        )
        if not ok:
            print(f"[download] ERROR: {msg}", file=sys.stderr, flush=True)
            sys.exit(1)
        print(f"[download] Started ({args.mirror} -> {args.models_dir})...", flush=True)
        while downloader.is_active():
            dl = hub.snapshot()["download"]
            tot = max(1, dl["total_bytes"])
            pct = (dl["downloaded_bytes"] / tot) * 100.0
            print(
                f"\r[download] [{dl['file_idx']}/{dl['file_total']}] {dl['current_file']} "
                f"{pct:5.1f}% ({dl['speed_mb_s']:.1f} MB/s, ETA {int(dl['eta_s'])}s)   ",
                end="", flush=True,
            )
            time.sleep(1.0)
        print("", flush=True)
        dl = hub.snapshot()["download"]
        if dl["stage"] != "done":
            print(f"[download] FAILED: {dl.get('error') or dl['stage']}", file=sys.stderr, flush=True)
            sys.exit(1)
        print("[download] All model files ready.", flush=True)
        if args.download_only:
            worker.close()
            return

    httpd = MonitorHTTPServer((args.host, args.port), make_handler(worker, hub, downloader, shutdown_event))

    open_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    console_url = f"http://{open_host}:{args.port}/"
    print(f"[server] Console UI    : {console_url}", flush=True)
    print(f"[server] OpenAI API    : {console_url}v1/chat/completions  (model={worker.model_name}, draft={args.draft})", flush=True)
    print(f"[server] Anthropic API : {console_url}v1/messages  (Claude Code native direct)", flush=True)

    if args.open_ui and can_open_browser():
        def _open_later():
            time.sleep(0.6)
            try:
                webbrowser.open(console_url)
            except Exception:
                pass
        threading.Thread(target=_open_later, daemon=True).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[server] Shutting down...", flush=True)
    finally:
        shutdown_event.set()
        httpd.server_close()
        worker.close()


if __name__ == "__main__":
    main()
