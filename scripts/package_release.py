#!/usr/bin/env python3
"""Package V20 Omni-Silicon public release archives with strict zero-leak / zero-CRLF / PE-import gates."""
import argparse
import hashlib
import io
import os
import pathlib
import struct
import sys
import tarfile
import time
import zipfile

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
DIST_DIR = ROOT_DIR / "dist"

FORBIDDEN_PATTERNS = [
    b"Users\\Winge",
    b"Users/Winge",
    b"strata-setup",
    b"C:\\BuildTools",
    b"phase2-ud-iq4xs",
    b"phase3-dflash2-sm75",
]

LINUX_EXEC_RELS = {
    "start.sh",
    "start_a100.sh",
    "scripts/build_linux.sh",
    "scripts/dflash2_pack.py",
    "server.py",
}

TEXT_SUFFIXES = {
    ".py", ".sh", ".cmd", ".ps1", ".html", ".css", ".js", ".md", ".txt",
    ".cpp", ".cu", ".hpp", ".cuh", ".h", ".json", "",
}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_pe_imports(exe_path: pathlib.Path) -> list:
    """Pure-Python PE64 import DLL table inspector (zero external tools required)."""
    data = exe_path.read_bytes()
    if data[:2] != b"MZ":
        raise RuntimeError(f"Not a valid PE binary: {exe_path}")
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe_off:pe_off + 4] != b"PE\x00\x00":
        raise RuntimeError(f"Missing PE header: {exe_path}")
    num_sec = struct.unpack_from("<H", data, pe_off + 6)[0]
    opt_sz = struct.unpack_from("<H", data, pe_off + 20)[0]
    opt_off = pe_off + 24
    magic = struct.unpack_from("<H", data, opt_off)[0]
    is_pe64 = (magic == 0x20B)
    dd_off = opt_off + (112 if is_pe64 else 96)
    imp_rva, imp_sz = struct.unpack_from("<II", data, dd_off + 8)
    if imp_rva == 0 or imp_sz == 0:
        return []
    sec_off = opt_off + opt_sz
    sections = []
    for i in range(num_sec):
        s = sec_off + i * 40
        vsize, vaddr, rsize, roff = struct.unpack_from("<IIII", data, s + 8)
        sections.append((vaddr, max(vsize, rsize), roff))

    def rva_to_off(rva: int):
        for va, span, roff in sections:
            if va <= rva < va + span:
                return roff + (rva - va)
        return None

    dlls = []
    cur = rva_to_off(imp_rva)
    if cur is None:
        return []
    while True:
        orig_thunk, ts, fwd, name_rva, first_thunk = struct.unpack_from("<IIIII", data, cur)
        if orig_thunk == 0 and name_rva == 0 and first_thunk == 0:
            break
        noff = rva_to_off(name_rva)
        if noff is not None:
            end = data.find(b"\x00", noff)
            dlls.append(data[noff:end].decode("ascii", errors="replace"))
        cur += 20
    return dlls


def audit_text_bytes(rel_name: str, raw: bytes) -> None:
    for pat in FORBIDDEN_PATTERNS:
        if pat in raw:
            raise RuntimeError(f"LEAK GATE FAILED: forbidden pattern {pat!r} found in {rel_name}")


def find_tokenizer(cli_tok: str = "") -> pathlib.Path:
    cands = []
    if cli_tok:
        cands.append(pathlib.Path(cli_tok))
    env_tok = os.environ.get("QWEN4_TOKENIZER", "")
    if env_tok:
        cands.append(pathlib.Path(env_tok))
    cands.extend([
        ROOT_DIR / "models" / "tokenizer.json",
        ROOT_DIR / "tokenizer.json",
    ])
    for c in cands:
        if c.is_file():
            return c.resolve()
    raise RuntimeError(
        "tokenizer.json not found! Place it at ./models/tokenizer.json or pass --tokenizer <path>."
    )


def build_windows_zip(tag_ver: str, exe_path: pathlib.Path, tok_path: pathlib.Path) -> pathlib.Path:
    if not exe_path.is_file():
        raise RuntimeError(f"Windows fatbin executable missing: {exe_path}")

    dlls = parse_pe_imports(exe_path)
    print(f"[package] PE imports ({exe_path.name}): {', '.join(dlls)}")
    bad_dlls = [d for d in dlls if any(k in d.lower() for k in ("cudart", "cublas", "vcruntime", "msvcp", "ucrtbase"))]
    if bad_dlls:
        raise RuntimeError(f"PE ZERO-DEP GATE FAILED: unexpected dynamic DLLs {bad_dlls}")

    prefix = f"qwen4-omni-{tag_ver}-windows-x64"
    out_zip = DIST_DIR / f"{prefix}.zip"
    files = [
        (exe_path, "qwen4-omni-fat.exe", False),
        (ROOT_DIR / "Start-Qwen4.cmd", "Start-Qwen4.cmd", True),
        (ROOT_DIR / "server.py", "server.py", True),
        (ROOT_DIR / "web" / "console.html", "web/console.html", True),
        (tok_path, "models/tokenizer.json", False),
        (ROOT_DIR / "qwen4_v10.imat", "qwen4_v10.imat", False),
        (ROOT_DIR / "scripts" / "dflash2_pack.py", "scripts/dflash2_pack.py", True),
        (ROOT_DIR / "requirements.txt", "requirements.txt", True),
        (ROOT_DIR / "README.md", "README.md", True),
        (ROOT_DIR / "LICENSE", "LICENSE", True),
    ]

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, rel, is_text in files:
            if not src.is_file():
                raise RuntimeError(f"Missing required Windows release asset: {src}")
            raw = src.read_bytes()
            if is_text:
                audit_text_bytes(rel, raw)
                if rel.endswith(".cmd"):
                    raw = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            arcname = f"{prefix}/{rel}"
            zi = zipfile.ZipInfo(arcname, date_time=time.localtime(src.stat().st_mtime)[:6])
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o755 if rel.endswith((".exe", ".cmd")) else 0o644) << 16
            zf.writestr(zi, raw)

    # Verify ZIP integrity
    with zipfile.ZipFile(out_zip, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP integrity check failed on member: {bad}")
    print(f"[package] OK Windows ZIP : {out_zip} ({out_zip.stat().st_size / (1024**2):.2f} MiB)")
    return out_zip


def build_linux_tarball(tag_ver: str, tok_path: pathlib.Path) -> pathlib.Path:
    prefix = f"qwen4-omni-{tag_ver}-linux-src"
    out_tar = DIST_DIR / f"{prefix}.tar.gz"
    files = []

    src_dir = ROOT_DIR / "src"
    for p in sorted(src_dir.iterdir(), key=lambda x: x.name.lower()):
        if p.is_file() and p.suffix.lower() in (".cpp", ".cu", ".hpp", ".cuh", ".h"):
            files.append((p, f"src/{p.name}", True))

    static_files = [
        (ROOT_DIR / "Makefile", "Makefile", True),
        (ROOT_DIR / "scripts" / "build_linux.sh", "scripts/build_linux.sh", True),
        (ROOT_DIR / "scripts" / "dflash2_pack.py", "scripts/dflash2_pack.py", True),
        (ROOT_DIR / "start.sh", "start.sh", True),
        (ROOT_DIR / "start_a100.sh", "start_a100.sh", True),
        (ROOT_DIR / "server.py", "server.py", True),
        (ROOT_DIR / "web" / "console.html", "web/console.html", True),
        (tok_path, "models/tokenizer.json", False),
        (ROOT_DIR / "qwen4_v10.imat", "qwen4_v10.imat", False),
        (ROOT_DIR / "requirements.txt", "requirements.txt", True),
        (ROOT_DIR / "README.md", "README.md", True),
        (ROOT_DIR / "LICENSE", "LICENSE", True),
    ]
    files.extend(static_files)

    with tarfile.open(out_tar, "w:gz", compresslevel=6) as tf:
        for src, rel, is_text in files:
            if not src.is_file():
                raise RuntimeError(f"Missing required Linux release asset: {src}")
            raw = src.read_bytes()
            if is_text:
                raw = raw.replace(b"\r\n", b"\n")
                audit_text_bytes(rel, raw)
                if b"\r\n" in raw:
                    raise RuntimeError(f"CRLF GATE FAILED in {rel}")
            ti = tarfile.TarInfo(name=f"{prefix}/{rel}")
            ti.size = len(raw)
            ti.mtime = int(src.stat().st_mtime)
            ti.mode = 0o755 if rel in LINUX_EXEC_RELS else 0o644
            tf.addfile(ti, io.BytesIO(raw))

    # Verify TAR integrity, LF endings, and executable bits
    with tarfile.open(out_tar, "r:gz") as tf:
        names = set()
        for m in tf.getmembers():
            rel = m.name[len(prefix) + 1:]
            names.add(rel)
            if rel in LINUX_EXEC_RELS and (m.mode & 0o111) == 0:
                raise RuntimeError(f"PERM GATE FAILED: {rel} missing +x bit ({oct(m.mode)})")
            if rel.endswith((".sh", ".py")) or rel == "Makefile":
                data = tf.extractfile(m).read()
                if b"\r\n" in data:
                    raise RuntimeError(f"CRLF GATE FAILED after tar read: {rel}")
        for req in ("start.sh", "scripts/build_linux.sh", "Makefile", "server.py", "models/tokenizer.json"):
            if req not in names:
                raise RuntimeError(f"TAR MISSING REQUIRED MEMBER: {req}")

    print(f"[package] OK Linux TAR.GZ: {out_tar} ({out_tar.stat().st_size / (1024**2):.2f} MiB)")
    return out_tar


def main():
    ap = argparse.ArgumentParser(description="Package Qwen4-35B-A3B V20 Omni-Silicon public release archives")
    ap.add_argument("--version", default="v20", help="Archive version label (default: v20)")
    ap.add_argument("--win-exe", default=str(ROOT_DIR / "qwen4-omni-fat.exe"), help="Path to Windows 4-arch fatbin .exe")
    ap.add_argument("--tokenizer", default="", help="Path to tokenizer.json")
    ap.add_argument("--linux-only", action="store_true", help="Only build Linux source tarball")
    args = ap.parse_args()

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    tok_path = find_tokenizer(args.tokenizer)
    print(f"[package] Using tokenizer: {tok_path} ({tok_path.stat().st_size / (1024**2):.2f} MiB)")

    outputs = []
    if not args.linux_only:
        outputs.append(build_windows_zip(args.version, pathlib.Path(args.win_exe), tok_path))
    outputs.append(build_linux_tarball(args.version, tok_path))

    sums_path = DIST_DIR / "SHA256SUMS.txt"
    lines = [f"{sha256_file(p)}  {p.name}" for p in outputs]
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"[package] Wrote {sums_path}:")
    for ln in lines:
        print(f"  {ln}")
    print("[package] ALL RELEASE GATES PASSED (0 leaks, 0 CRLF, 0 extra DLLs, integrity OK)!")


if __name__ == "__main__":
    main()
