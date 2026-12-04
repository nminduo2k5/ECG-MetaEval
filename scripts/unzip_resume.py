"""Extract a ZIP into a folder, resuming an interrupted extraction, then check SHA256SUMS.txt (stdlib only).

    python scripts/unzip_resume.py ARCHIVE.zip DEST_DIR [--workers 8]

Only members that are missing or have the wrong size are written, so a re-run after a kill is quick (`unzip -n`
re-opens every existing file, which takes ~10 min for PTB-XL's 87k files on Windows). Writing and hashing use
several threads: on Windows the cost is per file (antivirus), not per byte. If the archive holds a
SHA256SUMS.txt, every listed file is hashed; mismatches are extracted again and re-checked. Success writes
<top folder>/.sha256_ok. Exit code 1 if anything still fails."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

_local = threading.local()


def _zf(path: str) -> zipfile.ZipFile:
    z = getattr(_local, "zf", None)
    if z is None:  # one handle per thread: ZipFile reads are not thread-safe
        z = _local.zf = zipfile.ZipFile(path)
    return z


def _extract(archive: str, dest: str, name: str) -> None:
    out = os.path.join(dest, *name.split("/"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with _zf(archive).open(name) as src, open(out, "wb") as dst:
        while True:
            b = src.read(1 << 20)
            if not b:
                break
            dst.write(b)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _run(fn, items, workers: int, label: str) -> list:
    out, t0, last, n = [], time.time(), 0.0, len(items)
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(fn, items), 1):
            out.append(r)
            now = time.time()
            if now - last > 15 or i == n:
                rate = i / max(now - t0, 1e-6)
                print(f"  {label}: {i}/{n}  {rate:.0f} tệp/giây  còn ~{(n - i) / max(rate, 1) / 60:.1f} phút", flush=True)
                last = now
    return out


def main() -> None:
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    ap = argparse.ArgumentParser()
    ap.add_argument("archive")
    ap.add_argument("dest")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    with zipfile.ZipFile(a.archive) as z:
        members = [i for i in z.infolist() if not i.is_dir()]
    todo = []
    for i in members:
        p = os.path.join(a.dest, *i.filename.split("/"))
        if not (os.path.isfile(p) and os.path.getsize(p) == i.file_size):
            todo.append(i.filename)
    print(f"{os.path.basename(a.archive)}: {len(members)} tệp, đã có {len(members) - len(todo)}, cần giải nén {len(todo)}")
    if todo:
        _run(lambda n: _extract(a.archive, a.dest, n), todo, a.workers, "giải nén")

    sums = [i.filename for i in members if i.filename.rsplit("/", 1)[-1] == "SHA256SUMS.txt"]
    if not sums:
        print("không có SHA256SUMS.txt trong ZIP: bỏ qua bước kiểm")
        return
    rel = sums[0]
    top = os.path.join(a.dest, *rel.split("/")[:-1])
    prefix = rel[: -len("SHA256SUMS.txt")]
    expected = {}
    for line in open(os.path.join(top, "SHA256SUMS.txt"), encoding="utf-8"):
        line = line.strip()
        if line:
            digest, name = line.split(None, 1)
            expected[name.lstrip("*")] = digest.lower()

    def check(name: str) -> tuple[str, bool]:
        p = os.path.join(top, *name.split("/"))
        return name, os.path.isfile(p) and _sha256(p) == expected[name]

    names = sorted(expected)
    bad = [n for n, ok in _run(check, names, a.workers, "kiểm SHA256") if not ok]
    if bad:
        print(f"giải nén lại {len(bad)} tệp sai SHA256: {bad[:5]}")
        _run(lambda n: _extract(a.archive, a.dest, prefix + n), bad, a.workers, "giải nén lại")
        bad = [n for n, ok in _run(check, bad, a.workers, "kiểm lại") if not ok]
    if bad:
        raise SystemExit(f"[LỖI] {len(bad)} tệp vẫn sai SHA256: {bad[:10]}")
    open(os.path.join(top, ".sha256_ok"), "w").close()
    print(f"OK SHA256: {len(names)} tệp khớp")


if __name__ == "__main__":
    main()
