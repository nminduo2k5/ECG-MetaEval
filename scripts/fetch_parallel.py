"""Download one large file with several HTTP range requests in parallel (stdlib only).

    python scripts/fetch_parallel.py URL OUTFILE [--workers 8] [--chunk-mb 16]

Why: PhysioNet's ZIPs are served from S3, where one connection gets ~200 KB/s on some networks but
8 connections together get ~2 MB/s. Resumable: finished chunks are listed in OUTFILE.chunks.json, so
running the same command again only fetches what is missing. Falls back to one stream when the server
does not accept ranges."""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

UA = {"User-Agent": "ecgmeta-downloader/1.0"}


def resolve(url: str) -> tuple[str, int, bool]:
    """Final URL after redirects, size in bytes, whether byte ranges are accepted."""
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        final = r.geturl()
        size = int(r.headers.get("Content-Length") or 0)
        ranges = (r.headers.get("Accept-Ranges") or "").lower() == "bytes"
    return final, size, ranges and size > 0


def fetch_range(url: str, out: str, start: int, end: int, tries: int = 8) -> int:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} != {end - start + 1}")
            with open(out, "r+b") as f:
                f.seek(start)
                f.write(data)
            return len(data)
        except Exception as e:  # network hiccup: back off and retry this chunk only
            if k == tries - 1:
                raise
            time.sleep(min(60, 2 ** k))
            print(f"  thử lại khúc {start}-{end}: {e}", file=sys.stderr)
    return 0


def main() -> None:
    for s in (sys.stdout, sys.stderr):   # Windows consoles/logs default to cp1252: Vietnamese text would crash
        s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk-mb", type=int, default=16)
    a = ap.parse_args()

    url, size, ranges = resolve(a.url)
    state = a.out + ".chunks.json"
    if not ranges:
        print("máy chủ không nhận tải theo khúc: tải một luồng")
        urllib.request.urlretrieve(url, a.out)
        return
    if os.path.exists(a.out) and not os.path.exists(state) and os.path.getsize(a.out) == size:
        print(f"đã có {a.out} ({size} byte), bỏ qua")
        return

    chunk = a.chunk_mb * 1024 * 1024
    spans = [(s, min(s + chunk, size) - 1) for s in range(0, size, chunk)]
    done: set[int] = set()
    if os.path.exists(state) and os.path.exists(a.out) and os.path.getsize(a.out) == size:
        done = set(json.load(open(state, encoding="utf-8")).get("done", []))
    else:  # fresh start (also replaces a partial single-stream download)
        done = set()
        with open(state, "w", encoding="utf-8") as f:   # state first: an interrupted run is never taken as complete
            json.dump({"url": url, "size": size, "chunk": chunk, "done": []}, f)
        with open(a.out, "wb") as f:
            f.truncate(size)
    todo = [s for s in spans if s[0] not in done]
    lock = threading.Lock()
    got = sum(e - s + 1 for s, e in spans if s in done)
    t0, last = time.time(), 0.0
    print(f"{os.path.basename(a.out)}: {size / 1e6:.0f} MB, {len(spans)} khúc, còn {len(todo)}, {a.workers} luồng")

    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch_range, url, a.out, s, e): (s, e) for s, e in todo}
        new = 0
        for fu in as_completed(futs):
            s, e = futs[fu]
            n = fu.result()  # raises after all retries failed: state keeps what is done
            with lock:
                done.add(s)
                got += n
                new += n
                with open(state, "w", encoding="utf-8") as f:
                    json.dump({"url": url, "size": size, "chunk": chunk, "done": sorted(done)}, f)
            now = time.time()
            if now - last > 10 or len(done) == len(spans):
                rate = new / max(now - t0, 1e-6)
                eta = (size - got) / max(rate, 1)
                print(f"  {got / 1e6:7.0f}/{size / 1e6:.0f} MB  {rate / 1e6:.2f} MB/s  còn ~{eta / 60:.0f} phút", flush=True)
                last = now

    if os.path.getsize(a.out) != size or len(done) != len(spans):
        raise SystemExit("[LỖI] tải chưa đủ; chạy lại lệnh để tải tiếp")
    os.remove(state)
    print(f"xong {a.out}")


if __name__ == "__main__":
    main()
