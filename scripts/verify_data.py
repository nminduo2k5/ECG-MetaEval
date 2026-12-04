"""Full integrity check of the downloaded data against PhysioNet's OFFICIAL checksum files (stdlib only).

    python scripts/verify_data.py                 # all three datasets (~45 min on Windows: hashes ~456k files)
    python scripts/verify_data.py --only ptb-xl

For PTB-XL and PTB-XL+: downloads SHA256SUMS.txt from physionet.org, checks that the local copy (from the ZIP) is
identical, re-hashes EVERY listed file, and lists files on disk that the checksum file does not know.
For MIMIC-IV-ECG: the official SHA256SUMS.txt is 176 MB (it covers 90 GB of waveforms), so the two lines for the
CSV files kept in data/mimic-iv-ecg/SHA256SUMS.txt (cut from the official file by 01_download_data.sh) are used.
Writes outputs/tables/data_integrity.csv. Exit code 1 if anything fails."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("ECGMETA_DATA_ROOT", ROOT / "data"))
SETS = {
    "ptb-xl": ("physionet.org/files/ptb-xl/1.0.3", "https://physionet.org/files/ptb-xl/1.0.3/SHA256SUMS.txt"),
    "ptb-xl-plus": ("physionet.org/files/ptb-xl-plus/1.0.1", "https://physionet.org/files/ptb-xl-plus/1.0.1/SHA256SUMS.txt"),
    "mimic-iv-ecg": ("mimic-iv-ecg", None),
}
LOCAL_ONLY = {"SHA256SUMS.txt", ".sha256_ok"}   # files on disk that the checksum file never lists


def parse(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            out[name.strip().lstrip("*")] = digest.lower()
    return out


def official(url: str) -> str:
    for k in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ecgmeta-verify/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read().decode("utf-8")
        except Exception as e:  # PhysioNet answers 502 now and then
            if k == 5:
                raise
            print(f"  thử lại tải tổng kiểm: {e}", flush=True)
            time.sleep(2 ** k)
    return ""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_set(key: str, workers: int) -> dict:
    rel, url = SETS[key]
    root = DATA / rel
    print(f"\n== {key}: {root}", flush=True)
    local_sums = root / "SHA256SUMS.txt"
    if url:
        ref = parse(official(url))
        same = local_sums.exists() and parse(local_sums.read_text(encoding="utf-8")) == ref
        print(f"  SHA256SUMS.txt chính thức (physionet.org): {len(ref)} tệp; bản trên ổ giống hệt: {same}", flush=True)
    else:
        ref = parse(local_sums.read_text(encoding="utf-8"))
        same = None
        print(f"  dùng {len(ref)} dòng tổng kiểm đã cắt từ tệp chính thức", flush=True)
    names = sorted(ref)
    t0, last, done = time.time(), 0.0, 0
    bad, missing = [], []

    def one(n: str) -> tuple[str, str | None]:
        p = root / n
        return n, (sha256(p) if p.is_file() else None)

    with ThreadPoolExecutor(workers) as ex:
        for n, d in ex.map(one, names):
            done += 1
            if d is None:
                missing.append(n)
            elif d != ref[n]:
                bad.append(n)
            now = time.time()
            if now - last > 30 or done == len(names):
                rate = done / max(now - t0, 1e-6)
                print(f"  băm: {done}/{len(names)}  {rate:.0f} tệp/giây  còn ~{(len(names) - done) / max(rate, 1) / 60:.1f} phút",
                      flush=True)
                last = now
    extra = []
    if url:
        known = set(ref) | LOCAL_ONLY
        for dp, _, fs in os.walk(root):
            for f in fs:
                r = Path(dp, f).relative_to(root).as_posix()
                if r not in known:
                    extra.append(r)
    ok = not bad and not missing and same is not False
    print(f"  KẾT QUẢ {key}: {'OK' if ok else 'LỖI'} | khớp {len(names) - len(bad) - len(missing)}/{len(names)}, "
          f"sai {len(bad)} {bad[:5]}, thiếu {len(missing)} {missing[:5]}, tệp lạ {len(extra)} {extra[:5]}", flush=True)
    return {"dataset": key, "files_listed": len(names), "ok_hash": len(names) - len(bad) - len(missing),
            "wrong_hash": len(bad), "missing": len(missing), "extra_on_disk": len(extra),
            "local_sums_equal_official": same, "result": "OK" if ok else "FAIL",
            "checked_at": time.strftime("%Y-%m-%d %H:%M:%S")}


def main() -> None:
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(SETS), default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    rows = [check_set(k, a.workers) for k in SETS if a.only in (None, k)]
    out = ROOT / "outputs" / "tables" / "data_integrity.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0])
    with open(out, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) for c in cols) + "\n")
    print(f"\nĐã ghi {out}")
    if any(r["result"] != "OK" for r in rows):
        raise SystemExit("[LỖI] dữ liệu chưa chuẩn: xem các dòng KẾT QUẢ ở trên")
    print("TẤT CẢ OK: mọi tệp khớp tổng kiểm chính thức của PhysioNet")


if __name__ == "__main__":
    main()
