"""Đưa output của một phiên Colab/Kaggle về repo ở nhà (H:), không bao giờ xóa hay ghi đè. Mặc định CHỈ IN báo cáo.

    python scripts/sync_home.py --incoming H:/ecg_metaval_transfer/incoming/kaggle_rewrite_v3          # dry-run
    python scripts/sync_home.py --incoming H:/ecg_metaval_transfer/incoming/kaggle_rewrite_v3 --apply  # chép thật
    python scripts/sync_home.py --supersede ecgerr/rewrites/20261209T101500Z_kaggle-....jsonl --reason "..."

<incoming> là thư mục tải về (Kaggle: `kaggle kernels output`; Colab: bản ráp lại từ Drive bằng
`python -m ecgmeta.stages state assemble`). Có thư mục con state/ thì dùng nó làm gốc; state/<rel> ứng với <rel> của repo.

Kiểm tra theo phiên (outputs/sessions/<phiên>.json) — trượt thì TỪ CHỐI mọi file của phiên đó (mã 3):
  * commit của phiên là tổ tiên của HEAD ở nhà, working tree của phiên sạch, không đặt ECGMETA_UNSAFE_SKIP_GUARD
  * output chạm ECG held-out (stage cần rules-frozen, hoặc pair_key thuộc split heldout của outputs/pairs.parquet):
    commit của phiên phải đi sau rules-frozen và file đóng băng không đổi (guard.assert_heldout_allowed(commit=...));
    ECGJudge / judge đơn trên held-out: thêm guard.assert_judge_frozen(commit=...)
Kiểm tra theo file / thư mục biến thể — trượt thì file vào outputs/quarantine/<phiên>/<rel> (mã 2):
  * MIXED NUMERICS: một thư mục biến thể outputs/raw/<metric>/<backbone>/run<k> chỉ được có MỘT lớp số học
    (runtime.numerics trong config_*.json, cộng cả bản ở nhà); lớp phải đúng configs/models.yaml (dtype, họ GPU của E5,
    phiên bản vLLM) hoặc là sai lệch đã đăng ký có dòng RULES.md §16
  * mỗi dòng log lời gọi (_calls) có ns và server_id, server có manifest, ns khớp lớp số học của biến thể
  * file bench (outputs/bench) chứa pair_key held-out; file chứa thứ trông như HF token
  * file đã ghi trong sổ thay thế ecgerr/rewrites/_superseded.jsonl (theo sha256): bỏ qua, không chép lại
Quy tắc chép: đích chưa có -> chép (qua file tạm); trùng sha256 -> bỏ qua; bản ở nhà là tiền tố của bản mới (jsonl/csv/log
ghi tiếp) -> thay bằng bản dài hơn; bản mới là tiền tố của bản ở nhà -> bỏ qua; khác kiểu khác -> giữ bản ở nhà, bản mới
vào quarantine (CONFLICT). outputs/runs/<phiên>.csv: chép, và nối các dòng chưa có vào outputs/runs.csv.
Không chép (machine-local): index.csv / manifest.csv / wfdb/ của outputs/generation/inputs (đường dẫn của máy GPU).
Một biến thể (trừ ECGJudge / judge đơn: các lượt chỉnh A8) chỉ được có MỘT config_<hash>.json: nhiều hơn -> quarantine
(SEVERAL CONFIGS), vì load_scores chỉ giữ cấu hình mới nhất.
Báo cáo: màn hình + outputs/sync_reports/<UTC>.json. Mã thoát: 0 sạch, 2 có conflict/quarantine, 3 phiên bị từ chối.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

from _common import header

from ecgmeta import guard as G
from ecgmeta import stages as S
from ecgmeta.config import PATHS, REPO_ROOT, models

HOME = REPO_ROOT
LEDGER_REL = "ecgerr/rewrites/_superseded.jsonl"
SKIP_PARTS = {".persist", ".conflicts"}
JUDGE_METRICS = {"ecgjudge", "single_same_info", "single_with_tool", "single_same_budget"}
_PK = re.compile(rb'"(?:pair_key|key)":\s*"([0-9a-f]{20})')
_NS = re.compile(rb'"ns":\s*(null|"[^"]*")')
_SRV = re.compile(rb'"server_id":\s*(null|"[^"]*")')
_SECRET = re.compile(rb"hf_[A-Za-z0-9]{30,}")
# files that only make sense on the machine that wrote them (absolute paths, staged copies of PTB-XL records):
# the generators' input index is rebuilt wherever the inputs are rendered (gpu_queue_B.sh render_inputs)
MACHINE_LOCAL = re.compile(r"^outputs/generation/inputs/"
                           r"(manifest\.csv|[^/]+/(index\.csv|wfdb/.*|stage/.*|render_.*\.log))$")
APPEND = S.APPEND_SUFFIXES


def local_path(rel: str) -> Path:
    """Home path of a repo-relative path (PATHS for outputs/, ecgerr/, checkpoints/)."""
    for prefix, key in (("outputs/", "outputs_dir"), ("ecgerr/", "ecgerr_dir"), ("checkpoints/", "checkpoints_dir")):
        if rel.startswith(prefix):
            return Path(getattr(PATHS, key)) / rel[len(prefix):]
    return HOME / rel


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_bytes(p: Path) -> bytes:
    data = p.read_bytes()
    return gzip.decompress(data) if p.suffix == ".gz" else data


# ---------------------------------------------------------------- incoming inventory
def incoming_root(incoming: Path) -> Path:
    return incoming / "state" if (incoming / "state").is_dir() else incoming


def inventory(root: Path) -> list[str]:
    out = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.endswith(".tmp"):
            continue
        rel = p.relative_to(root).as_posix()
        if SKIP_PARTS & set(rel.split("/")) or rel == LEDGER_REL:
            continue
        out.append(rel)
    return out


def load_sessions(root: Path) -> dict[str, dict]:
    out = {}
    d = root / "outputs" / "sessions"
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        if p.name.endswith(".end.json"):
            continue
        try:
            man = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if man.get("session_id"):
            out[man["session_id"]] = man
    return out


def load_servers(root: Path) -> dict[str, dict]:
    out = {}
    for d in (root / "outputs" / "servers", PATHS.outputs_dir / "servers"):
        for p in sorted(d.glob("srv-*.json")) if d.exists() else []:
            if p.name.endswith(".final.json"):
                continue
            try:
                man = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            out.setdefault(man.get("server_id") or p.stem, man)
    return out


def session_of(rel: str, sessions: dict, servers: dict) -> str | None:
    name = rel.rsplit("/", 1)[-1]
    for sid in sorted(sessions, key=len, reverse=True):
        if sid in name:
            return sid
    m = re.search(r"srv-[0-9TZ]+-[0-9a-f]+", name)
    if m and m.group(0) in servers:
        return servers[m.group(0)].get("session_id")
    return None


# ---------------------------------------------------------------- provenance per session
def heldout_keys() -> set[str] | None:
    p = PATHS.outputs_dir / "pairs.parquet"
    if not p.exists():
        return None
    import pandas as pd

    df = pd.read_parquet(p, columns=["pair_key", "split"])
    return set(df.loc[df["split"].astype(str) == "heldout", "pair_key"])


def file_pair_keys(data: bytes) -> set[str]:
    return {m.decode() for m in _PK.findall(data)}


def metric_of(rel: str) -> str | None:
    parts = rel.split("/")
    return parts[2] if len(parts) > 3 and parts[:2] == ["outputs", "raw"] else None


def check_session(man: dict, touches_heldout: bool, touches_judge_heldout: bool) -> list[str]:
    """Reasons to refuse every file of a session (empty = accepted)."""
    bad = []
    commit = str(man.get("commit") or "")
    env = man.get("env") or {}
    if env.get("ECGMETA_UNSAFE_SKIP_GUARD"):
        bad.append("ECGMETA_UNSAFE_SKIP_GUARD was set in the session")
    if man.get("dirty"):
        bad.append("session ran on a dirty working tree")
    if not commit or not G.is_ancestor(commit, "HEAD"):
        bad.append(f"session commit {commit[:12] or '?'} is not an ancestor of HEAD at home (fetch the bundle / "
                   "merge first)")
        return bad
    stage = S.STAGES.get(str(man.get("stage") or ""))
    needs = set(stage.needs_tags) if stage else set()
    try:
        if touches_heldout or S.RULES_TAG in needs:
            G.assert_heldout_allowed(["heldout"], what=f"session {man.get('session_id')}", commit=commit)
        if touches_judge_heldout or S.JUDGE_TAG in needs:
            G.assert_judge_frozen(commit=commit)
    except G.GoldenRuleViolation as e:
        bad.append(f"golden rule: {e}")
    return bad


# ---------------------------------------------------------------- numerics per variant
def variant_dir(rel: str) -> str | None:
    """outputs/raw/<metric>/<backbone>/run<k> (or outputs/raw/<metric>/<variant>) of a raw file."""
    parts = rel.split("/")
    if parts[:2] != ["outputs", "raw"] or len(parts) < 4:
        return None
    for i in range(3, len(parts)):
        if re.fullmatch(r"run\d+", parts[i]):
            return "/".join(parts[:i + 1])
    return "/".join(parts[:4]) if len(parts) > 4 else "/".join(parts[:3])


def _config_runtime(p: Path) -> tuple[str | None, str | None]:
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, None
    return (cfg.get("runtime") or {}).get("numerics"), cfg.get("backbone")


def numerics_allowed(numerics: str, backbone: str | None, rules_text: str, mcfg: dict | None = None) -> str | None:
    """None when `numerics` is a canonical class of judges.<backbone> (configs/models.yaml) or a registered
    deviation with a RULES.md §16 row; otherwise the reason."""
    mcfg = mcfg or models()
    try:
        dtype, quant, vllm, family = numerics.split("/")
    except ValueError:
        return f"malformed numerics {numerics!r}"
    pol = mcfg.get("runtime") or {}
    spec = (mcfg.get("judges") or {}).get(backbone or "", {})
    if not spec:
        return None if backbone is None else f"unknown backbone {backbone}"
    versions = [str(v) for v in (spec.get("vllm_versions") or [pol.get("vllm_version")]) if v]
    versions += [str(pol["vllm_fallback"])] if pol.get("vllm_fallback") else []
    families = [pol.get("e5_gpu_family", "a100"), *(pol.get("e5_gpu_family_alternatives") or [])]
    if dtype == spec.get("dtype") and vllm.removeprefix("vllm") in versions and family in families:
        return None
    for did, dev in (pol.get("deviations") or {}).items():
        if dev.get("model") == f"judges.{backbone}" and dtype == dev.get("dtype") \
                and family in (dev.get("gpu_families") or []):
            if did in G.rules_section(rules_text, 16):
                return None
            return f"deviation {did} has no row in RULES.md §16"
    return f"numerics {numerics} is not canonical for judges.{backbone}"


def check_variants(root: Path, rels: list[str], rules_text: str) -> dict[str, str]:
    """variant dir -> reason to quarantine it (MIXED NUMERICS / non-canonical / several configs)."""
    by_var: dict[str, list[str]] = defaultdict(list)
    for r in rels:
        v = variant_dir(r)
        if v:
            by_var[v].append(r)
    bad = {}
    for v, files in by_var.items():
        classes: dict[str, str] = {}
        backbone = None
        for r in files:
            if r.rsplit("/", 1)[-1].startswith("config_") and r.endswith(".json"):
                num, bb = _config_runtime(root / r)
                backbone = backbone or bb
                if num:
                    classes[num] = "incoming"
        loc = local_path(v)
        for p in sorted(loc.glob("config_*.json")) if loc.exists() else []:
            num, bb = _config_runtime(p)
            backbone = backbone or bb
            if num:
                classes.setdefault(num, "home")
        if len(classes) > 1:
            bad[v] = f"MIXED NUMERICS {classes}"
            continue
        for num in classes:
            why = numerics_allowed(num, backbone, rules_text)
            if why:
                bad[v] = why
        if v in bad:
            continue
        # one configuration per variant: load_scores('latest') keeps only the newest config_hash, so shards scored
        # under another configuration (a resumed session on a commit with other scoring code, another library
        # version) would silently drop out. ECGJudge / single judges are exempt: the dev tuning rounds (A8) share
        # their variant directory by design.
        if metric_of(v + "/x") not in JUDGE_METRICS:
            hashes = {r.rsplit("/", 1)[-1] for r in files if r.rsplit("/", 1)[-1].startswith("config_")
                      and r.endswith(".json")}
            hashes |= {p.name for p in loc.glob("config_*.json")} if loc.exists() else set()
            if len(hashes) > 1:
                bad[v] = (f"SEVERAL CONFIGS {sorted(hashes)}: load_scores keeps only the newest one; rerun the "
                          "older shards under one configuration or record the change before syncing")
    return bad


def variant_numerics(root: Path, v: str) -> set[str]:
    cfgs = sorted((root / v).glob("config_*.json"))
    if local_path(v).exists():
        cfgs += sorted(local_path(v).glob("config_*.json"))
    return {n for p in cfgs if (n := _config_runtime(p)[0])}


def check_calls(data: bytes, servers: dict, numerics: str | None) -> str | None:
    """A _calls log: every row has ns and server_id, the server has a manifest, ns matches the variant class."""
    lines = [ln for ln in data.splitlines() if ln.strip()]
    for ln in lines:
        ns, srv = _NS.search(ln), _SRV.search(ln)
        if not ns or ns.group(1) == b"null" or not srv or srv.group(1) == b"null":
            return "call row without ns / server_id"
        sid = srv.group(1).decode().strip('"')
        if sid not in servers:
            return f"server {sid} has no manifest"
        if numerics and not ns.group(1).decode().strip('"').endswith(numerics.replace("/", "_")):
            return f"call ns {ns.group(1).decode()} does not match the variant numerics {numerics}"
    return None


# ---------------------------------------------------------------- per-file decision
def decide(src: Path, dst: Path, rel: str) -> str:
    """identical | new | extended | local-newer | conflict"""
    if not dst.exists():
        if src.suffix == ".gz" and Path(str(dst)[:-3]).exists():
            return "identical" if read_bytes(src) == Path(str(dst)[:-3]).read_bytes() else "conflict"
        return "new"
    a, b = src.read_bytes(), dst.read_bytes()
    if a == b:
        return "identical"
    if rel.endswith(APPEND) and a.startswith(b):
        return "extended"
    if rel.endswith(APPEND) and b.startswith(a):
        return "local-newer"
    return "conflict"


def ledger_shas() -> set[str]:
    p = local_path(LEDGER_REL)
    if not p.exists():
        return set()
    out = set()
    for ln in p.read_text(encoding="utf-8").splitlines():
        try:
            out.add(json.loads(ln)["sha256"])
        except (json.JSONDecodeError, KeyError):
            continue
    return out


def supersede(rel: str, reason: str) -> Path:
    """Append a file's sha256 to the supersession ledger (the file itself is never moved or deleted)."""
    p = local_path(rel)
    if not p.is_file():
        raise SystemExit(f"không có {p}")
    led = local_path(LEDGER_REL)
    led.parent.mkdir(parents=True, exist_ok=True)
    row = {"sha256": sha256(p.read_bytes()), "rel": rel, "reason": reason,
           "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    with open(led, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return led


def _atomic_copy(data: bytes, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".synctmp")
    tmp.write_bytes(data)
    os.replace(tmp, dst)


def merge_runs(src: Path, runs_csv: Path) -> int:
    """Append the rows of a session runs csv that outputs/runs.csv lacks (compared as full value tuples)."""
    with open(src, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return 0
    from ecgmeta.io_utils import RUNS_COLUMNS

    if runs_csv.exists() and runs_csv.stat().st_size:
        with open(runs_csv, newline="", encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            columns = list(rd.fieldnames or RUNS_COLUMNS)
            have = {tuple(r.get(c, "") for c in columns) for r in rd}
        new_file = False
    else:
        columns, have, new_file = list(RUNS_COLUMNS), set(), True
    add = []
    for r in rows:
        extra = {k: v for k, v in r.items() if k not in columns and v}
        row = {c: r.get(c, "") or "" for c in columns}
        if extra and "notes" in row:
            row["notes"] = (row["notes"] + " " + json.dumps(extra, ensure_ascii=False)).strip()
        t = tuple(row[c] for c in columns)
        if t not in have:
            have.add(t)
            add.append(row)
    runs_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(runs_csv, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        if new_file:
            w.writeheader()
        w.writerows(add)
    return len(add)


# ---------------------------------------------------------------- driver
def plan_sync(incoming: Path) -> dict:
    root = incoming_root(incoming)
    rels = inventory(root)
    sessions = load_sessions(root)
    servers = load_servers(root)
    rules_p = HOME / "RULES.md"
    rules_text = rules_p.read_text(encoding="utf-8") if rules_p.exists() else ""
    ho = heldout_keys()
    superseded = ledger_shas()
    owner = {r: session_of(r, sessions, servers) for r in rels}

    # which sessions touch held-out data (by their files)
    touch_ho: dict[str, bool] = defaultdict(bool)
    touch_jh: dict[str, bool] = defaultdict(bool)
    file_ho: dict[str, bool] = {}
    for r in rels:
        if not (r.startswith("outputs/raw/") or r.startswith("outputs/bench/")) or not r.endswith((".jsonl", ".gz")):
            continue
        keys = file_pair_keys(read_bytes(root / r))
        file_ho[r] = bool(ho and keys & ho)
        sid = owner[r]
        if sid and file_ho[r] and r.startswith("outputs/raw/"):
            touch_ho[sid] = True
            touch_jh[sid] = touch_jh[sid] or metric_of(r) in JUDGE_METRICS
    refused = {sid: why for sid, man in sessions.items()
               if (why := check_session(man, touch_ho[sid], touch_jh[sid]))}
    bad_var = check_variants(root, rels, rules_text)

    actions: list[dict] = []
    for r in rels:
        src, dst = root / r, local_path(r)
        sid = owner[r]
        act = {"rel": r, "session": sid}
        data = read_bytes(src)
        v = variant_dir(r)
        if MACHINE_LOCAL.match(r):
            act.update(action="machine-local", reason="paths of the GPU machine: not copied home")
        elif not sessions:
            act.update(action="refused", reason="incoming has no session manifest (outputs/sessions)")
        elif sid in refused:
            act.update(action="refused", reason="; ".join(refused[sid]))
        elif sid is None and refused:
            act.update(action="quarantine", reason="file of no identifiable session while a session is refused")
        elif _SECRET.search(data):
            act.update(action="quarantine", reason="contains something that looks like a Hugging Face token")
        elif sha256(src.read_bytes()) in superseded:
            act.update(action="superseded", reason=f"listed in {LEDGER_REL}")
        elif r.startswith("outputs/bench/") and file_ho.get(r):
            act.update(action="quarantine", reason="bench file holds held-out pair keys (bench is dev-only)")
        elif v and v in bad_var:
            act.update(action="quarantine", reason=bad_var[v])
        elif "/_calls/" in r and r.endswith((".jsonl", ".gz")) and v:
            nums = variant_numerics(root, v)
            why = check_calls(data, servers, next(iter(nums)) if len(nums) == 1 else None)
            act.update(action="quarantine", reason=why) if why else act.update(action=decide(src, dst, r))
        else:
            act.update(action=decide(src, dst, r))
        if act["action"] == "conflict":
            act["reason"] = "differs from the home copy (not an append): home copy kept"
        actions.append(act)
    return {"root": str(root), "sessions": {k: {"commit": v.get("commit"), "stage": v.get("stage")}
                                            for k, v in sessions.items()},
            "refused_sessions": refused, "bad_variants": bad_var, "actions": actions,
            "heldout_check": "pair_keys" if ho is not None else "stage tags only (no outputs/pairs.parquet)"}


def apply_plan(plan: dict) -> dict:
    root = Path(plan["root"])
    stats: dict[str, int] = defaultdict(int)
    for act in plan["actions"]:
        r, a = act["rel"], act["action"]
        src = root / r
        if a in ("new", "extended"):
            _atomic_copy(src.read_bytes(), local_path(r))     # a .jsonl.gz stays compressed (io reads it)
            if r.startswith("outputs/runs/") and r.endswith(".csv"):
                stats["runs_rows_added"] += merge_runs(src, PATHS.runs_csv)
        elif a in ("quarantine", "conflict"):
            _atomic_copy(src.read_bytes(), PATHS.outputs_dir / "quarantine" / (act["session"] or "_nosession") / r)
        stats[a] += 1
    return dict(stats)


def exit_code(plan: dict) -> int:
    acts = [a["action"] for a in plan["actions"]]
    if plan["refused_sessions"] or "refused" in acts:
        return 3
    if "quarantine" in acts or "conflict" in acts:
        return 2
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--incoming", type=Path)
    g.add_argument("--supersede", metavar="REL", help="ghi sha256 của một file vào sổ thay thế (không xóa file)")
    ap.add_argument("--reason", default="")
    ap.add_argument("--apply", action="store_true", help="chép thật (mặc định chỉ in báo cáo)")
    a = ap.parse_args()
    if a.supersede:
        if not a.reason:
            raise SystemExit("--supersede cần --reason")
        print(f"-> {supersede(a.supersede, a.reason)}")
        return 0
    if not a.incoming.exists():
        raise SystemExit(f"không có {a.incoming}" + (" (H: disconnected?)" if str(a.incoming)[:2].upper() == "H:"
                                                     else ""))
    plan = plan_sync(a.incoming)
    header(f"sync_home {'APPLY' if a.apply else 'DRY-RUN'}: {plan['root']}")
    print(f"phiên: {len(plan['sessions'])}; kiểm held-out bằng: {plan['heldout_check']}")
    for sid, why in plan["refused_sessions"].items():
        print(f"[TỪ CHỐI] phiên {sid}: {'; '.join(why)}")
    for v, why in plan["bad_variants"].items():
        print(f"[QUARANTINE] {v}: {why}")
    counts: dict[str, int] = defaultdict(int)
    for act in plan["actions"]:
        counts[act["action"]] += 1
        if act["action"] in ("conflict", "quarantine", "refused", "extended"):
            print(f"  {act['action']:11s} {act['rel']}" + (f"  ({act.get('reason')})" if act.get("reason") else ""))
    print("tổng: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    plan["applied"] = False
    if a.apply:
        plan["applied"] = True
        plan["apply_stats"] = apply_plan(plan)
        print(f"đã chép: {plan['apply_stats']}")
    rep_dir = PATHS.outputs_dir / "sync_reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep = rep_dir / f"{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}.json"
    rep.write_text(json.dumps(plan, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    code = exit_code(plan)
    print(f"-> {rep}  (mã {code}{'' if a.apply else '; chạy lại với --apply để chép'})")
    return code


if __name__ == "__main__":
    sys.exit(main())
