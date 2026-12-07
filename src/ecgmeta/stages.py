"""GPU stages on Colab / Kaggle (infra plan §3-4, §6) and persistence of a session's state.

One registry (`STAGES`) feeds every tool, so they never disagree:
* scripts/pack_for_gpu.py  -> which input files go into inputs_<stage>_<sha7>.tar.gz.bin
* scripts/preflight.py     -> which GPU profiles, git tags, inputs and models a stage needs
* scripts/run_stage.sh     -> which commands run (`python -m ecgmeta.stages commands <stage>`)
* scripts/sync_home.py     -> which tags an output synced home must descend from

State. Everything a stage writes lives under $ECGMETA_STATE (the repo paths in STATE_DIRS are symlinks into it;
`link_state`). A session pushes its state as immutable *parts* to a target that survives the machine: a Drive
folder on Colab, a private Hugging Face dataset repo on Kaggle (or any local folder). Output files are append-only
(raw jsonl, logs, runs csv), so a push sends only the bytes added since the last push:
    <rel>@@g<gen>@<start>-<end>        bytes [start, end) of file <rel>, generation <gen>
A file that is rewritten instead of appended (a checkpoint, a parquet, a json manifest written once) starts a new
generation with a part from byte 0. `assemble` rebuilds every file from the newest complete generation. Nothing is
ever deleted or overwritten on the target, and a growing GB-sized jsonl is never re-copied whole (Drive FUSE I/O).

CLI
    python -m ecgmeta.stages list
    python -m ecgmeta.stages show <stage>
    python -m ecgmeta.stages commands <stage>                  # shell lines for run_stage.sh
    python -m ecgmeta.stages inputs <stage> [--missing]        # repo-relative input files
    python -m ecgmeta.stages link-state --state DIR [--stage S]
    python -m ecgmeta.stages state push --state DIR --target T [--every S] [--until-file F]
    python -m ecgmeta.stages state pull --state DIR --target T
    python -m ecgmeta.stages state assemble --target T --out DIR
Targets: a directory (Colab: /content/drive/MyDrive/ecgmeta/state/<stage>) or hf:<user>/<repo>[/<prefix>]
(token from HF_TOKEN_STATE, else HF_TOKEN; never printed)."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .config import PATHS, REPO_ROOT, ptbxl_plus_columns

RULES_TAG, JUDGE_TAG = "rules-frozen", "judge-frozen"
A100 = ("colab_a100_40", "colab_a100_80")
# judges: the E5 GPU family (a100), or h100 when the whole of E5 moves (ECGMETA_E5_GPU_FAMILY; runtime R8 decides)
JUDGE = (*A100, "colab_h100")
ANY_GPU = ("kaggle_2xt4", "colab_t4", "colab_l4", *A100)
BF16 = ("colab_l4", *A100)
FP16_OK = ("kaggle_2xt4", "colab_l4", *A100)

# repo-relative directories that hold what a GPU session writes (symlinked into $ECGMETA_STATE)
COMMON_STATE = ("outputs/raw", "outputs/servers", "outputs/sessions", "outputs/runs", "outputs/bench", "logs")
# outputs/generation/inputs: the generators' own plots, drawn in the session (gpu_queue_B.sh render_inputs) and kept
# so a resumed session does not redraw them
GEN_STATE = ("outputs/generation/raw", "outputs/generation/speed", "outputs/generation/inputs")


@dataclass(frozen=True)
class Stage:
    name: str
    commands: tuple[str, ...]           # shell lines run in order from the repo root (run_stage.sh)
    inputs: tuple[str, ...]             # input groups (INPUT_GROUPS); 'core' is always added
    profiles: tuple[str, ...]           # env/gpu_profiles.yaml profiles the stage may run on
    models: tuple[str, ...] = ()        # "<section>.<key>" of configs/models.yaml served by vLLM (preflight checks)
    loads: tuple[str, ...] = ()         # "<section>.<key>" loaded in Python (gated-access check only)
    needs_tags: tuple[str, ...] = ()    # git tags the commit must descend from (held-out data, judge prompts)
    state_dirs: tuple[str, ...] = COMMON_STATE
    hours: tuple[float, float] = (0.5, 2.0)   # estimate on the first profile (plan §7.3; replace after the bench)
    note: str = ""
    # repo files the stage's subsets read that must be COMMITTED at HEAD (frozen by the tags, never shipped in an
    # input tar): an untracked splits/eval5000.csv would let a GPU session score a list the tag never saw
    tracked: tuple[str, ...] = ()
    # env/lock-*.txt the session's venvs install from (scripts/bootstrap_env.sh); preflight WARNs on a held-out stage
    # (needs rules-frozen) when one is not committed: the venv is then installed unpinned
    locks: tuple[str, ...] = ("env/lock-gpu.txt",)
    # METR-09 item 3: every backbone the stage serves needs a successful bench record (stage smoke_e5) on the same GPU
    # family (outputs/bench/summary_*.jsonl, shipped in the input tar); preflight FAILs otherwise
    needs_smoke: bool = False


def _e5_models() -> tuple[str, ...]:
    from .config import models

    m = models()
    keys = dict.fromkeys(["main", *m.get("e5_backbones", []), *m.get("e5_compression_pair", [])])
    return tuple(f"judges.{k}" for k in keys)


def _gen_loads() -> tuple[str, ...]:
    from .config import models

    return tuple(f"report_generators.{k}" for k in (models().get("report_generators") or {}))


SPLIT_EVAL5000, SPLIT_DEV_TUNING, SPLIT_E9 = "splits/eval5000.csv", "splits/dev_tuning.csv", "splits/e9.csv"
LOCK_GPU = "env/lock-gpu.txt"
SMOKE_STAGE = "smoke_e5"


def _medgemma_split() -> str:
    from .config import experiments

    return f"splits/{(experiments().get('e5') or {}).get('medgemma_subset') or 'e5_medgemma.csv'}"


def build_stages() -> dict[str, Stage]:
    gpu_only = "ECGMETA_GPU_ONLY=1"
    e5 = _e5_models()
    gen = _gen_loads()
    bench_e5 = " ".join(m.split(".", 1)[1] for m in e5)
    st = [
        # JUDGE profiles only: judges.main is served in bf16 on the E5 GPU family (R2, R8); the bench must run where
        # the held-out judge runs will
        Stage("smoke", (f"{gpu_only} bash scripts/gpu_queue_A.sh bench",), ("bench",), JUDGE,
              models=("judges.main",), hours=(0.5, 1.0),
              note="bench of the main judge on dev pilot pairs only -> outputs/bench/ (speed, GPU-hour estimate)"),
        # METR-09 item 3: every E5 backbone loads and answers on the E5 GPU family before E5 (the e5 / e9_backbones
        # preflight reads these records). BENCH_MODELS narrows the list (e.g. a re-run of one backbone).
        Stage("smoke_e5", (f'{gpu_only} BENCH_MODELS="${{BENCH_MODELS:-{bench_e5}}}" bash scripts/gpu_queue_A.sh bench',),
              ("bench",), JUDGE, models=e5, hours=(1.5, 4.0),
              note=f"bench of the E5 backbones ({bench_e5}) on dev pilot pairs only -> outputs/bench/; "
                   "the record e5 / e9_backbones need (same GPU family)"),
        Stage("gen_pilot20", (f"{gpu_only} bash scripts/gpu_queue_B.sh pilot",), ("records_e9", "gen_inputs"),
              FP16_OK, loads=gen, state_dirs=COMMON_STATE + GEN_STATE, hours=(0.5, 2.0),
              note="4 ECG per superclass of splits/e9.csv x 3 generators: seconds per report + sanity check"),
        Stage("gen_e9", (f"{gpu_only} bash scripts/gpu_queue_B.sh 1a",), ("records_e9", "gen_inputs"), FP16_OK,
              loads=gen, state_dirs=COMMON_STATE + GEN_STATE, hours=(3.0, 8.0)),
        Stage("gen_e7", (f"{gpu_only} bash scripts/gpu_queue_B.sh 1b",), ("records_e7", "gen_inputs"), FP16_OK,
              loads=gen, state_dirs=COMMON_STATE + GEN_STATE, hours=(8.0, 20.0)),
        Stage("gen_e7_cf", (f"{gpu_only} bash scripts/gpu_queue_B.sh 2",), ("records_e7", "gen_inputs"), FP16_OK,
              loads=gen, state_dirs=COMMON_STATE + GEN_STATE, hours=(15.0, 40.0)),
        Stage("train_b", (f"{gpu_only} bash scripts/gpu_queue_A.sh 3",), ("ptbxl_plus", "structured"), ANY_GPU,
              state_dirs=COMMON_STATE + ("checkpoints/extractor_b", "checkpoints/f1_ecgbert_repro"),
              hours=(2.0, 3.0)),
        Stage("rewrite_pilot", (f"{gpu_only} REWRITE_TAG=_pilot bash scripts/gpu_queue_B.sh 4",),
              ("llm_pending_pilot",), FP16_OK, models=("rewriters.main", "rewriters.third_family"),
              state_dirs=COMMON_STATE + ("ecgerr/rewrites",), hours=(0.3, 1.0)),
        Stage("rewrite", (f"{gpu_only} bash scripts/gpu_queue_B.sh 4",), ("llm_pending",), FP16_OK,
              models=("rewriters.main", "rewriters.third_family"), state_dirs=COMMON_STATE + ("ecgerr/rewrites",),
              hours=(1.5, 3.0), note="same GPU family / dtype as rewrite_pilot (one numerics class per role)"),
        Stage("encoders_labels", (f"{gpu_only} bash scripts/gpu_queue_A.sh 5",), ("pairs", "extractor_b"), ANY_GPU,
              loads=("encoders.*",), needs_tags=(RULES_TAG,), hours=(1.0, 2.0)),
        Stage("rubrics_main", (f"{gpu_only} bash scripts/gpu_queue_A.sh 6",), ("pairs",), JUDGE,
              models=("judges.main",), needs_tags=(RULES_TAG,), hours=(14.0, 48.0)),
        Stage("transfer_ratescore", (f"{gpu_only} A7_PARTS=ratescore bash scripts/gpu_queue_A.sh 7",), ("pairs",),
              ANY_GPU, loads=("transfer_metrics.ratescore",), needs_tags=(RULES_TAG,), hours=(2.0, 4.0),
              locks=(LOCK_GPU, "env/lock-ratescore.txt")),
        Stage("transfer_crimson", (f"{gpu_only} A7_PARTS=crimson bash scripts/gpu_queue_A.sh 7",), ("pairs",), BF16,
              loads=("transfer_metrics.crimson",), needs_tags=(RULES_TAG,), hours=(4.0, 14.0),
              locks=(LOCK_GPU, "env/lock-crimson.txt")),
        Stage("transfer_green", (f"{gpu_only} A7_PARTS=green bash scripts/gpu_queue_A.sh 7",), ("pairs",), BF16,
              loads=("transfer_metrics.green",), needs_tags=(RULES_TAG,), hours=(25.0, 50.0),
              locks=(LOCK_GPU, "env/lock-green.txt")),
        Stage("judge_tune", (f"{gpu_only} bash scripts/gpu_queue_A.sh 8",), ("pairs",), JUDGE,
              models=("judges.main",), hours=(1.7, 3.0), tracked=(SPLIT_DEV_TUNING,),
              note="dev_tuning only (dev ECG x dev error types); one bundle per tuning round"),
        Stage("judges_heldout", (f"{gpu_only} bash scripts/gpu_queue_A.sh 9",), ("pairs", "extractor_b"), JUDGE,
              models=("judges.main",), needs_tags=(RULES_TAG, JUDGE_TAG), hours=(7.6, 15.0),
              tracked=(SPLIT_EVAL5000, SPLIT_DEV_TUNING, SPLIT_E9)),
        # pairs_e9_e5 / pairs_e9: the E9 reports must already be in pairs.parquet (gen_e9 -> collect ->
        # 10_build_pairs -> re-pack) before the --subset e9 step; smoke_records: the smoke_e5 bench summaries
        Stage("e5", (f"{gpu_only} bash scripts/gpu_queue_B.sh 10",), ("pairs", "pairs_e9_e5", "smoke_records"), JUDGE,
              models=e5, needs_tags=(RULES_TAG,), hours=(25.0, 45.0),
              tracked=(SPLIT_EVAL5000, SPLIT_DEV_TUNING, SPLIT_E9, _medgemma_split()), needs_smoke=True,
              note="reduced E5: main x3 runs, other backbones run0, MedGemma on splits/e5_medgemma.csv; "
                   "E9 subset (rubrics, run0) on the same server (E9_WITH_E5=0: skip it, also when packing)"),
        Stage("e9_backbones", (f"{gpu_only} bash scripts/gpu_queue_B.sh e9",), ("pairs", "pairs_e9", "smoke_records"),
              JUDGE, models=e5, needs_tags=(RULES_TAG,), hours=(1.0, 3.0), tracked=(SPLIT_E9,), needs_smoke=True,
              note="H5: rubrics on the E9 reports (dataset e7, real, splits/e9.csv) for every E5 backbone, run0"),
    ]
    return {s.name: s for s in st}


STAGES = build_stages()


def get_stage(name: str) -> Stage:
    if name not in STAGES:
        raise SystemExit(f"unknown stage {name!r}; known: {', '.join(STAGES)}")
    return STAGES[name]


# ---------------------------------------------------------------- inputs
_PATH_KEYS = ("ptbxl_dir", "ptbxl_plus_dir", "mimic_dir", "generation_dir", "raw_dir", "ecgerr_dir", "splits_dir",
              "checkpoints_dir", "outputs_dir", "data_root")


def _path_map() -> list[tuple[str, Path]]:
    """(configured repo-relative name, path on this machine), longest name first. The configured names
    (configs/paths.yaml, e.g. 'data/physionet.org/files/ptb-xl/1.0.3') are what archives use, wherever the data
    sits on this machine (ECGMETA_DATA_ROOT)."""
    from .config import load_yaml

    cfg = load_yaml("paths")
    pairs = [(str(cfg[k]).strip("/"), Path(getattr(PATHS, k))) for k in _PATH_KEYS if k in cfg]
    return sorted(pairs, key=lambda kv: -len(kv[0]))


def _rel(p: Path) -> str:
    """Repo-relative name of a file (data under data/..., outputs under outputs/..., as in configs/paths.yaml)."""
    p = Path(p).resolve()
    for name, base in _path_map():
        try:
            return f"{name}/{p.relative_to(base.resolve()).as_posix()}"
        except ValueError:
            continue
    try:
        return p.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def _abs(rel: str) -> Path:
    """Inverse of _rel on this machine."""
    for name, base in _path_map():
        if rel.startswith(name + "/"):
            return base / rel[len(name) + 1:]
    return REPO_ROOT / rel


def _ecg_ids(split_csv: str, with_swap: bool = False) -> list[int]:
    import pandas as pd

    ids = set(int(x) for x in pd.read_csv(PATHS.splits_dir / split_csv)["ecg_id"])
    sw = PATHS.splits_dir / "e7_swap.csv"
    if with_swap and sw.exists():
        s = pd.read_csv(sw)
        ids |= set(int(x) for x in s.get("swap_ecg_id", []))
    return sorted(ids)


def _records(ids: list[int]) -> list[Path]:
    """records500 .hea/.dat files of the given ECGs (filename_hr of ptbxl_database.csv)."""
    import pandas as pd

    db = pd.read_csv(PATHS.ptbxl_dir / "ptbxl_database.csv", usecols=["ecg_id", "filename_hr"]).set_index("ecg_id")
    out = []
    for e in ids:
        stem = PATHS.ptbxl_dir / str(db.at[e, "filename_hr"])
        out += [stem.with_suffix(".hea"), stem.with_suffix(".dat")]
    return out


def _ptbxl_plus() -> list[Path]:
    """PTB-XL+ files named in configs/ptbxl_plus_columns.yaml (never typed here)."""
    cfg = ptbxl_plus_columns()
    names = ["features/feature_description.csv"]
    names += [a["file"] for a in (cfg.get("algorithms") or {}).values() if isinstance(a, dict) and a.get("file")]
    st = cfg.get("statements") or {}
    names += [v for k, v in st.items() if k in ("file", "code_text_source") and v]
    names += [v for v in (cfg.get("mapping") or {}).values() if isinstance(v, str)]
    return [PATHS.ptbxl_plus_dir / n for n in dict.fromkeys(names)]


def _glob(rel_pattern: str) -> list[Path]:
    return sorted(p for p in REPO_ROOT.glob(rel_pattern) if p.is_file())


def e9_report_counts(pairs_path: Path | None = None, e9_csv: Path | None = None) -> dict[str, int]:
    """model -> number of splits/e9.csv ECGs with a real-condition report in pairs.parquet (dataset e7): what
    11_run_metric.py --subset e9 scores. Empty until gen_e9 -> 09_generate_reports.py collect -> 10_build_pairs.py."""
    import pandas as pd

    p = pd.read_parquet(pairs_path or PATHS.outputs_dir / "pairs.parquet", columns=["dataset", "which", "ecg_id"])
    ids = set(int(x) for x in pd.read_csv(e9_csv or PATHS.splits_dir / "e9.csv")["ecg_id"])
    p = p[p["dataset"] == "e7"]
    parts = p["which"].astype(str).str.split("|", n=1)
    real = p[(parts.str[1] == "real") & p["ecg_id"].astype(int).isin(ids)]
    return {str(k): int(v) for k, v in real.groupby(parts[real.index].str[0])["ecg_id"].nunique().items()}


def _pairs_with_e9(honour_switch: bool) -> list[Path]:
    """pairs.parquet, counted present only once it holds the E9 reports (order: gen_e9 -> collect -> 10_build_pairs
    -> re-pack, then e5 / e9_backbones). honour_switch: E9_WITH_E5=0 (e5 without its E9 step) skips the check."""
    path = PATHS.outputs_dir / "pairs.parquet"
    if not path.is_file() or (honour_switch and os.environ.get("E9_WITH_E5", "1") == "0"):
        return [path]
    if not e9_report_counts(path):
        raise FileNotFoundError("outputs/pairs.parquet holds no E9 report (dataset e7, condition real, splits/e9.csv): "
                                "run gen_e9, then 09_generate_reports.py collect, 10_build_pairs.py, and re-pack")
    return [path]


# group -> (required, resolver). Optional groups contribute what exists.
INPUT_GROUPS: dict[str, tuple[bool, Callable[[], list[Path]]]] = {
    "core": (True, lambda: [PATHS.ptbxl_dir / "ptbxl_database.csv", PATHS.ptbxl_dir / "scp_statements.csv"]),
    "pairs": (True, lambda: [PATHS.outputs_dir / "pairs.parquet"]),
    "pairs_e9": (True, lambda: _pairs_with_e9(False)),
    "pairs_e9_e5": (True, lambda: _pairs_with_e9(True)),
    "extractor_b": (True, lambda: _glob("checkpoints/extractor_b/**/*") + _glob("checkpoints/f1_ecgbert_repro/**/*")),
    "llm_pending": (True, lambda: [PATHS.ecgerr_dir / "llm_pending.parquet"]),
    "llm_pending_pilot": (True, lambda: [PATHS.ecgerr_dir / "llm_pending_pilot.parquet"]),
    "records_e9": (True, lambda: _records(_ecg_ids("e9.csv"))),
    "records_e7": (True, lambda: _records(_ecg_ids("e7.csv", with_swap=True))),
    # images only: index.csv / manifest.csv hold absolute paths of the machine that drew them (render_inputs
    # re-indexes on the GPU machine) and staged wfdb/ records are rebuilt from the PTB-XL records there
    "gen_inputs": (False, lambda: _glob("outputs/generation/inputs/*/images/**/*")
                   + _glob("ecgerr/structured_e7.jsonl")),
    "ptbxl_plus": (True, _ptbxl_plus),
    "structured": (True, lambda: _glob("ecgerr/structured.jsonl")),
    # dev-only pilot pairs for the bench (scripts/bench_vllm.py refuses held-out ECGs); required: smoke / smoke_e5
    # have nothing to score without them (python scripts/07_ecgerr.py pilot at home)
    "bench": (True,lambda: _glob("ecgerr/all_generated_pilot.parquet") + _glob("outputs/bench/pilot_pairs.parquet")),
    # bench summaries of the smoke stages (synced home by sync_home.py); the e5 / e9_backbones preflight reads them
    "smoke_records": (False, lambda: sorted((PATHS.outputs_dir / "bench").glob("summary_*.jsonl"))),
}


def stage_inputs(name: str) -> tuple[list[str], list[str]]:
    """(present, missing) repo-relative input files of a stage on this machine. Missing = files of a required group
    that do not exist (an empty required group counts as one missing entry named after it)."""
    s = get_stage(name)
    present, missing = [], []
    for g in dict.fromkeys(("core", *s.inputs)):
        required, fn = INPUT_GROUPS[g]
        try:
            files = fn()
        except (FileNotFoundError, KeyError, OSError) as e:
            if required:
                missing.append(f"<{g}: {type(e).__name__}: {e}>")
            continue
        if required and not files:
            missing.append(f"<{g}: no files>")
        for p in files:
            (present if Path(p).is_file() else missing if required else []).append(_rel(Path(p)))
    return sorted(dict.fromkeys(present)), sorted(dict.fromkeys(missing))


def _not_committed(rels: Iterable[str], repo: Path | None = None) -> list[str]:
    """Files of `rels` that are missing or not committed at HEAD (git ls-files + diff against HEAD)."""
    import subprocess

    repo = Path(repo or REPO_ROOT)
    bad = []
    for rel in rels:
        if not (repo / rel).is_file():
            bad.append(f"{rel} (missing)")
            continue
        known = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=repo, capture_output=True)
        if known.returncode != 0:
            bad.append(f"{rel} (not committed)")
            continue
        changed = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=repo, capture_output=True)
        if changed.returncode != 0:
            bad.append(f"{rel} (differs from HEAD)")
    return bad


def untracked_files(name: str, repo: Path | None = None) -> list[str]:
    """`tracked` files of a stage that are missing or not committed at HEAD."""
    return _not_committed(get_stage(name).tracked, repo)


def uncommitted_locks(name: str, repo: Path | None = None) -> list[str]:
    """env/lock-*.txt of a stage that are missing or not committed (the venv would be installed unpinned)."""
    return _not_committed(get_stage(name).locks, repo)


# ---------------------------------------------------------------- smoke records (METR-09 item 3)
def e5_backbones_for_run(env=None) -> list[str]:
    """Judge keys a gpu_queue_B.sh step 10 / e9 run serves: $E5_BACKBONES, else the models.yaml default (the same
    list as the queue: e5_backbones + e5_compression_pair, main included)."""
    env = os.environ if env is None else env
    given = str(env.get("E5_BACKBONES") or "").split()
    return given or [m.split(".", 1)[1] for m in _e5_models()]


def smoke_records(bench_dir: Path | str | None = None) -> list[dict]:
    """Rows of outputs/bench/summary_*.jsonl (scripts/bench_vllm.py), each tagged with its file name (_file)."""
    d = Path(bench_dir) if bench_dir else PATHS.outputs_dir / "bench"
    rows = []
    for p in sorted(d.glob("summary_*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict):
                rows.append({**r, "_file": p.name})
    return rows


def _row_family(row: dict) -> str | None:
    """GPU family of a bench row: last field of its numerics class, else the family of its profile."""
    num = str(row.get("numerics") or "")
    if num.count("/") >= 3:
        return num.rsplit("/", 1)[1]
    try:
        from .runtime import get_profile

        return get_profile(str(row.get("profile")))["gpu_family"]
    except Exception:  # noqa: BLE001  (unknown or missing profile)
        return None


def smoke_ok(backbone: str, family: str, rows: list[dict]) -> tuple[bool, str]:
    """A successful smoke of `backbone` on `family`: one summary file whose rows for that backbone all ran on that
    GPU family and answered every call (n_calls > 0 and n_ok == n_calls). Returns (ok, evidence or reasons)."""
    by_file: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("role") == backbone:
            by_file.setdefault(r["_file"], []).append(r)
    seen = []
    for f, rs in sorted(by_file.items(), reverse=True):          # newest first (UTC in the file name)
        fams = {_row_family(r) for r in rs}
        calls_ok = all(int(r.get("n_calls") or 0) > 0 and int(r.get("n_ok") or 0) == int(r.get("n_calls") or 0)
                       for r in rs)
        if fams == {family} and calls_ok:
            return True, f"{f} ({rs[0].get('numerics')})"
        seen.append(f"{f}: family {'/'.join(sorted(map(str, fams)))}, {'all calls ok' if calls_ok else 'calls failed'}")
    return False, "; ".join(seen) or "no bench record"


def missing_smoke(name: str, family: str, env=None, bench_dir: Path | str | None = None) -> dict[str, str]:
    """backbone -> reason, for every backbone the stage serves without a successful smoke on `family`."""
    if not get_stage(name).needs_smoke:
        return {}
    rows = smoke_records(bench_dir)
    out = {}
    for bb in e5_backbones_for_run(env):
        ok, why = smoke_ok(bb, family, rows)
        if not ok:
            out[bb] = why
    return out


# ---------------------------------------------------------------- state directories
def all_state_dirs() -> list[str]:
    return sorted({d for s in STAGES.values() for d in s.state_dirs})


def link_state(state: Path | str, dirs: Iterable[str] | None = None, repo: Path | None = None) -> list[str]:
    """Make each repo path in `dirs` a symlink to <state>/<same path>. A real directory already in the repo (e.g.
    unpacked with --with-state) is merged into the state first without overwriting anything. Returns the links."""
    state, repo = Path(state), Path(repo or REPO_ROOT)
    made = []
    for d in dirs or all_state_dirs():
        src, dst = repo / d, state / d
        dst.mkdir(parents=True, exist_ok=True)
        if src.is_symlink():
            if src.resolve() == dst.resolve():
                continue
            raise RuntimeError(f"{src} already links to {src.resolve()}, not {dst}")
        if src.exists():
            copy_no_overwrite(src, dst)
            differ = [p for p in src.rglob("*") if p.is_file() and _differs(p, dst / p.relative_to(src))]
            if differ:
                raise RuntimeError(f"{src} holds files that differ from the state copy ({differ[:3]}): resolve by "
                                   "hand (nothing was deleted)")
            shutil.rmtree(src)
        src.parent.mkdir(parents=True, exist_ok=True)
        src.symlink_to(dst, target_is_directory=True)
        made.append(d)
    return made


def _differs(a: Path, b: Path) -> bool:
    return not b.exists() or a.stat().st_size != b.stat().st_size or a.read_bytes() != b.read_bytes()


# ---------------------------------------------------------------- state persistence (immutable parts)
APPEND_SUFFIXES = (".jsonl", ".log", ".csv", ".txt", ".finalize")
PART_RE = re.compile(r"^(?P<rel>.+)@@g(?P<gen>\d+)@(?P<start>\d+)-(?P<end>\d+)$")
LEDGER = ".persist/ledger.json"


def part_name(rel: str, gen: int, start: int, end: int) -> str:
    return f"{rel}@@g{gen:03d}@{start}-{end}"


def parse_part(name: str) -> tuple[str, int, int, int] | None:
    m = PART_RE.match(name)
    return (m["rel"], int(m["gen"]), int(m["start"]), int(m["end"])) if m else None


def is_append(rel: str) -> bool:
    return rel.endswith(APPEND_SUFFIXES)


class DirTarget:
    """Parts as files under a directory (a mounted Drive folder, or any local folder)."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    def __str__(self) -> str:
        return str(self.root)

    def list(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()
                      and parse_part(p.relative_to(self.root).as_posix()))

    def put_many(self, items: list[tuple[str, Path, int, int]], tmp_dir: Path | None = None) -> None:
        for name, src, start, end in items:
            dst = self.root / name
            if dst.exists():
                if dst.stat().st_size == end - start:
                    continue           # an earlier push wrote it (parts are immutable)
                raise RuntimeError(f"part {name} exists with another size on {self.root}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".tmp")
            with open(src, "rb") as fi, open(tmp, "wb") as fo:
                fi.seek(start)
                _copy_n(fi, fo, end - start)
            os.replace(tmp, dst)

    def read(self, name: str) -> bytes:
        return (self.root / name).read_bytes()


class HFTarget:
    """Parts as files in a PRIVATE Hugging Face dataset repo (Kaggle: survives a dead kernel). One commit per push."""

    def __init__(self, spec: str, api=None) -> None:
        parts = spec[len("hf:"):].strip("/").split("/")
        if len(parts) < 2:
            raise SystemExit("hf target: hf:<user>/<repo>[/<prefix>]")
        self.repo_id, self.prefix = "/".join(parts[:2]), "/".join(parts[2:])
        token = os.environ.get("HF_TOKEN_STATE") or os.environ.get("HF_TOKEN")
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi(token=token)
        self.api = api

    def __str__(self) -> str:
        return f"hf:{self.repo_id}/{self.prefix}"

    def _p(self, name: str) -> str:
        return f"{self.prefix}/{name}" if self.prefix else name

    def ensure_private(self) -> None:
        info = self.api.repo_info(self.repo_id, repo_type="dataset")
        if not getattr(info, "private", False):
            raise SystemExit(f"{self.repo_id} is not private: refusing to push session state to it")

    def list(self) -> list[str]:
        try:
            files = self.api.list_repo_files(self.repo_id, repo_type="dataset")
        except Exception as e:  # repo missing: nothing pushed yet
            if "404" in str(e) or "not found" in str(e).lower():
                return []
            raise
        pre = f"{self.prefix}/" if self.prefix else ""
        return sorted(f[len(pre):] for f in files if f.startswith(pre) and parse_part(f[len(pre):]))

    def put_many(self, items: list[tuple[str, Path, int, int]], tmp_dir: Path | None = None) -> None:
        if not items:
            return
        from huggingface_hub import CommitOperationAdd

        self.ensure_private()
        tmp_dir = Path(tmp_dir or tempfile.gettempdir())
        ops, tmps = [], []
        try:
            for name, src, start, end in items:
                tmp = tmp_dir / name.replace("/", "__")
                tmp.parent.mkdir(parents=True, exist_ok=True)
                with open(src, "rb") as fi, open(tmp, "wb") as fo:
                    fi.seek(start)
                    _copy_n(fi, fo, end - start)
                tmps.append(tmp)
                ops.append(CommitOperationAdd(path_in_repo=self._p(name), path_or_fileobj=str(tmp)))
            self.api.create_commit(self.repo_id, operations=ops, repo_type="dataset",
                                   commit_message=f"state push {len(ops)} parts")
        finally:
            for t in tmps:
                t.unlink(missing_ok=True)

    def read(self, name: str) -> bytes:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(self.repo_id, self._p(name), repo_type="dataset")).read_bytes()


def make_target(spec: str):
    return HFTarget(spec) if str(spec).startswith("hf:") else DirTarget(spec)


def _copy_n(fi, fo, n: int, buf: int = 1 << 22) -> None:
    left = n
    while left > 0:
        b = fi.read(min(buf, left))
        if not b:
            raise RuntimeError("file shrank while it was being pushed")
        fo.write(b)
        left -= len(b)


def remote_state(names: Iterable[str]) -> dict[str, dict]:
    """rel -> {gen, size} of the newest generation that is contiguous from byte 0 (what `assemble` rebuilds)."""
    by: dict[str, dict[int, list[tuple[int, int, str]]]] = {}
    for n in names:
        p = parse_part(n)
        if p:
            rel, gen, a, b = p
            by.setdefault(rel, {}).setdefault(gen, []).append((a, b, n))
    out = {}
    for rel, gens in by.items():
        for gen in sorted(gens, reverse=True):
            parts = sorted(gens[gen])
            pos, chain = 0, []
            for a, b, n in parts:
                if a == pos:
                    chain.append(n)
                    pos = b
                elif a < pos and b <= pos:
                    continue            # duplicate of bytes already covered
            if chain and parse_part(chain[0])[2] == 0:
                out[rel] = {"gen": gen, "size": pos, "parts": chain}
                break
    return out


def _load_ledger(state: Path) -> dict | None:
    p = state / LEDGER
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _save_ledger(state: Path, led: dict) -> None:
    p = state / LEDGER
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(led, indent=0, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)


def _state_files(state: Path) -> dict[str, os.stat_result]:
    out = {}
    for p in state.rglob("*"):
        rel = p.relative_to(state).as_posix()
        if rel.startswith(".persist/") or not p.is_file() or p.name.endswith(".tmp"):
            continue
        out[rel] = p.stat()
    return out


def plan_push(state: Path, ledger: dict) -> list[tuple[str, int, int, int]]:
    """(rel, gen, start, end) parts to push so the target holds every byte of the state."""
    todo = []
    for rel, stt in sorted(_state_files(state).items()):
        size, mt = stt.st_size, stt.st_mtime_ns
        led = ledger.get(rel)
        if size == 0:
            continue
        if led is None:
            todo.append((rel, 0, 0, size))
        elif is_append(rel) and size > led["size"]:
            todo.append((rel, led["gen"], led["size"], size))
        elif size < led["size"] or (not is_append(rel) and (size != led["size"] or mt != led.get("mtime_ns", mt))):
            todo.append((rel, led["gen"] + 1, 0, size))      # rewritten, not appended: new generation
    return todo


def push(state: Path | str, target, ledger: dict | None = None) -> list[str]:
    """Push new bytes of the state as parts; returns the part names written. The ledger (what the target holds)
    lives in <state>/.persist/ledger.json; when it is missing it is rebuilt from the target's part names, so a
    resumed session never pushes a second, conflicting copy of a file."""
    state = Path(state)
    led = ledger if ledger is not None else _load_ledger(state)
    if led is None:
        led = {rel: {"gen": v["gen"], "size": v["size"]} for rel, v in remote_state(target.list()).items()}
    files = _state_files(state)
    for rel, v in list(led.items()):                  # remote ahead of local (not pulled): leave it alone
        if rel in files and files[rel].st_size < v["size"] and is_append(rel):
            files.pop(rel)
    todo = [t for t in plan_push(state, led) if t[0] in files]
    items = [(part_name(rel, gen, a, b), state / rel, a, b) for rel, gen, a, b in todo]
    target.put_many(items, tmp_dir=state / ".persist" / "tmp")
    for rel, gen, a, b in todo:
        led[rel] = {"gen": gen, "size": b, "mtime_ns": files[rel].st_mtime_ns}
    _save_ledger(state, led)
    return [i[0] for i in items]


def assemble(target, out: Path | str) -> dict[str, list[str]]:
    """Rebuild every file of the target under `out`. Per file: written (new), extended (the local file is a
    prefix of the remote one), identical, local-newer (remote is a prefix of local), conflict (kept local; remote
    copy written to <out>/.conflicts/<rel>). Never deletes or truncates."""
    out = Path(out)
    rep: dict[str, list[str]] = {k: [] for k in ("written", "extended", "identical", "local-newer", "conflict")}
    for rel, v in sorted(remote_state(target.list()).items()):
        data = b"".join(target.read(n) for n in v["parts"])
        dst, kind = out / rel, "written"
        if dst.exists():
            cur = dst.read_bytes()
            if cur == data:
                kind = "identical"
            elif data.startswith(cur):
                kind = "extended"
            elif cur.startswith(data):
                kind = "local-newer"
            else:
                kind, dst = "conflict", out / ".conflicts" / rel
        rep[kind].append(rel)
        if kind in ("identical", "local-newer"):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dst)
    return rep


def pull(state: Path | str, target) -> dict[str, list[str]]:
    """Resume: rebuild the target's files into the state (no overwrite) and set the ledger to what it holds."""
    state = Path(state)
    rep = assemble(target, state)
    led = _load_ledger(state) or {}
    files = _state_files(state)
    for rel, v in remote_state(target.list()).items():
        if rel in files and files[rel].st_size >= v["size"]:
            led[rel] = {"gen": v["gen"], "size": v["size"], "mtime_ns": files[rel].st_mtime_ns}
    _save_ledger(state, led)
    return rep


def copy_no_overwrite(src: Path | str, dst: Path | str) -> int:
    """cp -an: Kaggle pull from the previous notebook version's output."""
    src, dst, n = Path(src), Path(dst), 0
    for p in sorted(Path(src).rglob("*")):
        if p.is_file():
            q = dst / p.relative_to(src)
            if not q.exists():
                q.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, q)
                n += 1
    return n


def push_loop(state: Path, target, every_s: float, until_file: Path | None = None,
              sleep: Callable[[float], None] = time.sleep, max_rounds: int | None = None) -> int:
    """Push every `every_s` seconds until `until_file` exists (then one last push). Errors are reported and retried
    next round: a Drive / Hub hiccup must not kill the stage."""
    rounds = 0
    while True:
        last = until_file is not None and Path(until_file).exists()
        try:
            names = push(state, target)
            print(f"[state] {time.strftime('%H:%M:%S')} pushed {len(names)} parts -> {target}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[state] push failed ({type(e).__name__}: {e}); retry next round", file=sys.stderr, flush=True)
        rounds += 1
        if last or (max_rounds is not None and rounds >= max_rounds):
            return rounds
        sleep(every_s)


# ---------------------------------------------------------------- CLI
def _show(s: Stage) -> dict:
    d = {k: getattr(s, k) for k in s.__dataclass_fields__}
    return {k: list(v) if isinstance(v, tuple) else v for k, v in d.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ecgmeta.stages")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    for n in ("show", "commands"):
        sub.add_parser(n).add_argument("stage")
    s = sub.add_parser("inputs")
    s.add_argument("stage")
    s.add_argument("--missing", action="store_true")
    s = sub.add_parser("link-state")
    s.add_argument("--state", required=True)
    s.add_argument("--stage", default=None)
    s = sub.add_parser("state")
    s.add_argument("action", choices=["push", "pull", "assemble"])
    s.add_argument("--state", default=os.environ.get("ECGMETA_STATE"))
    s.add_argument("--target", required=True)
    s.add_argument("--out", default=None)
    s.add_argument("--every", type=float, default=0.0, help="push: repeat every N seconds")
    s.add_argument("--until-file", default=None, help="push loop: stop after the push that sees this file")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for s_ in STAGES.values():
            print(f"{s_.name:20s} {'/'.join(s_.profiles):60s} {s_.hours[0]:g}-{s_.hours[1]:g} h  "
                  f"tags={','.join(s_.needs_tags) or '-'}")
    elif a.cmd == "show":
        print(json.dumps(_show(get_stage(a.stage)), indent=1))
    elif a.cmd == "commands":
        print("\n".join(get_stage(a.stage).commands))
    elif a.cmd == "inputs":
        present, missing = stage_inputs(a.stage)
        print("\n".join(missing if a.missing else present))
        return 1 if (a.missing and missing) else 0
    elif a.cmd == "link-state":
        dirs = get_stage(a.stage).state_dirs if a.stage else None
        print("\n".join(link_state(a.state, dirs)))
    elif a.cmd == "state":
        target = make_target(a.target)
        if a.action == "assemble":
            if not a.out:
                raise SystemExit("assemble needs --out")
            rep = assemble(target, a.out)
            print(json.dumps({k: len(v) for k, v in rep.items()}))
            return 2 if rep["conflict"] else 0
        if not a.state:
            raise SystemExit("--state (or ECGMETA_STATE) is required")
        if a.action == "pull":
            rep = pull(a.state, target)
            print(json.dumps({k: len(v) for k, v in rep.items()}))
            return 2 if rep["conflict"] else 0
        if a.every > 0:
            push_loop(Path(a.state), target, a.every, Path(a.until_file) if a.until_file else None)
        else:
            print(f"[state] pushed {len(push(a.state, target))} parts -> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
