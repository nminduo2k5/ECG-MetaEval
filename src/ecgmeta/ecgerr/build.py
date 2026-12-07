"""ECGErr pipeline (mục 5): structured pairs -> 3 realizations -> checker A -> controls, multi-error, L0.

Files written under ecgerr/:
    structured_pairs.parquet   every (s_pos, s_neg, detail) generated
    all_generated.parquet      every realized triple with checker-A flags (E1 retention table)
    llm_pending.parquet        LLM-realization rows waiting for the rewrite job (GPU)
    triples.parquet            kept triples (schema of mục 5.8)
    controls.parquet           meaning-preserving controls of kept C+ (FAR)
    l0_pairs.parquet           L0 measurement variants (stored separately)
    multi.parquet              2-3 error chains for E3
"""
from __future__ import annotations

import json
import math
import random
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..config import PATHS, error_split, experiments, models, severity_weight, thresholds
from . import checker_a, render
from . import struct as S
from .bank import BankRealizer, load_bank_index
from .controls import make_controls
from .errors import DIAGNOSTIC_FUNCS, omission_pool, omission_tier  # noqa: F401 (omission_tier re-exported)
from .levels import eligible, generate_field
from .multi_error import build_chain
from .outputs import out_path, save

MEAS_FIELDS_FOR_ERRORS = ["PR", "QRS", "QTc", "AXIS", "HR"]


def _seed(*parts) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode()) ^ int(experiments()["seeds"]["styles"])


def _js(o) -> str:
    return json.dumps(o, ensure_ascii=False, sort_keys=True)


# ---------------------------------------------------------------------------- 1. structured pairs
def generate_structured_pairs(records: dict[int, dict], rng: random.Random | None = None) -> pd.DataFrame:
    cfg = experiments()["ecgerr"]
    rng = rng or random.Random(experiments()["seeds"]["ecgerr"])
    structs = {eid: S.base_struct(rec) for eid, rec in records.items()}
    rows: list[dict] = []

    def add(eid: int, k: int, s_pos: dict, s_neg: dict, det: dict) -> None:
        rec = records[eid]
        et = det["error_type"]
        rows.append({
            "pair_uid": f"{eid}-{et}-{det.get('field') or ''}{det.get('level') or ''}-{k}",
            "ecg_id": eid, "patient_id": rec["patient_id"], "split": rec["split"], "superclass": rec.get("superclass"),
            "sex": rec.get("sex", "U"),
            "error_type": et, "error_split": error_split(et), "severity": det.get("severity"),
            "level": det.get("level"), "delta": det.get("delta"), "pair_id": det.get("pair_id"),
            "field": det.get("field"), "direction": det.get("direction"),
            "crosses_threshold": det.get("crosses_threshold"), "crosses_threshold_sex": det.get("crosses_threshold_sex"),
            "s_pos": _js(s_pos), "s_neg": _js(s_neg), "error_detail": _js(det),
        })

    # ECGE-06: omission is decided once for the whole type. omission_pool() falls back to the secondary codes
    # only when the primary-tier (MI / ischemia / injury) variants of the whole pool are below min_per_error_type.
    # omission() draws nothing from rng; without the fallback the random stream of the other types is unchanged.
    # Every omission detail carries omission_tier and code_group (E2 reports the secondary tier apart).
    omission_variants = omission_pool(structs, rng) if "omission" in DIAGNOSTIC_FUNCS else {}
    tiers = Counter(d.get("omission_tier") for v in omission_variants.values() for _, d in v)
    if tiers.get("secondary"):
        print(f"[info] omission: primary-tier variants below {cfg['min_per_error_type']} for the whole type -> "
              f"secondary codes used on ECGs without a primary code ({dict(tiers)}); reported separately in E2")
    for eid in tqdm(sorted(structs), desc="diagnostic errors"):
        s = structs[eid]
        for et, fn in DIAGNOSTIC_FUNCS.items():
            variants = omission_variants[eid] if et == "omission" else fn(s, rng)
            rng.shuffle(variants)
            for k, (sn, det) in enumerate(variants[: cfg["max_variants_per_ecg_per_type"]]):
                add(eid, k, s, sn, det)

    per_type = cfg["structured_pairs_per_type"]
    for field in MEAS_FIELDS_FOR_ERRORS:
        d = thresholds()["level_design"][field]
        design_cells = len(d["deltas"]) * len(d["directions"])
        n_fields_same_type = 2 if field in ("PR", "QRS") else 1
        cap = max(1, math.ceil(per_type / (2 * design_cells * n_fields_same_type)) + 5)
        out = generate_field(structs, field, rng, cap, cfg["l0_pairs_per_field"])
        for k, (eid, sn, det) in enumerate(out):
            add(eid, k, structs[eid], sn, det)
    return pd.DataFrame(rows)


def sample_pairs(pairs: pd.DataFrame, per_type: int, rng_seed: int) -> pd.DataFrame:
    """Sample up to `per_type` structured pairs per error type, spreading over ECGs.
    Measurement L1/L2 rows are sampled as whole matched pairs (pair_id). L0 rows are excluded."""
    out = []
    non_l0 = pairs[pairs["level"].ne("L0") | pairs["level"].isna()]
    for et, g in non_l0.groupby("error_type"):
        if g["pair_id"].notna().any():
            pids = g["pair_id"].dropna().unique()
            rs = np.random.default_rng(rng_seed + zlib.crc32(et.encode()))
            rs.shuffle(pids)
            keep = set(pids[: max(1, per_type // 2)])
            out.append(g[g["pair_id"].isin(keep)])
        else:
            cnt = g.groupby("ecg_id")["pair_uid"].transform("count")
            w = 1.0 / cnt
            n = min(per_type, len(g))
            out.append(g.sample(n=n, weights=w, random_state=rng_seed + zlib.crc32(et.encode()) % 10_000))
    return pd.concat(out, ignore_index=True) if out else non_l0.iloc[0:0]


# ---------------------------------------------------------------------------- 2. realization
def _realize_template(s_pos: dict, s_neg: dict, uid: str) -> dict:
    sa, sb, R, cpos = render.render_pair_styles(s_pos, _seed("A", uid), _seed("B", uid))
    return {"R": R, "Cpos": cpos, "Cneg": render.render(s_neg, sb), "style_A": sa.seed, "style_B": sb.seed}


def _realize_bank(s_pos: dict, s_neg: dict, uid: str, index: dict) -> dict | None:
    if not index:
        return None
    sa, sb = render.Style.from_seed(_seed("A", uid)), render.Style.from_seed(_seed("B", uid))
    ra, rb = BankRealizer(index, select_seed=sa.seed), BankRealizer(index, select_seed=sb.seed)
    R = " ".join(render.sentences(s_pos, sa, finding_text_fn=ra))
    cpos = " ".join(render.sentences(s_pos, sb, finding_text_fn=rb))
    if cpos == R:
        rb = BankRealizer(index, select_seed=sb.seed + 1)
        sb = render.Style.from_seed(sb.seed + 1)
        cpos = " ".join(render.sentences(s_pos, sb, finding_text_fn=rb))
    rb_used, rb_fb = rb.used, rb.fallbacks
    cneg = " ".join(render.sentences(s_neg, sb, finding_text_fn=rb))
    return {"R": R, "Cpos": cpos, "Cneg": cneg, "style_A": sa.seed, "style_B": sb.seed,
            "bank_used": rb_used, "bank_fallbacks": rb_fb + ra.fallbacks}


def realize(pairs: pd.DataFrame, realizations: list[str]) -> pd.DataFrame:
    index = load_bank_index() if "bank" in realizations else {}
    if "bank" in realizations and not index:
        print("[warn] bank.parquet missing or empty: skipping bank realization (run scripts/06_build_bank.py)")
    frac3 = float(models()["rewriters"]["third_family_fraction"])
    rows = []
    for r in tqdm(pairs.itertuples(index=False), total=len(pairs), desc="realize"):
        s_pos, s_neg = json.loads(r.s_pos), json.loads(r.s_neg)
        base = r._asdict()
        tmpl = _realize_template(s_pos, s_neg, r.pair_uid)
        for real in realizations:
            row = dict(base)
            row["realization"] = real
            row["triple_id"] = f"{r.pair_uid}|{real}"
            row["n_errors"] = 1
            if real == "template":
                row.update(tmpl)
            elif real == "bank":
                b = _realize_bank(s_pos, s_neg, r.pair_uid, index)
                if b is None:
                    continue
                row.update(b)
            elif real == "llm":
                row.update({"R": tmpl["R"], "Cpos": None, "Cneg": None, "Cpos_src": tmpl["Cpos"], "Cneg_src": tmpl["Cneg"],
                            "style_A": tmpl["style_A"], "style_B": tmpl["style_B"]})
                u = (zlib.crc32(f"rw|{r.pair_uid}".encode()) % 10_000) / 10_000
                row["rewrite_role"] = "third_family" if u < frac3 else "main"
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- 3. checker A
def validate(triples: pd.DataFrame, meas_only: bool = False) -> pd.DataFrame:
    t = triples.copy()
    res = {"r_valid": [], "pos_kept": [], "neg_kept": [], "kept": [], "reject_reason": []}
    for r in tqdm(t.itertuples(index=False), total=len(t), desc="checker A"):
        if not isinstance(r.Cpos, str) or not isinstance(r.Cneg, str):
            for k in res:
                res[k].append(None)
            continue
        cr = checker_a.check_triple(r.R, r.Cpos, r.Cneg, json.loads(r.s_pos), json.loads(r.s_neg), meas_only=meas_only)
        res["r_valid"].append(cr.r_valid)
        res["pos_kept"].append(cr.pos_kept)
        res["neg_kept"].append(cr.neg_kept)
        res["kept"].append(cr.kept)
        res["reject_reason"].append(cr.reason)
    for k, v in res.items():
        t[k] = v
    return t


def retention_table(triples: pd.DataFrame) -> pd.DataFrame:
    t = triples[triples["kept"].notna()].copy()
    t["kept"] = t["kept"].astype(bool)
    tab = (t.groupby(["error_type", "realization"])
           .agg(n_generated=("kept", "size"), n_kept=("kept", "sum"), retention=("kept", "mean"),
                n_ecg=("ecg_id", "nunique"))
           .reset_index())
    tab["error_split"] = tab["error_type"].map(error_split)
    tab["below_80"] = tab["retention"] < experiments()["ecgerr"]["retention_min"]
    return tab


# ---------------------------------------------------------------------------- 4. controls / multi / L0
def build_controls(kept: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in tqdm(kept.itertuples(index=False), total=len(kept), desc="controls"):
        for c in make_controls(r.Cpos, seed=_seed("ctrl", r.triple_id)):
            rows.append({"triple_id": r.triple_id, "ecg_id": r.ecg_id, "split": r.split, "realization": r.realization, **c})
    return pd.DataFrame(rows)


def build_multi(kept: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    tmpl = kept[(kept["realization"] == "template") & (kept["level"].ne("L0") | kept["level"].isna())]
    sub = tmpl.sample(frac=min(1.0, fraction), random_state=seed) if len(tmpl) else tmpl
    rng = random.Random(seed)
    rows = []
    for r in tqdm(sub.itertuples(index=False), total=len(sub), desc="multi-error"):
        s_pos, s_neg1, det1 = json.loads(r.s_pos), json.loads(r.s_neg), json.loads(r.error_detail)
        chain = build_chain(s_pos, s_neg1, det1, rng, n_total=3)
        if len(chain) < 2:
            continue
        sb = render.Style.from_seed(int(r.style_B))
        cp = checker_a.parse(r.Cpos).canon()
        total_w = 0.0
        for k, (sn, det) in enumerate(chain, start=1):
            sev = det.get("severity") or "none"
            total_w += severity_weight(sev) if sev in ("critical", "significant", "minor", "none") else 0
            txt = render.render(sn, sb)
            got = checker_a.diff(cp, checker_a.parse(txt).canon())
            want = checker_a.diff(checker_a.canon_struct(s_pos), checker_a.canon_struct(sn))
            rows.append({"chain_id": r.triple_id, "ecg_id": r.ecg_id, "patient_id": r.patient_id, "split": r.split,
                         "k": k, "error_type_k": det["error_type"], "severity_k": sev, "cum_weight": total_w,
                         "R": r.R, "Cpos": r.Cpos, "Cneg_k": txt, "kept": got == want and len(want) > 0,
                         "error_detail": _js(det)})
    df = pd.DataFrame(rows)
    if len(df):
        ok = df.groupby("chain_id")["kept"].transform("all")
        df["chain_kept"] = ok
    return df


# ---------------------------------------------------------------------------- 5. LLM rewrite merge
def merge_rewrites(pending: pd.DataFrame, rewrite_dir: Path) -> pd.DataFrame:
    """Attach rewritten C+/C- to the pending rows. A rewrite is used only if it was made from exactly this
    row's source text (src_hash), so outputs of an earlier generation (e.g. the pilot) are never reused."""
    from ..io_utils import read_jsonl_dir
    from .rewrite import prompt_hash, src_hash

    ph = prompt_hash()                    # rows of an earlier rewrite prompt (no or another prompt_hash) are ignored
    latest: dict[tuple[str, str, str], dict] = {}
    for row in read_jsonl_dir(rewrite_dir):
        if row.get("output") and row.get("src_hash") and row.get("prompt_hash") == ph:
            latest[(row["triple_id"], row["which"], row["src_hash"])] = row
    t = pending.copy()
    pos = [latest.get((tid, "Cpos", src_hash(s)), {}) for tid, s in zip(t["triple_id"], t["Cpos_src"])]
    neg = [latest.get((tid, "Cneg", src_hash(s)), {}) for tid, s in zip(t["triple_id"], t["Cneg_src"])]
    t["Cpos"] = [r.get("output") for r in pos]
    t["Cneg"] = [r.get("output") for r in neg]
    t["rewrite_model"] = [r.get("model") for r in pos]
    return t


# ---------------------------------------------------------------------------- 6. drivers
TRIPLE_COLUMNS = ["triple_id", "ecg_id", "patient_id", "split", "superclass", "sex", "error_type", "error_split",
                  "severity", "level", "delta", "pair_id", "field", "direction", "crosses_threshold",
                  "crosses_threshold_sex", "realization", "rewrite_model", "R", "Cpos", "Cneg", "n_errors",
                  "error_detail", "s_pos", "s_neg", "style_A", "style_B"]


def _out(name: str) -> Path:
    return out_path(name)


def _save(df: pd.DataFrame, name: str) -> None:
    save(df, name)      # archives an existing file first (outputs.py)


def run_generation(records: dict[int, dict], per_type: int, realizations: list[str], tag: str = "") -> dict[str, pd.DataFrame]:
    seeds = experiments()["seeds"]
    pairs = generate_structured_pairs(records)
    _save(pairs, f"structured_pairs{tag}.parquet")
    l0 = pairs[pairs["level"].eq("L0")]
    chosen = sample_pairs(pairs, per_type, seeds["ecgerr"])
    real = realize(chosen, realizations)
    nonllm = validate(real[real["realization"] != "llm"])
    pending = real[real["realization"] == "llm"]
    if len(pending):
        _save(pending, f"llm_pending{tag}.parquet")
    all_gen = pd.concat([nonllm, pending], ignore_index=True)
    _save(all_gen, f"all_generated{tag}.parquet")
    l0_real = validate(realize(l0, ["template", "bank"])) if len(l0) else l0
    if len(l0_real):
        _save(l0_real, f"l0_pairs{tag}.parquet")
    return {"pairs": pairs, "all": all_gen, "l0": l0_real, "pending": pending}


def finalize(tag: str = "", rewrite_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """After the rewrite job: validate LLM rows, then write triples / controls / multi."""
    cfg, seeds = experiments()["ecgerr"], experiments()["seeds"]
    all_gen = pd.read_parquet(_out(f"all_generated{tag}.parquet"))
    nonllm = all_gen[all_gen["realization"] != "llm"]
    pend_path = _out(f"llm_pending{tag}.parquet")
    parts = [nonllm]
    if pend_path.exists():
        rewrite_dir = rewrite_dir or (PATHS.ecgerr_dir / "rewrites")
        merged = merge_rewrites(pd.read_parquet(pend_path), rewrite_dir)
        parts.append(validate(merged))
    full = pd.concat(parts, ignore_index=True)
    _save(full, f"all_generated{tag}.parquet")
    kept = full[full["kept"].eq(True)].copy()
    for c in TRIPLE_COLUMNS:
        if c not in kept.columns:
            kept[c] = None
    _save(kept[TRIPLE_COLUMNS], f"triples{tag}.parquet")
    controls = build_controls(kept)
    _save(controls, f"controls{tag}.parquet")
    multi = build_multi(kept, cfg["multi_error_fraction"], seeds["ecgerr"])
    _save(multi, f"multi{tag}.parquet")
    ret = retention_table(full)
    PATHS.tables_dir.mkdir(parents=True, exist_ok=True)
    ret.to_csv(PATHS.tables_dir / f"E1_retention{tag}.csv", index=False)
    cells = cell_counts(kept)
    short = cells[cells["below"]]
    if len(short):
        lim = int(short["min_n"].iloc[0])
        print(f"[warn] {len(short)} cells (error type x split x realization) below {lim} kept triples: "
              + ", ".join(f"{r.error_type}/{r.split}/{r.realization}={r.n}" for r in short.itertuples()))
    return {"kept": kept, "controls": controls, "multi": multi, "retention": ret}


def cell_counts(kept: pd.DataFrame, min_n: int | None = None) -> pd.DataFrame:
    """Kept triples per error type x ECG split x realization, zero cells included (ECGE-04).

    D_p is computed per error type and realization on one ECG split, so the ~500-per-type target (proposal mục 5.8)
    is checked per cell, not on the total pooled over splits and realizations. The minimum is
    experiments.ecgerr.min_per_cell if set, else min_per_error_type."""
    cfg = experiments()["ecgerr"]
    if min_n is None:
        min_n = int(cfg.get("min_per_cell") or cfg["min_per_error_type"])
    types = sorted(kept["error_type"].dropna().unique()) if len(kept) else []
    splits = sorted(set(kept["split"].dropna()) | {"dev", "heldout"}) if len(kept) else ["dev", "heldout"]
    reals = list(dict.fromkeys(list(cfg["realizations"]) + (sorted(kept["realization"].dropna().unique()) if len(kept) else [])))
    grid = pd.MultiIndex.from_product([types, splits, reals], names=["error_type", "split", "realization"])
    n = (kept.groupby(["error_type", "split", "realization"]).size() if len(kept)
         else pd.Series(dtype=int)).reindex(grid, fill_value=0)
    out = n.rename("n").reset_index()
    out["n"] = out["n"].astype(int)
    out["min_n"] = min_n
    out["below"] = out["n"] < min_n
    return out


def type_coverage(records: dict[int, dict]) -> pd.DataFrame:
    """How many ECGs satisfy each error type's precondition (helps decide extra variants, mục 5.8)."""
    rng = random.Random(0)
    c = Counter()
    for rec in records.values():
        s = S.base_struct(rec)
        for et, fn in DIAGNOSTIC_FUNCS.items():
            if fn(s, rng):
                c[et] += 1
        for f in MEAS_FIELDS_FOR_ERRORS:
            if eligible(s, f):
                c[f"meas:{f}"] += 1
    return pd.DataFrame(sorted(c.items()), columns=["error_type", "n_ecg_eligible"])
