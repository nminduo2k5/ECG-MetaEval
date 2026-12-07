"""Step 3c (mục 5.3): LLM rewrite of C+ and C- (separately, one call each) by a model of a
different family from every judge backbone. ~10% of triples use a third family (self-preference
check). Raw calls are logged under ecgerr/rewrites/_calls/<timestamp>.jsonl; the merged outputs under
ecgerr/rewrites/<timestamp>.jsonl.

Every request key and output row carries `src_hash` = hash of the source text, so a rewrite made for
one version of a triple (e.g. the pilot) is never reused for another triple that happens to share its
triple_id but has different text."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..config import PATHS, experiments, models
from ..io_utils import log_run, text_key, vllm_version
from ..judges.client import Request, client_for, run_collect, strip_reasoning

_PREAMBLE = re.compile(r"^\s*(here(?: is|'s)[^\n:]*:|rewritten(?: ecg)? report\s*:|report\s*:)\s*", re.I)


def load_prompt() -> str:
    return (PATHS.prompts_dir / "rewrite.txt").read_text(encoding="utf-8")


def src_hash(text: str) -> str:
    return text_key(text)[:12]


def prompt_hash(tpl: str | None = None) -> str:
    """Hash of the rewrite prompt. Every request key and output row carries it, so rewrites made with an earlier
    prompt (the 07/12 pilot, RULES §16) are never merged into triples built with the current one."""
    return text_key(tpl if tpl is not None else load_prompt())[:8]


def clean_rewrite(text: str | None) -> str | None:
    """Deterministic clean-up of the model output: drop reasoning, a leading 'Here is ...:' / 'Report:'
    label and wrapping quotes. Content is never changed; checker A decides whether the triple is kept."""
    t = strip_reasoning(text)
    if not t:
        return None
    t = _PREAMBLE.sub("", t, count=1).strip()
    if len(t) > 1 and t[0] == t[-1] and t[0] in "\"'“”":
        t = t[1:-1].strip()
    t = t.strip("“”").strip()
    return t or None


def build_requests(pending: pd.DataFrame, role: str) -> list[Request]:
    cfg = models()["rewriters"][role]
    tpl = load_prompt()
    ph = prompt_hash(tpl)
    seed = int(experiments()["seeds"]["rewrite"])
    reqs = []
    sub = pending[pending["rewrite_role"] == role]
    for r in sub.itertuples(index=False):
        for which, src in (("Cpos", r.Cpos_src), ("Cneg", r.Cneg_src)):
            h = src_hash(src)
            reqs.append(Request(
                key=f"{r.triple_id}|{which}|{h}|{ph}",
                messages=[{"role": "user", "content": tpl.replace("{text}", src)}],
                temperature=float(cfg["temperature"]), max_tokens=int(cfg["max_tokens"]), seed=seed,
                meta={"triple_id": r.triple_id, "which": which, "role": role, "hf_id": cfg["hf_id"], "src_hash": h,
                      "prompt_hash": ph},
            ))
    return reqs


def run_rewrite(pending_path: Path, role: str, base_url: str) -> Path | None:
    """Run on the GPU machine with `vllm serve <rewriter>` listening at base_url."""
    import time

    from ..io_utils import timestamped, write_jsonl

    pending = pd.read_parquet(pending_path)
    reqs = build_requests(pending, role)
    if not reqs:
        print(f"[rewrite] no pending rows for role {role}")
        return None
    cfg = models()["rewriters"][role]
    client = client_for(role, base_url=base_url, group="rewriters")
    if cfg.get("top_p") is not None:
        client.extra_body["top_p"] = float(cfg["top_p"])
    t0 = time.time()
    log_dir = PATHS.ecgerr_dir / "rewrites" / "_calls"
    # run_collect also returns rows logged by an earlier, interrupted run, so nothing is lost on resume
    got = run_collect(client, reqs, log_dir=log_dir, desc=f"rewrite[{role}]")
    out_rows = []
    for rq in reqs:
        row = got.get(rq.key)
        text = clean_rewrite(row["output"]) if row else None
        out_rows.append({"triple_id": rq.meta["triple_id"], "which": rq.meta["which"], "src_hash": rq.meta["src_hash"],
                         "prompt_hash": rq.meta["prompt_hash"], "model": cfg["hf_id"], "role": role, "output": text, "ok": bool(text)})
    out_path = timestamped(PATHS.ecgerr_dir / "rewrites")
    write_jsonl(out_path, out_rows)
    n_ok = sum(r["ok"] for r in out_rows)
    log_run(task=f"rewrite:{role}", model=cfg["hf_id"], revision=cfg.get("revision"), vllm_version=vllm_version(),
            temperature=cfg["temperature"], seed=experiments()["seeds"]["rewrite"], n_requests=len(reqs),
            seconds=round(time.time() - t0, 1), output=str(out_path), concurrency=client.concurrency,
            notes=f"ok={n_ok}/{len(out_rows)} pending={pending_path.name}")
    return out_path
