"""E7 / E9 report generation (luồng B, 🖥️). Three models x 1.000 ECG fold 10 x conditions:
    real    : the ECG itself
    zeroed  : signal multiplied by 0 (flat lines)
    swap    : the ECG of another patient (splits/e7_swap.csv)
plus a fixed template "Sinus rhythm. Normal ECG." that needs no model (added in pairs.py).
Run E9's 100 ECGs FIRST (condition real) so the medical student can start on 08/12.

Adapters
    openai_vision : the model is served by `vllm serve` with an OpenAI-compatible vision endpoint;
                    the ECG image is sent as a base64 data URL with the model's own prompt.
    command       : a shell command template from the model's own repo, e.g.
                    "python infer.py --image {image} --signal {signal} --out {out}"; reads {out}.
Every generation is logged (prompt, output, model, revision, seed) to outputs/generation/raw/.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PATHS, experiments, models
from ..io_utils import log_run, read_jsonl_dir, timestamped, write_jsonl


def condition_signal(ecg_id: int, condition: str, swap_map: dict[int, int], fs: int) -> tuple[np.ndarray, dict, int]:
    from ..data.ptbxl import load_signal

    src = swap_map[ecg_id] if condition == "swap" else ecg_id
    sig, meta = load_signal(src, fs)
    if condition == "zeroed":
        sig = np.zeros_like(sig)
    return sig, meta, src


def prepare_inputs(ecg_ids: list[int], conditions: list[str], fs: int = 500) -> pd.DataFrame:
    """Write image (PNG, the project's own plot) + signal (NPY) for every ECG x condition; return the manifest.
    Only for a model without a plotting script of its own (no `render` in configs/models.yaml)."""
    from .inputs import sha256_file
    from .plot_ecg import plot_12lead

    swap = pd.read_csv(PATHS.splits_dir / "e7_swap.csv").set_index("ecg_id")["swap_ecg_id"].to_dict()
    root = PATHS.generation_dir / "inputs"
    rows = []
    for eid in ecg_ids:
        for cond in conditions:
            img = root / cond / f"{eid}.png"
            npy = root / cond / f"{eid}.npy"
            if not img.exists() or not npy.exists():
                sig, meta, src = condition_signal(int(eid), cond, swap, fs)
                npy.parent.mkdir(parents=True, exist_ok=True)
                np.save(npy, sig)
                plot_12lead(sig, meta["fs"], meta["sig_name"], img)
            else:
                src = swap.get(eid, eid) if cond == "swap" else eid
            rows.append({"ecg_id": int(eid), "condition": cond, "source_ecg_id": int(src), "image": str(img),
                         "image_sha256": sha256_file(img), "signal": str(npy), "signal_sha256": sha256_file(npy)})
    man = pd.DataFrame(rows)
    man.to_csv(root / "manifest.csv", index=False)
    return man


def prepare_model_inputs(model_key: str, ecg_ids: list[int], conditions: list[str]) -> pd.DataFrame:
    """The model's own inputs: images from its render profile (+ WFDB record) when it has one (inputs.py),
    otherwise the project's plot + NPY signal."""
    cfg = models()["report_generators"][model_key]
    if cfg.get("render"):
        from .inputs import model_manifest

        return model_manifest(model_key, ecg_ids, conditions)
    return prepare_inputs(ecg_ids, conditions, fs=int(cfg.get("sampling_rate", 500)))


def _image_b64(path: str) -> str:
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def generate_openai_vision(model_key: str, manifest: pd.DataFrame, base_url: str, max_tokens: int = 768) -> Path | None:
    import asyncio

    from openai import AsyncOpenAI

    cfg = models()["report_generators"][model_key]
    log_dir = PATHS.generation_dir / "raw" / model_key
    done = {(r["ecg_id"], r["condition"]) for r in read_jsonl_dir(log_dir) if r.get("ok")}
    todo = manifest[[(e, c) not in done for e, c in zip(manifest["ecg_id"], manifest["condition"])]]
    if todo.empty:
        return None
    out_path = timestamped(log_dir)
    client = AsyncOpenAI(base_url=base_url, api_key="EMPTY")
    sem = asyncio.Semaphore(models()["vllm_defaults"]["concurrency"])
    served: dict[str, str] = {}

    async def one(r):
        async with sem:
            t0 = time.perf_counter()
            msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _image_b64(r.image)}},
                                                 {"type": "text", "text": cfg["prompt"]}]}]
            try:
                resp = await client.chat.completions.create(model=served["id"], messages=msgs, temperature=0.0,
                                                            max_tokens=max_tokens, seed=0)
                txt, ok, err = resp.choices[0].message.content, True, None
            except Exception as e:
                txt, ok, err = None, False, str(e)
            return {"ecg_id": int(r.ecg_id), "condition": r.condition, "source_ecg_id": int(r.source_ecg_id),
                    "model": model_key, "hf_id": cfg["hf_id"], "revision": cfg.get("revision"), "prompt": cfg["prompt"],
                    "text": txt, "ok": ok, "error": err, "latency_s": time.perf_counter() - t0, "seed": 0, "temperature": 0.0}

    async def main():
        served["id"] = (await client.models.list()).data[0].id
        tasks = [one(r) for r in todo.itertuples(index=False)]
        buf = []
        for fut in asyncio.as_completed(tasks):
            buf.append(await fut)
            if len(buf) >= 50:
                write_jsonl(out_path, buf)
                buf.clear()
        if buf:
            write_jsonl(out_path, buf)

    t0 = time.time()
    asyncio.run(main())
    log_run(task=f"generate:{model_key}", model=cfg["hf_id"], revision=cfg.get("revision"), temperature=0.0, seed=0,
            n_requests=len(todo), seconds=round(time.time() - t0, 1), output=str(out_path))
    return out_path


GENERATION_KEYS = ("prompt", "system_prompt", "conv_template", "decoding")


def _q(s: str) -> str:
    """Quote one argument for the shell that runs the command (sh on Colab/Kaggle, cmd.exe on Windows)."""
    return subprocess.list2cmdline([s]) if os.name == "nt" else shlex.quote(s)


def generation_settings(cfg: dict) -> dict:
    """What the model's own inference code must use (configs/models.yaml); logged with every report."""
    return {k: cfg[k] for k in GENERATION_KEYS if k in cfg}


def input_id(cfg: dict, row) -> str:
    """Identity of what the model receives: model, revision, its code commit, generation settings and the sha256 of
    each input it reads (configs/models.yaml `inputs`). Decoding is greedy, so an identical input gets the logged
    report of its first run instead of a new model call (swap = the partner's real input; zeroed = one zero
    record). An input without a sha256 falls back to its path, which never merges two different files."""
    uses = cfg.get("inputs", ["image", "signal"])
    parts = []
    for name, field in (("image", "image"), ("signal", "signal"), ("wfdb", "wfdb")):
        if name in uses:
            parts.append(getattr(row, f"{field}_sha256", None) or f"path:{getattr(row, field, '')}")
    payload = [cfg.get("hf_id"), cfg.get("revision"), cfg.get("repo_commit"), generation_settings(cfg), parts]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def _ref(row: dict) -> dict:
    return {"ecg_id": row["ecg_id"], "condition": row["condition"], "batch": row.get("batch")}


def generate_command(model_key: str, manifest: pd.DataFrame, command: str, poll_s: float = 5.0) -> Path | None:
    """Run the model's own inference code through a shell command template.

    Batch template (contains {manifest}): ONE process for every pending input, so the model loads once.
        The process reads the JSONL manifest, one item per line
            {"key", "ecg_id", "condition", "source_ecg_id", "image", "signal", "wfdb", "input_id", "out",
             "generation": {...}}
        and for each item writes the report to out + ".part", then renames it to out (os.replace).
        Each finished item is logged while the process runs, so after a crash a rerun only does the rest.
        {log} is the process's own log file.
    Per-item template ({image} {signal} {wfdb} {out} {prompt}): one process per input (the model loads every time).
    Items whose input was already answered (same input_id, see input_id()) are logged with the earlier report and a
    `reused_from` pointer; identical inputs inside one run are sent to the model once."""
    cfg = models()["report_generators"][model_key]
    log_dir = PATHS.generation_dir / "raw" / model_key
    logged = [r for r in read_jsonl_dir(log_dir) if r.get("ok")]
    done = {(r["ecg_id"], r["condition"]) for r in logged}
    answered: dict[str, dict] = {}
    for r in logged:
        if r.get("input_id"):
            answered.setdefault(r["input_id"], r)
    man = manifest.copy()
    man["input_id"] = [input_id(cfg, r) for r in man.itertuples(index=False)]
    todo = man[[(e, c) not in done for e, c in zip(man["ecg_id"], man["condition"])]]
    if todo.empty:
        return None
    out_path = timestamped(log_dir)
    batch = PATHS.generation_dir / "tmp" / model_key / out_path.stem   # fresh folder: never reuses old outputs
    batch.mkdir(parents=True, exist_ok=True)
    gen = generation_settings(cfg)
    base = {"model": model_key, "hf_id": cfg["hf_id"], "revision": cfg.get("revision"),
            "repo_commit": cfg.get("repo_commit"), "prompt": cfg.get("prompt"), "generation": gen,
            "batch": out_path.stem}
    t0 = time.time()
    cached = todo[todo["input_id"].isin(answered)]
    if len(cached):
        write_jsonl(out_path, [_item_row(r, base, answered[r.input_id].get("command"), answered[r.input_id]["text"],
                                         None, reused_from=_ref(answered[r.input_id]))
                               for r in cached.itertuples(index=False)])
    rest = todo[~todo["input_id"].isin(answered)]
    groups = [g for _, g in rest.groupby("input_id", sort=False)]
    n_calls, mode = 0, "none"
    if groups:
        if "{manifest}" in command:
            n_calls, mode = _run_batch(groups, command, batch, base, out_path, poll_s), "batch"
        else:
            n_calls, mode = _run_per_item(groups, command, batch, base, out_path), "per_item"
    log_run(task=f"generate:{model_key}", model=cfg["hf_id"], revision=cfg.get("revision"), n_requests=n_calls,
            seconds=round(time.time() - t0, 1), output=str(out_path),
            notes=f"{mode} command={command}; items={len(todo)}, model calls={n_calls}, "
                  f"reused from earlier runs={len(cached)}, reused within this run={len(rest) - n_calls}")
    return out_path


def _item_row(r, base: dict, cmd: str | None, text: str | None, error: str | None,
              reused_from: dict | None = None) -> dict:
    ok = bool(text and text.strip())
    return {"ecg_id": int(r.ecg_id), "condition": r.condition, "source_ecg_id": int(r.source_ecg_id), **base,
            "image": getattr(r, "image", None), "image_sha256": getattr(r, "image_sha256", None),
            "signal_sha256": getattr(r, "signal_sha256", None) or None, "wfdb": getattr(r, "wfdb", None) or None,
            "wfdb_sha256": getattr(r, "wfdb_sha256", None) or None,
            "input_id": r.input_id, "reused_from": reused_from, "command": cmd, "text": text if ok else None,
            "ok": ok, "error": None if ok else (error or "empty output")}


def _group_rows(g: pd.DataFrame, base: dict, cmd: str, text: str | None, error: str | None) -> list[dict]:
    """Log rows for every item of one input: the first item is the model call, the others reuse its report."""
    rows = list(g.itertuples(index=False))
    first = rows[0]
    out = [_item_row(first, base, cmd, text, error)]
    ref = {"ecg_id": int(first.ecg_id), "condition": first.condition, "batch": base["batch"]}
    out += [_item_row(r, base, cmd, text, error, reused_from=ref if text and text.strip() else None) for r in rows[1:]]
    return out


def _run_batch(groups: list[pd.DataFrame], command: str, batch: Path, base: dict, out_path: Path,
               poll_s: float) -> int:
    items = {}
    with open(batch / "manifest.jsonl", "w", encoding="utf-8") as fh:
        for g in groups:
            r = next(g.itertuples(index=False))
            key = f"{r.condition}_{int(r.ecg_id)}"
            out = batch / f"{key}.txt"
            items[key] = (g, out)
            fh.write(json.dumps({"key": key, "ecg_id": int(r.ecg_id), "condition": r.condition,
                                 "source_ecg_id": int(r.source_ecg_id), "image": getattr(r, "image", "") or "",
                                 "signal": getattr(r, "signal", "") or "", "wfdb": getattr(r, "wfdb", "") or "",
                                 "input_id": r.input_id, "out": str(out), "generation": base["generation"]},
                                ensure_ascii=False) + "\n")
    proc_log = batch / "process.log"
    cmd = command.format(manifest=_q(str(batch / "manifest.jsonl")), log=_q(str(proc_log)))
    pending = dict(items)

    def sweep() -> None:
        for key, (g, out) in list(pending.items()):
            if out.exists():
                write_jsonl(out_path, _group_rows(g, base, cmd, out.read_text(encoding="utf-8"), None))
                del pending[key]

    with open(proc_log, "a", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT, text=True)
        try:
            while p.poll() is None:
                sweep()
                time.sleep(poll_s)
        finally:
            if p.poll() is None:      # interrupted: stop the model process, keep what is logged
                p.terminate()
                p.wait()
    sweep()
    tail = proc_log.read_text(encoding="utf-8", errors="replace")[-2000:]
    for g, _ in pending.values():
        write_jsonl(out_path, _group_rows(g, base, cmd, None, f"exit {p.returncode}, no output. Log tail: {tail}"))
    return len(items)


def _run_per_item(groups: list[pd.DataFrame], command: str, batch: Path, base: dict, out_path: Path) -> int:
    for g in groups:
        r = next(g.itertuples(index=False))
        out = batch / f"{r.condition}_{r.ecg_id}.txt"
        cmd = command.format(image=_q(str(getattr(r, "image", "") or "")), signal=_q(str(getattr(r, "signal", "") or "")),
                             wfdb=_q(str(getattr(r, "wfdb", "") or "")), out=_q(str(out)),
                             prompt=_q(str(base.get("prompt") or "")))
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        text = out.read_text(encoding="utf-8") if p.returncode == 0 and out.exists() else None
        write_jsonl(out_path, _group_rows(g, base, cmd, text, p.stderr[-2000:]))
    return len(groups)


REPORT_PARTS = ("full", "after_think")


def report_text(text: str, part: str = "full") -> tuple[str | None, str]:
    """The part of a generator's output that is scored as its report (configs/models.yaml report_part).
    full        : the whole output (PULSE, GEM: free prose)
    after_think : reasoning models (ECG-R1): the text after </think>, i.e. the summary and the <answer> labels,
                  with the <answer> tags removed; an output that never closes </think> (a loop that hit
                  max_new_tokens) has no report. The full output stays in the raw log and in text_full."""
    t = (text or "").strip()
    if part == "full":
        return (t or None), ("ok" if t else "empty")
    if part != "after_think":
        raise ValueError(f"report_part {part!r} not in {REPORT_PARTS}")
    if "</think>" not in t:
        return None, "no_think_close"
    body = t.split("</think>", 1)[1].replace("<answer>", "").replace("</answer>", "").strip()
    return (body or None), ("ok" if body else "empty_after_think")


def collect_reports(model_keys: list[str], references: dict[int, str]) -> pd.DataFrame:
    """Merge logged generations into outputs/generation/reports.parquet (latest OK row per key). `text` is the
    scored report (report_text); outputs without one are listed in reports_unusable.csv, not dropped silently."""
    e7 = pd.read_csv(PATHS.splits_dir / "e7.csv").set_index("ecg_id")
    gens = models()["report_generators"]
    rows = {}
    for m in model_keys:
        for r in read_jsonl_dir(PATHS.generation_dir / "raw" / m):
            if r.get("ok") and r.get("text"):
                rows[(m, r["ecg_id"], r["condition"])] = r
    out, bad = [], []
    for (m, eid, cond), r in rows.items():
        part = gens.get(m, {}).get("report_part", "full")
        text, status = report_text(r["text"], part)
        row = {"ecg_id": eid, "patient_id": int(e7.at[eid, "patient_id"]), "split": e7.at[eid, "split"],
               "model": m, "condition": cond, "text": text, "text_full": r["text"].strip(), "report_part": part,
               "reused_from": json.dumps(r["reused_from"]) if r.get("reused_from") else None,
               "reference": references[eid]}
        (out if text is not None else bad).append({**row, "status": status})
    df = pd.DataFrame(out)
    df.to_parquet(PATHS.generation_dir / "reports.parquet", index=False)
    pd.DataFrame(bad, columns=["ecg_id", "model", "condition", "status", "text_full"]).to_csv(
        PATHS.generation_dir / "reports_unusable.csv", index=False)
    return df


def reference_reports(records: dict[int, dict], ecg_ids: list[int]) -> dict[int, str]:
    """R for E7/E9 (configs/experiments.yaml e7.reference): English template of the ECG's own SCP codes and
    measurements, style A keyed by ecg_id (same procedure as ECGErr R)."""
    from ..ecgerr import render
    from ..ecgerr import struct as S

    mode = experiments()["e7"]["reference"]
    out = {}
    for eid in ecg_ids:
        rec = records[int(eid)]
        if mode == "original_english" and isinstance(rec.get("report"), str):
            out[int(eid)] = rec["report"]
        else:
            # RULES.md mục 14.11: codes + measurements only (no default "No ST elevation")
            out[int(eid)] = render.render(S.base_struct(rec, add_default_negative=False),
                                          render.Style.from_seed(int(eid) * 7919 + 1))
    return out
