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
import json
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
    """Write image (PNG) + signal (NPY) for every ECG x condition; return the manifest."""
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
            rows.append({"ecg_id": int(eid), "condition": cond, "source_ecg_id": int(src), "image": str(img), "signal": str(npy)})
    man = pd.DataFrame(rows)
    man.to_csv(root / "manifest.csv", index=False)
    return man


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


def generate_command(model_key: str, manifest: pd.DataFrame, command: str) -> Path | None:
    """command template placeholders: {image} {signal} {out} {prompt}"""
    cfg = models()["report_generators"][model_key]
    log_dir = PATHS.generation_dir / "raw" / model_key
    done = {(r["ecg_id"], r["condition"]) for r in read_jsonl_dir(log_dir) if r.get("ok")}
    out_path = timestamped(log_dir)
    tmp = PATHS.generation_dir / "tmp" / model_key
    tmp.mkdir(parents=True, exist_ok=True)
    n = 0
    t0 = time.time()
    for r in manifest.itertuples(index=False):
        if (r.ecg_id, r.condition) in done:
            continue
        out = tmp / f"{r.condition}_{r.ecg_id}.txt"
        cmd = command.format(image=shlex.quote(r.image), signal=shlex.quote(r.signal), out=shlex.quote(str(out)),
                             prompt=shlex.quote(str(cfg.get("prompt", ""))))
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        ok = p.returncode == 0 and out.exists()
        write_jsonl(out_path, [{"ecg_id": int(r.ecg_id), "condition": r.condition, "source_ecg_id": int(r.source_ecg_id),
                                "model": model_key, "hf_id": cfg["hf_id"], "revision": cfg.get("revision"),
                                "prompt": cfg.get("prompt"), "command": cmd, "text": out.read_text(encoding="utf-8") if ok else None,
                                "ok": ok, "error": None if ok else p.stderr[-2000:]}])
        n += 1
    log_run(task=f"generate:{model_key}", model=cfg["hf_id"], revision=cfg.get("revision"), n_requests=n,
            seconds=round(time.time() - t0, 1), output=str(out_path), notes=f"command={command}")
    return out_path


def collect_reports(model_keys: list[str], references: dict[int, str]) -> pd.DataFrame:
    """Merge logged generations into outputs/generation/reports.parquet (latest OK row per key)."""
    e7 = pd.read_csv(PATHS.splits_dir / "e7.csv").set_index("ecg_id")
    rows = {}
    for m in model_keys:
        for r in read_jsonl_dir(PATHS.generation_dir / "raw" / m):
            if r.get("ok") and r.get("text"):
                rows[(m, r["ecg_id"], r["condition"])] = r
    out = []
    for (m, eid, cond), r in rows.items():
        out.append({"ecg_id": eid, "patient_id": int(e7.at[eid, "patient_id"]), "split": e7.at[eid, "split"],
                    "model": m, "condition": cond, "text": r["text"].strip(), "reference": references[eid]})
    df = pd.DataFrame(out)
    df.to_parquet(PATHS.generation_dir / "reports.parquet", index=False)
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
