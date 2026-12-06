"""Train extractor B and the F1-ECGBERT reproduction (mục 6.3). GPU, 1-3 hours.

Training data: folds 1-8 only (never folds 9-10):
  (i)   original English PTB-XL reports (report level, label = SCP codes of the ECG)
  (ii)  12SL statements of PTB-XL+ (plan 2.3, line 172), one statement and the whole interpretation of an
        ECG, with labels from the SNOMED bridge 12SL -> SCP (data/snomed_bridge.py), never from checker A.
        Statements the bridge cannot label (ties, unmapped acronyms) are left out.
  (iii) template sentences generated from fold 1-8 structured records, with labels KNOWN to the generator
        (no bank sentences: _generated_samples renders template text only). The samples are single findings /
        comma blocks labelled by the generator (never by checker A), so B stays independent of A. The bank
        sentences are not in the training data, but their source ECGs (fold <= 8) and many 12SL statements are
        (METR-06, RULES.md §14).
Threshold per label chosen on a held-back slice of fold 8. F1 reported on fold 9 (outside the pool).

F1-ECGBERT (bản tái tạo, METR-15): ONE encoder with ONE multi-label head over the union of the 4 label groups
(not four separate classifiers as in the original paper; RULES.md §16), trained on (i) plus template-rendered
reports of fold 1-8 records. Because it learned the template wording, read it as a ceiling on the template part
(metrics/struct_rule.py note).
"""
from __future__ import annotations

import datetime as dt
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PATHS, models
from ..data import ptbxl
from ..ecgerr import render
from ..ecgerr import struct as S
from ..ecgerr.lexicon import get_lexicon


def _english_reports(db: pd.DataFrame, folds: list[int]) -> list[tuple[str, set[str]]]:
    from ..ecgerr.bank import detect_language

    out = []
    for _, r in db[db["strat_fold"].isin(folds)].iterrows():
        rep = r.get("report")           # cleaned: no annotator "Edit:" note (it names the codes)
        if r.get("report_truncated", False):
            continue                     # cut at 255 characters: the label set may name codes the text lost
        if isinstance(rep, str) and rep.strip():
            lang, p = detect_language(rep)
            if lang == "en" and p >= 0.9:
                out.append((rep, set(r["scp_codes"])))
    return out


def _generated_samples(records: list[dict], rng: random.Random, per_record: int = 2) -> list[tuple[str, set[str]]]:
    """Sentence-level samples with labels known from the generator: code mentions (pos + neg)."""
    lex = get_lexicon()
    out = []
    for rec in records:
        s = S.base_struct(rec)
        for k in range(per_record):
            st = render.Style.from_seed(rng.randrange(1 << 30))
            for f in s["findings"]:
                out.append((render._finding_text(f, st, lex) + ".", {f["code"]}))
            pos = [f for f in s["findings"] if not f.get("negated")]
            if len(pos) > 1:
                txt = ", ".join([render._finding_text(pos[0], st, lex)] + [render._finding_text(f, st, lex, cap=False) for f in pos[1:]]) + "."
                out.append((txt, {f["code"] for f in pos}))
            for sent in render._interval_sentences(s["meas"], st):
                out.append((sent, set()))
    return out


def _statements_12sl(ecg_ids: list[int]) -> list[tuple[str, set[str]]]:
    """Source (ii). [] when PTB-XL+ is not there (the run log says so)."""
    from ..data import snomed_bridge as sb

    try:
        samples, stats = sb.group_samples(ecg_ids)
    except FileNotFoundError as e:
        print(f"[cảnh báo] bỏ nguồn (ii) 12SL: {e}")
        return []
    print(f"nguồn (ii) 12SL: {stats}")
    return samples


def _head_labels(codes: set[str], statements: pd.DataFrame) -> set[str]:
    h = ptbxl.labels_for_heads({c: 100 for c in codes}, statements)
    return ({f"SUP:{x}" for x in h["superclass"]} | {f"SUB:{x}" for x in h["subclass"]}
            | {f"RHY:{x}" for x in h["rhythm"]} | {f"FORM:{x}" for x in h["form"]})


def _train(texts: list[str], labels: list[set[str]], label_names: list[str], out_dir: Path,
           val_texts: list[str], val_labels: list[set[str]], epochs: int = 4, lr: float = 3e-5,
           batch_size: int = 32, max_length: int = 256, seed: int = 0) -> dict:
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    from ..hf_pin import local_snapshot

    enc = models()["encoders"]["bert_biomed"]
    base = local_snapshot(enc["hf_id"], enc.get("revision"))     # pinned commit, not the latest files
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=len(label_names), problem_type="multi_label_classification").to(dev)
    idx = {l: i for i, l in enumerate(label_names)}

    def encode(tx, lb):
        enc = tok(tx, padding="max_length", truncation=True, max_length=max_length, return_tensors="pt")
        y = torch.zeros(len(tx), len(label_names))
        for i, s in enumerate(lb):
            for l in s:
                if l in idx:
                    y[i, idx[l]] = 1.0
        return TensorDataset(enc["input_ids"], enc["attention_mask"], y)

    dl = DataLoader(encode(texts, labels), batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * len(dl)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    model.train()
    for ep in range(epochs):
        tot = 0.0
        for ids, am, y in dl:
            ids, am, y = ids.to(dev), am.to(dev), y.to(dev)
            loss = model(input_ids=ids, attention_mask=am, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            opt.zero_grad()
            tot += float(loss)
        print(f"epoch {ep + 1}/{epochs} loss {tot / max(1, len(dl)):.4f}")
    model.eval()
    # thresholds on validation slice
    vds = encode(val_texts, val_labels)
    probs, ys = [], []
    with torch.no_grad():
        for ids, am, y in DataLoader(vds, batch_size=128):
            probs.append(torch.sigmoid(model(input_ids=ids.to(dev), attention_mask=am.to(dev)).logits).cpu().numpy())
            ys.append(y.numpy())
    P, Y = np.concatenate(probs), np.concatenate(ys)
    thr = {}
    for j, l in enumerate(label_names):
        best_t, best_f = 0.5, -1.0
        if Y[:, j].sum() == 0:
            thr[l] = 0.5
            continue
        for t in np.linspace(0.1, 0.9, 17):
            pred = P[:, j] >= t
            tp = float((pred & (Y[:, j] == 1)).sum())
            f = 2 * tp / max(1.0, pred.sum() + Y[:, j].sum())
            if f > best_f:
                best_f, best_t = f, float(t)
        thr[l] = best_t
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    (out_dir / "labels.json").write_text(json.dumps(label_names))
    (out_dir / "thresholds.json").write_text(json.dumps(thr, indent=1))
    T = np.array([thr[l] for l in label_names])
    pred = P >= T
    tp = float((pred & (Y == 1)).sum())
    micro_f1 = 2 * tp / max(1.0, float(pred.sum() + Y.sum()))
    info = {"base_model": enc["hf_id"], "base_revision": enc.get("revision"), "epochs": epochs, "lr": lr, "n_train": len(texts), "n_val": len(val_texts),
            "n_labels": len(label_names), "val_micro_f1": round(micro_f1, 4),
            "created": dt.datetime.now().isoformat(timespec="seconds"), "seed": seed}
    (out_dir / "train_info.json").write_text(json.dumps(info, indent=1))
    return info


def train_all(records_by_id: dict[int, dict], epochs: int = 4, seed: int = 0) -> dict:
    db = ptbxl.load_database()
    st = ptbxl.load_scp_statements()
    rng = random.Random(seed)
    train_folds, val_fold = [1, 2, 3, 4, 5, 6, 7, 8], 8
    rec_train = [r for r in records_by_id.values() if r["strat_fold"] in train_folds]
    # hold back 20% of fold-8 ECGs for threshold selection
    f8 = sorted(r["ecg_id"] for r in rec_train if r["strat_fold"] == val_fold)
    rng.shuffle(f8)
    val_ids = set(f8[: len(f8) // 5])
    rep = _english_reports(db.drop(index=list(val_ids), errors="ignore"), train_folds)
    rep_val = _english_reports(db.loc[db.index.isin(val_ids)], [val_fold])
    gen = _generated_samples([r for r in rec_train if r["ecg_id"] not in val_ids], rng)
    gen_val = _generated_samples([r for r in rec_train if r["ecg_id"] in val_ids], rng, per_record=1)
    train_ids = [int(i) for i in db.index[db["strat_fold"].isin(train_folds)] if i not in val_ids]
    sl = _statements_12sl(train_ids)
    seen = {t for t, _ in sl}
    sl_val = [s for s in _statements_12sl(sorted(val_ids)) if s[0] not in seen]   # texts repeat across ECGs

    codes = sorted(get_lexicon().codes)
    # ---- extractor B (mention detector)
    tr, va = rep + sl + gen, rep_val + sl_val + gen_val
    info_b = _train([t for t, _ in tr], [l for _, l in tr], codes, PATHS.checkpoints_dir / "extractor_b",
                    [t for t, _ in va], [l for _, l in va], epochs=epochs, seed=seed)
    info_b["n_by_source"] = {"ptbxl_reports": len(rep), "12sl_snomed": len(sl), "generated": len(gen)}
    # ---- F1-ECGBERT reproduction (one encoder, one multi-label head over the union of 4 label groups; report
    # level, positive codes only)
    def reports_from_records(recs):
        out = []
        for r in recs:
            s = S.base_struct(r, add_default_negative=False)
            out.append((render.render(s, rng.randrange(1 << 30)), {f["code"] for f in s["findings"]}))
        return out

    hr = rep + reports_from_records([r for r in rec_train if r["ecg_id"] not in val_ids])
    hv = rep_val + reports_from_records([r for r in rec_train if r["ecg_id"] in val_ids])
    head_names = sorted({l for _, c in hr for l in _head_labels(c, st)})
    info_h = _train([t for t, _ in hr], [_head_labels(c, st) for _, c in hr], head_names,
                    PATHS.checkpoints_dir / "f1_ecgbert_repro",
                    [t for t, _ in hv], [_head_labels(c, st) for _, c in hv], epochs=epochs, seed=seed)
    return {"extractor_b": info_b, "f1_ecgbert_repro": info_h}


def evaluate_fold9(records_by_id: dict[int, dict], pool_ids: set[int]) -> pd.DataFrame:
    """Report-level F1 of B on fold-9 English reports and on template reports outside the pool, plus the F1 on
    the bank sentences (ecgerr/bank.parquet after the manual review) for comparison (bank_sentence_f1)."""
    from ..metrics.label_f1 import set_f1
    from .model import load_extractor_b

    db = ptbxl.load_database()
    b = load_extractor_b()
    rows = []
    sub = db[(db["strat_fold"] == 9) & (~db.index.isin(pool_ids))]
    rep = _english_reports(sub, [9])
    if rep:
        preds = b.extract([t for t, _ in rep])
        f1s = [set_f1({c for c, (_, n) in p.items() if not n}, gold) for p, (_, gold) in zip(preds, rep)]
        rows.append({"eval": "fold9_english_reports", "n": len(rep), "mean_f1": float(np.mean(f1s))})
    recs = [r for r in records_by_id.values() if r["strat_fold"] == 9 and r["ecg_id"] not in pool_ids]
    if recs:
        texts, gold = [], []
        for r in recs:
            s = S.base_struct(r)
            texts.append(render.render(s, r["ecg_id"]))
            gold.append({(f"NEG:{f['code']}" if f.get("negated") else f["code"]) for f in s["findings"]})
        preds = b.extract_labels(texts)
        rows.append({"eval": "fold9_template_reports", "n": len(texts),
                     "mean_f1": float(np.mean([set_f1(p, g) for p, g in zip(preds, gold)]))})
    bank_path = PATHS.ecgerr_dir / "bank.parquet"
    if bank_path.exists():
        from ..ecgerr.bank import apply_review

        row = bank_sentence_f1(b, apply_review(pd.read_parquet(bank_path)))
        if row:
            rows.append(row)
    out = pd.DataFrame(rows)
    PATHS.tables_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(PATHS.tables_dir / "extractor_b_fold9.csv", index=False)
    return out


def bank_sentence_f1(b, bank: pd.DataFrame) -> dict | None:
    """F1 of B on the bank sentences, shown next to fold 9 (quyết định 5 / METR-06, thầy duyệt 06/12/2026: the
    bank comes from folds 1-8, the same sources B was trained on, so a clearly higher F1 than on fold 9 means B
    has an easier time on the bank part). Gold label of a sentence = its code, 'NEG:'-prefixed when negated."""
    from ..metrics.label_f1 import set_f1

    if bank is None or bank.empty:
        return None
    texts = bank["sentence"].astype(str).tolist()
    gold = [{f"NEG:{c}" if bool(n) else str(c)} for c, n in zip(bank["code"], bank["negated"])]
    preds = b.extract_labels(texts)
    f1s = [set_f1(p, g) for p, g in zip(preds, gold)]
    return {"eval": "bank_sentences", "n": len(texts), "mean_f1": float(np.mean(f1s)),
            "exact_match": float(np.mean([p == g for p, g in zip(preds, gold)]))}
