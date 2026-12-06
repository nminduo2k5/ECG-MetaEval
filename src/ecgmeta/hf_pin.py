"""Load Hugging Face models at the commit pinned in configs/models.yaml.

vLLM servers get `--revision` from scripts/serve_vllm.sh. Models loaded in Python by name (BERTScore encoders,
extractor B base model, GREEN, CRIMSON) would silently take the latest files instead, so they load from the local
snapshot of the pinned commit. Only PyTorch weights and the small config / tokenizer / chat-template files are
downloaded, never TF / Flax / ONNX copies:
  * a single consolidated `model.safetensors` is taken alone. Transformers prefers it anyway, and an index next to
    it may name shards that do not exist (rajpurkarlab/medgemma-4b-it-crimson); vLLM would then find no weights;
  * otherwise every top-level `*.safetensors` + its index, else `pytorch_model*.bin` + index.
"""
from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

_SMALL_SUFFIXES = (".json", ".txt", ".model", ".tiktoken", ".jinja")
_SMALL_PREFIXES = ("tokenizer", "vocab", "merges", "sentencepiece", "special_tokens", "spiece")
_INDEX = "model.safetensors.index.json"


def pinned(revision: str | None) -> bool:
    return bool(revision) and str(revision).strip().upper() != "TODO"


def select_files(names: list[str]) -> list[str]:
    """Files of a repo snapshot needed to load it with PyTorch (top level only)."""
    top = [n for n in names if "/" not in n]
    if "model.safetensors" in top:
        weights = ["model.safetensors"]
    else:
        weights = [n for n in top if n.endswith(".safetensors") or n == _INDEX]
        if not any(n.endswith(".safetensors") for n in weights):
            weights = [n for n in top if n.startswith("pytorch_model") and (n.endswith(".bin") or n.endswith(".json"))]
    small = [n for n in top if n.endswith(_SMALL_SUFFIXES) or n.lower().startswith(_SMALL_PREFIXES)]
    if "model.safetensors" in top:
        small = [n for n in small if n != _INDEX]
    return sorted(set(weights) | set(small))


def local_snapshot(hf_id: str, revision: str | None) -> str:
    """Local directory of `hf_id` at commit `revision` (downloaded once into the HF cache). Without a pinned
    revision it returns `hf_id` itself and warns: the run is then logged with revision TODO."""
    if not pinned(revision):
        warnings.warn(f"{hf_id}: no revision pinned in configs/models.yaml, loading the latest files", stacklevel=2)
        return hf_id
    from huggingface_hub import HfApi, snapshot_download

    names = [s.rfilename for s in HfApi().model_info(hf_id, revision=revision, files_metadata=False).siblings or []]
    return snapshot_download(repo_id=hf_id, revision=revision, allow_patterns=select_files(names))


def vllm_ready_dir(path: str) -> str:
    """A directory vLLM can load. When a consolidated model.safetensors sits next to model.safetensors.index.json
    (e.g. a snapshot downloaded earlier without our file filter), vLLM trusts the index and finds no weights; a
    sibling directory of symlinks without the index is returned instead (what CRIMSON's resolve_model_for_vllm
    does). Other directories are returned unchanged."""
    p = Path(path)
    if not (p.is_dir() and (p / "model.safetensors").exists() and (p / _INDEX).exists()):
        return str(p)
    clean = Path(tempfile.gettempdir()) / "ecgmeta-vllm" / f"{p.parent.parent.name}--{p.name}"
    clean.mkdir(parents=True, exist_ok=True)
    for e in p.iterdir():
        if e.name == _INDEX:
            continue
        dst, target = clean / e.name, e.resolve()
        if dst.is_symlink() and dst.resolve() != target:  # left by another snapshot (or broken)
            dst.unlink()
        if not dst.is_symlink():
            dst.symlink_to(target)
    return str(clean)
