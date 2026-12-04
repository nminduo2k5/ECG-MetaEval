"""Load Hugging Face models at the commit pinned in configs/models.yaml.

vLLM servers get `--revision` from scripts/serve_vllm.sh. Models loaded in Python by name (BERTScore encoders,
extractor B base model, GREEN) would silently take the latest files instead, so they load from the local
snapshot of the pinned commit. Only PyTorch weights (safetensors, else pytorch_model*.bin) and the small
config / tokenizer files are downloaded, never TF / Flax / ONNX copies.
"""
from __future__ import annotations

import warnings

_SMALL_SUFFIXES = (".json", ".txt", ".model", ".tiktoken")
_SMALL_PREFIXES = ("tokenizer", "vocab", "merges", "sentencepiece", "special_tokens", "spiece")


def pinned(revision: str | None) -> bool:
    return bool(revision) and str(revision).strip().upper() != "TODO"


def select_files(names: list[str]) -> list[str]:
    """Files of a repo snapshot needed to load it with PyTorch (top level only)."""
    top = [n for n in names if "/" not in n]
    weights = [n for n in top if n.endswith(".safetensors") or n == "model.safetensors.index.json"]
    if not any(n.endswith(".safetensors") for n in weights):
        weights = [n for n in top if n.startswith("pytorch_model") and (n.endswith(".bin") or n.endswith(".json"))]
    small = [n for n in top if n.endswith(_SMALL_SUFFIXES) or n.lower().startswith(_SMALL_PREFIXES)]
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
