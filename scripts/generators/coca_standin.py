"""Stand-in for the ECG-CoCa checkpoint cpt_wfep_epoch_20.pt, rebuilt from the generator's own safetensors.

GEM and ECG-R1 build their ECG tower from cpt_wfep_epoch_20.pt (a strict load of the 'module.ecg.*' keys of
checkpoint['state_dict']) and then from_pretrained overwrites every tower tensor with the copy stored in the model's
safetensors. The .pt therefore only has to exist and load strictly; its values never reach the outputs. The original
file is a pickle (torch.load(weights_only=False)) in a Google Drive folder with no stated licence, so by default we
write a stand-in holding exactly the shard's tower tensors:

    GEM    : prefix model.ecg_tower.ecg_tower.  (152 tensors, model-00003-of-00003.safetensors)
    ECG-R1 : prefix model.ecg_tower.            (152 tensors, model-00004-of-00004.safetensors)

    python scripts/generators/coca_standin.py --model-dir /content/models/GEM --prefix model.ecg_tower.ecg_tower. \
        --out /content/GEM/ecg_coca/open_clip/checkpoint/cpt_wfep_epoch_20_from_shard.pt

A strict-load mismatch (a key the original has and the shard lacks) fails loudly at model load, never silently.
This is a procedural deviation (RULES.md quyết định 27); the sha256 of the stand-in is printed and logged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="local snapshot with model.safetensors.index.json")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", type=int, default=152, help="number of tower tensors expected")
    a = ap.parse_args()

    import torch
    from safetensors import safe_open

    model_dir = Path(a.model_dir)
    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    keys = sorted(k for k in index["weight_map"] if k.startswith(a.prefix))
    if len(keys) != a.expect:
        raise SystemExit(f"{len(keys)} tensors start with {a.prefix!r}, expected {a.expect}")
    state = {}
    for shard in sorted({index["weight_map"][k] for k in keys}):
        with safe_open(str(model_dir / shard), "pt") as f:
            for k in f.keys():
                if k.startswith(a.prefix):
                    state["module.ecg." + k[len(a.prefix):]] = f.get_tensor(k).float()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state, "note": f"stand-in rebuilt from {model_dir.name} safetensors ({a.prefix})"}, out)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    (out.parent / f"{out.name}.json").write_text(json.dumps({"keys": len(state), "prefix": a.prefix,
                                                             "source": str(model_dir), "sha256": sha}, indent=1))
    print(f"{out}: {len(state)} tensors, sha256 {sha}")


if __name__ == "__main__":
    main()
