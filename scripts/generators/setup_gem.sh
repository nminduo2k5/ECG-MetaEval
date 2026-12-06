#!/usr/bin/env bash
# GEM with the authors' code (github.com/lanxiang1017/GEM): venv Python 3.10 with the repo's pins.
#   WORK=/content bash scripts/generators/setup_gem.sh
# GPU: one T4 holds one fp16 copy (about 1 GiB spare); Kaggle 2xT4 runs two copies (--gpus 0,1).
# Run:
#   GEN_COMMAND_GEM="$WORK/venv-gem/bin/python scripts/generators/gem.py --manifest {manifest} \
#       --repo $WORK/GEM --model-dir $WORK/models/GEM --gpus 0,1" GENERATORS=GEM bash scripts/gpu_queue_B.sh 1
# ECG-CoCa: by default a stand-in rebuilt from GEM's own shard (coca_standin.py, RULES.md quyết định 27). To use
# the authors' Drive file instead, put it at $COCA_PT before running (it is a pickle: open it with
# torch.load(..., weights_only=True) in a throw-away runtime first).
source "$(dirname "$0")/_setup_lib.sh"
VENV=${GEM_VENV:-$WORK/venv-gem}
PY=$VENV/bin/python
REPO=$WORK/GEM
MODEL=$WORK/models/GEM                                # the folder name must contain 'gem' and not 'qwen'
COMMIT=c8a580faae819c57c008e94fa080f5d3c6881769       # configs/models.yaml repo_commit
REV=69ae5d620e7bbca8c9c6e76d0f75ae160ac137fa          # configs/models.yaml revision
CLIP_SHA=ce19dc912ca5cd21c8a653c79e251e808ccabcd1     # loaded by name when the image tower is built
MEDCPT_SHA=d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc   # built by open_clip with ECG-CoCa, then discarded
COCA_PT=${COCA_PT:-$REPO/ecg_coca/open_clip/checkpoint/cpt_wfep_epoch_20_from_shard.pt}

make_venv "$VENV"
clone_at https://github.com/lanxiang1017/GEM "$REPO" "$COMMIT"
# pyproject pins (torch 2.1.2, transformers 4.37.2, ...) + setup.sh extras (ftfy, wfdb, peft 0.10.0); no [train],
# no flash-attn (not on T4); numpy<2 and protobuf as for PULSE
uv pip install -q --python "$PY" -e "$REPO" "numpy==1.26.4" "peft==0.10.0" ftfy "wfdb==4.1.2" \
  "protobuf>=4.21,<5" "huggingface_hub>=0.19.3,<1.0" safetensors
hf_local "$PY" LANSG/GEM "$REV" "$MODEL"
if [ ! -f "$COCA_PT" ]; then
  "$PY" "$(dirname "$0")/coca_standin.py" --model-dir "$MODEL" --prefix model.ecg_tower.ecg_tower. --out "$COCA_PT"
fi
# config.json holds a placeholder path for the ECG tower (README L142): point it at the checkpoint
"$PY" - "$MODEL/config.json" "$COCA_PT" << 'PY'
import json, sys
p, pt = sys.argv[1], sys.argv[2]
c = json.load(open(p))
c["mm_ecg_tower"] = pt
json.dump(c, open(p, "w"), indent=2)
print("mm_ecg_tower ->", pt)
PY
hf_cache_main "$PY" openai/clip-vit-large-patch14-336 "$CLIP_SHA" config.json preprocessor_config.json pytorch_model.bin
hf_cache_main "$PY" ncbi/MedCPT-Query-Encoder "$MEDCPT_SHA"
(cd "$REPO" && PYTHONPATH="$REPO" "$PY" -c "import llava.model, ecg_coca.training; print('GEM code imports')")
gpu_smoke "$PY"
freeze "$PY" gem
