#!/usr/bin/env bash
# ECG-R1-8B with the authors' code (github.com/PKUDigitalHealth/ECG-R1 and its vendored, modified ms-swift 3.9.0):
# venv Python 3.10, torch 2.8.0 (the torch of the repo's vllm pin), swift installed with --no-deps.
#   WORK=/content bash scripts/generators/setup_ecg_r1.sh
# GPU: Kaggle 2xT4 fp16 (one process, model split over both), Colab L4 / A100 bf16 (--dtype bfloat16).
# Run:
#   GEN_COMMAND_ECG_R1_8B="$WORK/venv-ecgr1/bin/python scripts/generators/ecg_r1.py --manifest {manifest} \
#       --repo $WORK/ECG-R1 --dtype float16" GENERATORS=ECG-R1-8B bash scripts/gpu_queue_B.sh 1
# NEVER install upstream ms-swift: it drops objects.ecg without an error and the run becomes image-only.
source "$(dirname "$0")/_setup_lib.sh"
VENV=${ECGR1_VENV:-$WORK/venv-ecgr1}
PY=$VENV/bin/python
REPO=$WORK/ECG-R1
COMMIT=1c5487801d3f131364a27f54a43ca94c5d81c5af       # configs/models.yaml repo_commit
REV=f9257759e2e3d6b1864c2e1af4dfaa8e96eb84ea          # configs/models.yaml revision
MEDCPT_SHA=d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc
COCA_PT=$REPO/ecg_coca/checkpoint/cpt_wfep_epoch_20.pt  # the relative path stored in config.json

make_venv "$VENV"
uv pip install -q --python "$PY" torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
echo "torch==2.8.0" > "$WORK/ecgr1_constraints.txt"
clone_at https://github.com/PKUDigitalHealth/ECG-R1 "$REPO" "$COMMIT"
uv pip install -q --python "$PY" --no-deps -e "$REPO"
# repo framework requirements, with the newest releases inside its ranges (frozen after the first good run)
uv pip install -q --python "$PY" -c "$WORK/ecgr1_constraints.txt" -r "$REPO/requirements/framework.txt" \
  transformers==4.57.1 tokenizers==0.22.1 datasets==3.6.0 peft==0.17.1 trl==0.23.1 accelerate==1.10.1 \
  huggingface_hub==0.35.3 modelscope==1.31.0 qwen_vl_utils==0.0.14 wfdb==4.3.0 ftfy regex fsspec scikit-learn \
  pandas scipy safetensors
# weights + configs + args.json only (the repo also holds trainer leftovers: rng_state_*.pth, scheduler.pt, ...)
SNAP=$("$PY" -c "from huggingface_hub import snapshot_download as s; print(s('PKUDigitalHealth/ECG-R1-8B-RL', revision='$REV', allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.txt']))")
# --load_args false: our system prompt must be the one the authors' runs read from args.json
"$PY" - "$SNAP/args.json" "$(dirname "$0")/../../configs/models.yaml" << 'PY'
import json, re, sys
want = json.load(open(sys.argv[1]))["system"]
m = re.search(r"ECG-R1-8B:.*?\n    system_prompt: \"(.*?)\"\n", open(sys.argv[2], encoding="utf-8").read(), re.S)
got = m.group(1) if m else None
if got != want:
    sys.exit(f"system prompt differs from args.json:\n  models.yaml: {got!r}\n  args.json:   {want!r}")
print("system prompt matches args.json")
PY
if [ ! -f "$COCA_PT" ]; then
  "$PY" "$(dirname "$0")/coca_standin.py" --model-dir "$SNAP" --prefix model.ecg_tower. --out "$COCA_PT"
fi
hf_cache_main "$PY" ncbi/MedCPT-Query-Encoder "$MEDCPT_SHA"
case "$("$PY" -c 'import swift; print(swift.__file__)')" in
  "$REPO"/*) echo "swift is the repo's vendored copy" ;;
  *) echo "swift does not come from $REPO: wrong ms-swift"; exit 1 ;;
esac
gpu_smoke "$PY"
freeze "$PY" ecgr1
