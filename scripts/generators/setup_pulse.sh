#!/usr/bin/env bash
# PULSE-7B with the authors' code (github.com/AIMedLab/PULSE, LLaVA fork): venv Python 3.10 with the LLaVA pins.
#   WORK=/content bash scripts/generators/setup_pulse.sh
# GPU: Kaggle 2xT4 (one process, model split over both), Colab L4 or A100. One T4 alone runs out of memory.
# Run:
#   GEN_COMMAND_PULSE_7B="$WORK/venv-pulse/bin/python scripts/generators/pulse.py --manifest {manifest} \
#       --repo $WORK/PULSE --model-dir $WORK/models/PULSE-7B" GENERATORS=PULSE-7B bash scripts/gpu_queue_B.sh 1
source "$(dirname "$0")/_setup_lib.sh"
VENV=${PULSE_VENV:-$WORK/venv-pulse}
PY=$VENV/bin/python
REPO=$WORK/PULSE
COMMIT=8496ead809f37344fa06dcbc6dccdc94d4f527a0      # configs/models.yaml repo_commit
REV=3b497b425ade2717f76ba0b14202823b83668011         # configs/models.yaml revision
CLIP_SHA=ce19dc912ca5cd21c8a653c79e251e808ccabcd1    # openai/clip-vit-large-patch14-336, loaded by name at build

make_venv "$VENV"
clone_at https://github.com/AIMedLab/PULSE "$REPO" "$COMMIT"
# LLaVA/pyproject.toml pins (inference part) + what they leave out: protobuf (slow tokenizer, legacy=false),
# numpy<2 (torch 2.1.2), huggingface_hub<1.0 (transformers 4.37.2). No flash-attn (not on T4), no [train].
uv pip install -q --python "$PY" torch==2.1.2 torchvision==0.16.2 transformers==4.37.2 tokenizers==0.15.1 \
  sentencepiece==0.1.99 accelerate==0.21.0 einops==0.6.1 einops-exts==0.0.4 timm==0.6.13 shortuuid \
  "numpy<2" "protobuf<5" "huggingface_hub<1.0" pillow requests tqdm safetensors
uv pip install -q --python "$PY" --no-deps -e "$REPO/LLaVA"
# the folder name must contain 'pulse' (builder.py picks the loader from it); builder.py has no revision argument
hf_local "$PY" PULSE-ECG/PULSE-7B "$REV" "$WORK/models/PULSE-7B"
hf_cache_main "$PY" openai/clip-vit-large-patch14-336 "$CLIP_SHA" config.json preprocessor_config.json pytorch_model.bin
PYTHONPATH="$REPO/LLaVA/llava/eval" "$PY" -c "import llava.model, model_ecg_resume; print('PULSE code imports')"
gpu_smoke "$PY"
freeze "$PY" pulse
