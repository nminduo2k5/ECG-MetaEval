#!/usr/bin/env bash
# Mục 2.1: môi trường Python trên máy GPU (Linux). Chạy một lần từ gốc repo:
#     bash scripts/00_setup_env.sh [tên-env]
set -euo pipefail
ENV_NAME=${1:-ecgmeta}

echo "== GPU =="
nvidia-smi || echo "[cảnh báo] không thấy nvidia-smi: kiểm tra driver CUDA"
echo "== Ổ trống (cần >= 250 GB) =="
df -h . | tail -1

conda create -n "$ENV_NAME" python=3.11 -y
eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"

pip install -r requirements.txt
pip install -e .
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"   # METEOR

mkdir -p env
pip freeze > env/requirements-lock.txt
echo "Đã ghi env/requirements-lock.txt: commit file này (mục 2.1)."
python -c "import sacrebleu, rouge_score; print('sacrebleu', sacrebleu.__version__)"
