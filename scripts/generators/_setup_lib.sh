#!/usr/bin/env bash
# Shared steps for scripts/generators/setup_*.sh (Colab / Kaggle, Linux).
# WORK: where repos, venvs and model copies go (Colab: /content; Kaggle: /kaggle/tmp, NOT /kaggle/working,
# whose space is limited and is saved as notebook output). Every venv is Python 3.10 and isolated from the
# platform's own Python (Colab/Kaggle ship Python 3.13 + torch 2.14, which the generators' pins cannot use).
set -euo pipefail
WORK=${WORK:-/content}
mkdir -p "$WORK" "$WORK/models"

need_uv() {
  command -v uv > /dev/null 2>&1 || pip install -q uv
  uv python install 3.10 > /dev/null
}

make_venv() {  # make_venv <dir>
  need_uv
  [ -x "$1/bin/python" ] || uv venv -q -p 3.10 "$1"
}

clone_at() {  # clone_at <url> <dir> <commit>: checkout and verify the pinned commit
  local url=$1 dir=$2 commit=$3
  [ -d "$dir/.git" ] || git clone -q "$url" "$dir"
  git -C "$dir" cat-file -e "${commit}^{commit}" 2> /dev/null || git -C "$dir" fetch -q origin "$commit"
  git -C "$dir" checkout -q "$commit"
  [ "$(git -C "$dir" rev-parse HEAD)" = "$commit" ] || { echo "$dir is not at $commit"; exit 1; }
}

hf_local() {  # hf_local <python> <repo_id> <revision> <dir>: model files at a pinned revision in a named folder
  "$1" - "$2" "$3" "$4" << 'PY'
import sys
from huggingface_hub import snapshot_download
repo, rev, d = sys.argv[1:4]
snapshot_download(repo, revision=rev, local_dir=d)
print(f"{repo}@{rev} -> {d}")
PY
}

hf_cache_main() {  # hf_cache_main <python> <repo_id> <expected_sha> [pattern...]: a repo loaded BY NAME at run time
  # The model code loads it as "<repo_id>" (branch main) with no revision; fetch main into the HF cache and stop if
  # main is no longer the commit we pinned, then HF_HUB_OFFLINE=1 can be set for the run.
  local py=$1 repo=$2 sha=$3; shift 3
  "$py" - "$repo" "$sha" "$@" << 'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
repo, sha, patterns = sys.argv[1], sys.argv[2], sys.argv[3:] or None
p = Path(snapshot_download(repo, revision="main", allow_patterns=patterns))
if p.name != sha:
    sys.exit(f"{repo}: main is now {p.name}, configs/models.yaml pins {sha}; update the pin deliberately")
print(f"{repo}@main = {sha} (cached)")
PY
}

gpu_smoke() {  # gpu_smoke <python>: CUDA works with this venv's torch (cu121 wheels on the platform's driver)
  "$1" - << 'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    x = torch.randn(256, 256, device=f"cuda:{i}", dtype=torch.float16)
    print(i, torch.cuda.get_device_name(i), "fp16 matmul ok", bool(torch.isfinite(x @ x).all()))
PY
}

freeze() {  # freeze <python> <name>: record the exact environment next to the outputs
  uv pip freeze --python "$1" > "$WORK/${2}_env_freeze.txt"
  echo "pip freeze -> $WORK/${2}_env_freeze.txt"
}
