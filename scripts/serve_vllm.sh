#!/usr/bin/env bash
# Bật server vLLM cho một mô hình trong configs/models.yaml (mục 6.2), đúng lớp số học (src/ecgmeta/runtime.py).
#     export ECGMETA_PROFILE=$(python -m ecgmeta.runtime detect)          # vd. kaggle_2xt4, colab_a100_40
#     export ECGMETA_SESSION=$(python -m ecgmeta.runtime session-start)   # một lần mỗi phiên GPU
#     bash scripts/serve_vllm.sh judges main            # backbone chính
#     bash scripts/serve_vllm.sh judges q30b_4bit 8001
#     bash scripts/serve_vllm.sh rewriters main
# Mỗi GPU chỉ giữ MỘT mô hình (mục 1). Chọn GPU bằng CUDA_VISIBLE_DEVICES.
#
# Lệnh `vllm serve` dựng hoàn toàn từ configs/models.yaml (dtype, tensor_parallel_size, quantization, revision,
# tokenizer_mode) và env/gpu_profiles.yaml (max_num_seqs, gpu_memory_utilization, attention backend, biến môi trường).
# Không bao giờ để dtype "auto". Tổ hợp mô hình × GPU bị cấm (quy tắc R1-R11 trong runtime.py) -> thoát mã 3.
# Sidecar outputs/servers/<SERVER_ID>.json: lệnh serve đầy đủ, phiên bản vLLM/torch/transformers, profile, GPU, phiên,
# commit; biến môi trường chỉ ghi theo danh sách cho phép (HF_TOKEN không bao giờ được ghi).
# Khi server trả lời, finalize-manifest đọc log (dtype thật, attention backend, kernel, KV cache) và /version ->
# <SERVER_ID>.final.json. Lệch với kế hoạch -> dừng server, mã 4. Client (judges/client.py) chỉ làm việc với server
# có manifest đã finalize và đúng mô hình.
# Biến tùy chọn (được ghi vào manifest): ECGMETA_GPU_UTIL, ECGMETA_MAX_NUM_SEQS, ECGMETA_ENFORCE_EAGER=1,
# ECGMETA_ALLOW_DEVIATION=<id> (phải có dòng RULES.md §16), ECGMETA_E5_GPU_FAMILY, ECGMETA_VLLM_FALLBACK,
# ECGMETA_PREFETCH=0 (bỏ bước tải trước; mặc định tải snapshot đúng revision rồi chạy server offline).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
GROUP=${1:?group: judges|rewriters}
ROLE=${2:?role, ví dụ main}
PORT=${3:-}
[ -n "$PORT" ] || PORT=$(python -m ecgmeta.runtime default-port)
: "${ECGMETA_PROFILE:?đặt ECGMETA_PROFILE=\$(python -m ecgmeta.runtime detect)}"
: "${ECGMETA_SESSION:?đặt ECGMETA_SESSION=\$(python -m ecgmeta.runtime session-start)}"
export ECGMETA_PROFILE ECGMETA_SESSION

SERVER_ID=$(python -m ecgmeta.runtime new-server-id)
# refuses (exit 3) before anything is downloaded
ARGS_TXT=$(python -m ecgmeta.runtime serve-args --section "$GROUP" --key "$ROLE" --profile "$ECGMETA_PROFILE" \
  --server-id "$SERVER_ID" --port "$PORT") || exit 3
mapfile -t ARGS <<< "$ARGS_TXT"

# profile environment (e.g. VLLM_USE_FLASHINFER_SAMPLER=0 on T4), as shell-quoted export lines
# (assigned first: a failure inside `eval "$(...)"` would not stop the script under set -e)
ENV_TXT=$(python -m ecgmeta.runtime serve-env --profile "$ECGMETA_PROFILE") || exit 3
eval "$ENV_TXT"
# the `vllm` next to the interpreter that passed the version check (R11), not whatever comes first on PATH
# (a Colab/Kaggle system vLLM next to a project venv would serve with another version)
VLLM_BIN="$(python -c 'import sysconfig; print(sysconfig.get_path("scripts"))')/vllm"
if [ ! -x "$VLLM_BIN" ]; then
  echo "[serve] no vllm executable next to $(command -v python) ($VLLM_BIN): activate the venv that has vLLM" >&2
  exit 3
fi
if [ "${ECGMETA_PREFETCH:-1}" = "1" ]; then
  python -m ecgmeta.runtime prefetch --section "$GROUP" --key "$ROLE" >/dev/null
  export HF_HUB_OFFLINE=1   # the server loads exactly the prefetched snapshot, nothing else
fi

mkdir -p logs
LOG="logs/vllm_${GROUP}_${ROLE}_${PORT}_${SERVER_ID}.log"
python -m ecgmeta.runtime write-manifest --section "$GROUP" --key "$ROLE" --profile "$ECGMETA_PROFILE" \
  --server-id "$SERVER_ID" --port "$PORT" --log "$LOG" -- "$VLLM_BIN" serve "${ARGS[@]}" >/dev/null || exit 3
echo "[serve] $SERVER_ID ($GROUP.$ROLE, profile $ECGMETA_PROFILE) -> log $LOG"
echo "[serve] $VLLM_BIN serve ${ARGS[*]}"
# After the server answers: record what it resolved; stop it (exit 4) if that contradicts the plan.
python -m ecgmeta.runtime finalize-manifest --server-id "$SERVER_ID" --port "$PORT" --wait 1800 --kill-pid $$ \
  >>"$LOG.finalize" 2>&1 &
# --enable-prefix-caching (in ARGS): the long rubric instructions come first, the reports last -> prefix reuse
exec > >(tee -a "$LOG") 2>&1
exec "$VLLM_BIN" serve "${ARGS[@]}"
