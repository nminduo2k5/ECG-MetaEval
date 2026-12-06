#!/usr/bin/env bash
# Cài môi trường của một phiên Colab/Kaggle (scripts/notebook_main.py gọi; chạy lại được: bước đã xong thì bỏ qua).
#     WORK=/kaggle/temp/ecgmeta ECGMETA_STAGE=rubrics_main bash scripts/bootstrap_env.sh
# - venv chính $ECGMETA_VENV (mặc định $WORK/venv) bằng uv, Python ${ECGMETA_PYTHON:-3.13} (bản đã kiểm với vLLM 0.32.0
#   trên Colab/Kaggle), requirements-gpu.txt (+ env/lock-gpu.txt nếu đã commit: một lock chung cho cả hai nền tảng),
#   gỡ torchaudio (lệch CUDA với torch của vLLM), cài repo `-e . --no-deps`.
# - venv riêng theo stage: transfer_crimson -> $WORK/venv-crimson (requirements-crimson.txt, ghim vLLM 0.32.0);
#   transfer_green -> $WORK/venv-green (green-score); transfer_ratescore -> $WORK/venv-ratescore (RaTEScore);
#   gen_* -> scripts/generators/setup_<mô hình>.sh cho mỗi mô hình trong GENERATORS (venv Python 3.10 của từng repo).
# - ghi `uv pip freeze --exclude-editable` của mọi venv vào $ECGMETA_STATE/outputs/sessions/<phiên>.freeze*.txt (đem
#   về nhà; lần đầu commit thành env/lock-gpu.txt, env/lock-crimson.txt, ...; không có dòng `-e` của chính repo, nên
#   dùng thẳng làm file ràng buộc `-c` được).
# Không bao giờ in HF_TOKEN; không chạy `huggingface-cli login` (lệnh đó ghi token xuống đĩa).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
WORK=${WORK:?đặt WORK (thư mục làm việc trên ổ lớn)}
VENV=${ECGMETA_VENV:-$WORK/venv}
PYV=${ECGMETA_PYTHON:-3.13}
STAGE=${ECGMETA_STAGE:-}
SESSION=${ECGMETA_SESSION:-local}
FREEZE_DIR=${ECGMETA_STATE:-$ROOT}/outputs/sessions
mkdir -p "$WORK" "$FREEZE_DIR"

command -v uv > /dev/null 2>&1 || python -m pip install -q uv

stamp_of() {  # stamp_of <files...>: hash of the requirement files (reinstall when they change)
  cat "$@" 2> /dev/null | sha256sum | cut -c1-16
}

install_venv() {  # install_venv <venv> <python> <stamp> <uv pip install args...>
  local venv=$1 py=$2 stamp=$3; shift 3
  [ -x "$venv/bin/python" ] || uv venv -q --python "$py" "$venv"
  if [ "$(cat "$venv/.ecgmeta_stamp" 2> /dev/null)" != "$stamp" ]; then
    uv pip install -q -p "$venv/bin/python" "$@"
    uv pip uninstall -q -p "$venv/bin/python" torchaudio 2> /dev/null || true
    uv pip install -q -p "$venv/bin/python" -e . --no-deps
    echo "$stamp" > "$venv/.ecgmeta_stamp"
  fi
}

LOCK=env/lock-gpu.txt
REQ_ARGS=(-r requirements-gpu.txt)
[ -f "$LOCK" ] && REQ_ARGS+=(-c "$LOCK")
echo "[bootstrap] venv chính $VENV (Python $PYV)"
install_venv "$VENV" "$PYV" "$(stamp_of requirements-gpu.txt "$LOCK")" "${REQ_ARGS[@]}"
case "$STAGE" in
  smoke|smoke_e5|e5|e9_backbones)   # MedGemma 27B bitsandbytes (env/gpu_profiles.yaml model_specs: plugin)
    uv pip install -q -p "$VENV/bin/python" "vllm-bnb-plugin==0.0.3" ;;
esac
uv pip freeze --exclude-editable -p "$VENV/bin/python" > "$FREEZE_DIR/$SESSION.freeze.txt"

case "$STAGE" in
  transfer_crimson)
    C_ARGS=(-r requirements-crimson.txt)
    [ -f env/lock-crimson.txt ] && C_ARGS+=(-c env/lock-crimson.txt)
    install_venv "$WORK/venv-crimson" "$PYV" "$(stamp_of requirements-crimson.txt env/lock-crimson.txt)" "${C_ARGS[@]}"
    uv pip freeze --exclude-editable -p "$WORK/venv-crimson/bin/python" > "$FREEZE_DIR/$SESSION.freeze-crimson.txt" ;;
  transfer_green)
    # GREEN: gói chính thức green-score (mã gốc của tác giả, quyết định 22); venv riêng vì nó kéo transformers khác
    G_ARGS=("green-score" pandas pyarrow pyyaml tqdm)
    [ -f env/lock-green.txt ] && G_ARGS+=(-c env/lock-green.txt)
    install_venv "$WORK/venv-green" "${ECGMETA_GREEN_PYTHON:-3.11}" "green-$(stamp_of env/lock-green.txt)" "${G_ARGS[@]}"
    uv pip freeze --exclude-editable -p "$WORK/venv-green/bin/python" > "$FREEZE_DIR/$SESSION.freeze-green.txt" ;;
  transfer_ratescore)
    R_ARGS=(RaTEScore pandas pyarrow pyyaml tqdm)
    [ -f env/lock-ratescore.txt ] && R_ARGS+=(-c env/lock-ratescore.txt)
    install_venv "$WORK/venv-ratescore" "${ECGMETA_RATESCORE_PYTHON:-3.11}" "rate-$(stamp_of env/lock-ratescore.txt)" \
      "${R_ARGS[@]}"
    uv pip freeze --exclude-editable -p "$WORK/venv-ratescore/bin/python" > "$FREEZE_DIR/$SESSION.freeze-ratescore.txt" ;;
  gen_*)
    # the generators' own plotting tools (gpu_queue_B.sh generate() renders the inputs on this machine first)
    echo "[bootstrap] scripts/generators/setup_render.sh"
    WORK=$WORK bash scripts/generators/setup_render.sh
    for g in ${GENERATORS:-PULSE-7B GEM ECG-R1-8B}; do
      case "$g" in
        PULSE-7B) s=pulse ;; GEM) s=gem ;; ECG-R1-8B) s=ecg_r1 ;; *) echo "[bootstrap] không có setup cho $g" >&2; exit 2 ;;
      esac
      echo "[bootstrap] scripts/generators/setup_$s.sh"
      WORK=$WORK bash "scripts/generators/setup_$s.sh"
    done ;;
esac

"$VENV/bin/python" - << 'PY'
import importlib.metadata as md
for p in ("vllm", "torch", "transformers"):
    try:
        print(f"[bootstrap] {p} {md.version(p)}")
    except md.PackageNotFoundError:
        print(f"[bootstrap] {p} MISSING")
PY
