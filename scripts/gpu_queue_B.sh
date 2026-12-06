#!/usr/bin/env bash
# Hàng đợi GPU luồng B (mục 1): mô hình sinh báo cáo, viết lại, các backbone E5.
#     CUDA_VISIBLE_DEVICES=1 PORT=8001 bash scripts/gpu_queue_B.sh          # mọi bước
#     CUDA_VISIBLE_DEVICES=1 PORT=8001 bash scripts/gpu_queue_B.sh 1        # chỉ bước 1
# GENERATORS: danh sách mô hình sinh báo cáo (mặc định 3 mô hình của đề cương). Mô hình adapter=command cần
# GEN_COMMAND_<tên, '-' và '.' đổi thành '_'>, mẫu theo lô (nạp mô hình một lần; giao ước: run_generators.generate_command).
# Cài từng mô hình bằng scripts/generators/setup_<mô hình>.sh (lệnh mẫu ở đầu mỗi tệp), ví dụ
#   GEN_COMMAND_GEM="$WORK/venv-gem/bin/python scripts/generators/gem.py --manifest {manifest} --repo $WORK/GEM --model-dir $WORK/models/GEM --gpus 0,1"
# Ảnh vẽ bằng bộ vẽ của chính mô hình (CPU, Linux): generate() tự gọi `09_generate_reports.py render` trên CÙNG máy
#   ngay trước khi sinh (vẽ ảnh còn thiếu, ghi lại index.csv theo đường dẫn của máy này). Cần
#   WORK=... bash scripts/generators/setup_render.sh trước (bootstrap_env.sh làm cho stage gen_*); RENDER=0 bỏ qua.
# Trên Colab/Kaggle mỗi bước là một stage (src/ecgmeta/stages.py, scripts/run_stage.sh; docs/COLAB_KAGGLE.md).
#   ECGMETA_GPU_ONLY=1   bỏ phần CPU (collect, e9-sheets, finalize, eval-sets, build_pairs): chạy ở nhà
#   REWRITE_TAG=_pilot   bước 4 trên ecgerr/llm_pending_pilot.parquet
#   E5_BACKBONES="..."   bước 10 / e9: backbone (mặc định e5_backbones + e5_compression_pair của configs/models.yaml)
#   E9_WITH_E5=0         bước 10 không chấm tập E9 trên cùng server (mặc định có: H5 cần mọi backbone chấm báo cáo E9)
# Bước "pilot" (đầu tiên): 20 ECG (4 mỗi siêu lớp của splits/e9.csv) x mỗi mô hình sinh báo cáo, ghi giây / báo cáo.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_queue_lib.sh
STEPS=("$@")
PORT=${PORT:-8001}
URL="http://localhost:${PORT}/v1"
GENERATORS=${GENERATORS:-"PULSE-7B GEM ECG-R1-8B"}
E5_BACKBONES=${E5_BACKBONES:-$(yaml_get models "list(dict.fromkeys(c['e5_backbones'] + c['e5_compression_pair']))")}

adapter_of() { python -c "import yaml;print(yaml.safe_load(open('configs/models.yaml',encoding='utf-8'))['report_generators']['$1'].get('adapter','openai_vision'))"; }
render_profile_of() { python -c "import yaml;print(yaml.safe_load(open('configs/models.yaml',encoding='utf-8'))['report_generators']['$1'].get('render') or '')"; }

render_inputs() {  # render_inputs <model> <set> <conditions...>: the model's own plots, ON THIS MACHINE
  # Idempotent: draws only missing images and rewrites index.csv with this machine's paths (index.csv holds
  # absolute paths, so images drawn in another session or shipped from home are re-indexed, not redrawn).
  # Tools: scripts/generators/setup_render.sh (bootstrap_env.sh runs it for gen_* stages). RENDER=0 skips.
  local model=$1 set=$2; shift 2
  local prof; prof=$(render_profile_of "$model")
  [ -n "$prof" ] && [ "${RENDER:-1}" = "1" ] || return 0
  local w=${WORK:-} py dir
  case "$prof" in
    ecgkit_v1_3x4) py=${RENDER_PY_ECGKIT:-$w/venv-render/bin/python}; dir=${RENDER_TOOL_ECGKIT:-$w/ecg-image-kit} ;;
    gem_12x1)      py=${RENDER_PY_GEM:-$w/venv-render-gem/bin/python}; dir=${RENDER_TOOL_GEM:-$w/GEM} ;;
    *) echo "[queue] bộ vẽ không biết: $prof" >&2; return 2 ;;
  esac
  if [ ! -x "$py" ]; then
    echo "[queue] thiếu Python của bộ vẽ $prof ($py): WORK=... bash scripts/generators/setup_render.sh" >&2; return 2
  fi
  python scripts/09_generate_reports.py render --model "$model" --set "$set" --conditions "$@"     --render-py "$py" --tool-dir "$dir"
}

generate() {  # generate <model> <set> <conditions...>   (set: e9 | e7 | pilot20)
  local model=$1 set=$2; shift 2
  render_inputs "$model" "$set" "$@"
  local ad; ad=$(adapter_of "$model")
  if [ "$ad" = "openai_vision" ]; then
    start_server report_generators "$model" "$PORT"
    python scripts/09_generate_reports.py run --model "$model" --set "$set" --conditions "$@" --base-url "$URL"
    stop_server
  else
    local var="GEN_COMMAND_${model//[-.]/_}"
    python scripts/09_generate_reports.py run --model "$model" --set "$set" --conditions "$@" --command "${!var:?đặt $var}"
  fi
}

if want pilot; then
  step "pilot B: 20 ECG (4 mỗi siêu lớp, splits/e9.csv) x mỗi mô hình: giây / báo cáo + kiểm tra đầu ra (TABLE 24)"
  for g in $GENERATORS; do generate "$g" pilot20 real; done
  python scripts/09_generate_reports.py speed --set pilot20   # chép bảng vào LOG.md (mốc "chậm hơn 2 lần")
fi

if want 1 1a; then
  step "1a B: 100 ECG của E9 TRƯỚC (ECG thật)"
  for g in $GENERATORS; do deadline_ok || break; generate "$g" e9 real; done
  gpu_only || { python scripts/09_generate_reports.py collect && python scripts/09_generate_reports.py e9-sheets; }
fi

if want 1 1b; then
  step "1b B: 1.000 ECG E7 (ECG thật)"
  for g in $GENERATORS; do deadline_ok || break; generate "$g" e7 real; done
fi

if want 2; then
  step "2 B: E7 điều kiện tín hiệu xóa về 0 + ECG bệnh nhân khác (~6.000 lần sinh)"
  for g in $GENERATORS; do deadline_ok || break; generate "$g" e7 zeroed swap; done
  gpu_only || python scripts/09_generate_reports.py collect
fi

if want 4; then
  REWRITE_TAG=${REWRITE_TAG:-}
  step "4 B: LLM viết lại (Llama) toàn ECGErr + tập con họ thứ ba (Mistral)${REWRITE_TAG:+ [$REWRITE_TAG]}"
  start_server rewriters main "$PORT"
  python scripts/07b_rewrite.py --role main --tag "$REWRITE_TAG" --base-url "$URL"
  stop_server
  start_server rewriters third_family "$PORT"
  python scripts/07b_rewrite.py --role third_family --tag "$REWRITE_TAG" --base-url "$URL"
  stop_server
  if ! gpu_only; then
    python scripts/07_ecgerr.py finalize --tag "$REWRITE_TAG"
    if [ -z "$REWRITE_TAG" ]; then
      python scripts/07_ecgerr.py eval-sets
      python scripts/10_build_pairs.py
    fi
  fi
fi

e5_subset() {  # e5_subset <backbone>: MedGemma scores only its fixed 2,000-triple subset (E5 reduced plan)
  if [ "$1" = "$(yaml_get experiments "c['e5']['medgemma_backbone']")" ]; then echo e5_medgemma; else echo e5; fi
}

e9_rubrics() {  # e9_rubrics <backbone>: H5 — rubrics on the E9 reports (dataset e7, real, splits/e9.csv), run0
  python scripts/11_run_metric.py --group rubrics --backbone "$1" --run 0 --subset e9 --base-url "$URL"
}

if want 10; then
  REPEATS=$(yaml_get models "c['e5_repeats']")
  step "10 B: E5 rút gọn — main ${REPEATS} lần (run0 = bước 6 luồng A), backbone khác 1 lần, MedGemma trên tập con cố định"
  for bb in $E5_BACKBONES; do
    deadline_ok || { echo "[queue] hết giờ phiên: dừng trước $bb (chạy lại stage để làm tiếp)"; break; }
    if [ "$bb" = "main" ]; then RUNS=$(seq 1 $((REPEATS - 1))); else RUNS=0; fi   # main/run0 = bước 6 luồng A
    SUBSET=$(e5_subset "$bb")
    start_server judges "$bb" "$PORT"
    for run in $RUNS; do
      deadline_ok || break
      # C+ = R (R_as_Cpos) chỉ dùng cho E2 (backbone chính, bước 6): E5 không chấm để tiết kiệm GPU
      python scripts/11_run_metric.py --group rubrics --backbone "$bb" --run "$run" --subset "$SUBSET" \
        --no-r-as-cpos --base-url "$URL" ${SHARD:+--shard "$SHARD"}
    done
    if [ "${E9_WITH_E5:-1}" = "1" ] && deadline_ok; then e9_rubrics "$bb"; fi
    stop_server
    [ "$bb" = "main" ] || purge_hf_cache judges "$bb"
  done
fi

if want_only e9; then
  step "e9 B: H5 — mọi backbone E5 chấm báo cáo E9 (tập e7, ECG thật, splits/e9.csv), run0"
  for bb in $E5_BACKBONES; do
    deadline_ok || break
    start_server judges "$bb" "$PORT"
    e9_rubrics "$bb"
    stop_server
    [ "$bb" = "main" ] || purge_hf_cache judges "$bb"
  done
fi
finish_queue "luồng B"
