#!/usr/bin/env bash
# Hàng đợi GPU luồng B (mục 1): mô hình sinh báo cáo, viết lại, các backbone E5.
#     CUDA_VISIBLE_DEVICES=1 PORT=8001 bash scripts/gpu_queue_B.sh          # mọi bước
#     CUDA_VISIBLE_DEVICES=1 PORT=8001 bash scripts/gpu_queue_B.sh 1        # chỉ bước 1
# GENERATORS: danh sách mô hình sinh báo cáo (mặc định 3 mô hình của đề cương). Mô hình adapter=command cần
# GEN_COMMAND_<tên, '-' và '.' đổi thành '_'>, mẫu theo lô (nạp mô hình một lần; giao ước: run_generators.generate_command).
# Cài từng mô hình bằng scripts/generators/setup_<mô hình>.sh (lệnh mẫu ở đầu mỗi tệp), ví dụ
#   GEN_COMMAND_GEM="$WORK/venv-gem/bin/python scripts/generators/gem.py --manifest {manifest} --repo $WORK/GEM --model-dir $WORK/models/GEM --gpus 0,1"
# Ảnh vẽ bằng bộ vẽ của chính mô hình phải có TRƯỚC (CPU): scripts/generators/setup_render.sh rồi
#   python scripts/09_generate_reports.py render --model <mô hình> --set e7 --conditions real zeroed swap --render-py ... --tool-dir ...
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_queue_lib.sh
STEPS=("$@")
PORT=${PORT:-8001}
URL="http://localhost:${PORT}/v1"
GENERATORS=${GENERATORS:-"PULSE-7B GEM ECG-R1-8B"}

adapter_of() { python -c "import yaml;print(yaml.safe_load(open('configs/models.yaml',encoding='utf-8'))['report_generators']['$1'].get('adapter','openai_vision'))"; }

generate() {  # generate <model> <set> <conditions...>
  local model=$1 set=$2; shift 2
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

if want 1; then
  step "1 B: 100 ECG của E9 TRƯỚC (ECG thật), rồi 1.000 ECG E7 (ECG thật)"
  for g in $GENERATORS; do generate "$g" e9 real; done
  python scripts/09_generate_reports.py collect && python scripts/09_generate_reports.py e9-sheets
  for g in $GENERATORS; do generate "$g" e7 real; done
fi

if want 2; then
  step "2 B: E7 điều kiện tín hiệu xóa về 0 + ECG bệnh nhân khác (~6.000 lần sinh)"
  for g in $GENERATORS; do generate "$g" e7 zeroed swap; done
  python scripts/09_generate_reports.py collect
fi

if want 4; then
  step "4 B: LLM viết lại (Llama) toàn ECGErr + tập con họ thứ ba (Mistral)"
  start_server rewriters main "$PORT"
  python scripts/07b_rewrite.py --role main --base-url "$URL"
  stop_server
  start_server rewriters third_family "$PORT"
  python scripts/07b_rewrite.py --role third_family --base-url "$URL"
  stop_server
  python scripts/07_ecgerr.py finalize
  python scripts/07_ecgerr.py eval-sets
  python scripts/10_build_pairs.py
fi

if want 10; then
  step "10 B: E5 — 3 backbone còn lại + cấu hình so mức nén, mọi rubric x 5.000 bộ ba; 3 lần chạy cho cả 4 backbone"
  E5_BACKBONES=$(python -c "import yaml;m=yaml.safe_load(open('configs/models.yaml',encoding='utf-8'));print(' '.join(dict.fromkeys(m['e5_backbones']+m['e5_compression_pair'])))")
  REPEATS=$(python -c "import yaml;print(yaml.safe_load(open('configs/models.yaml',encoding='utf-8'))['e5_repeats'])")
  for bb in $E5_BACKBONES; do
    start_server judges "$bb" "$PORT"
    for run in $(seq 0 $((REPEATS - 1))); do
      if [ "$bb" = "main" ] && [ "$run" = "0" ]; then continue; fi   # main/run0 = bước 6 của luồng A
      python scripts/11_run_metric.py --group rubrics --backbone "$bb" --run "$run" --subset e5 --base-url "$URL"
    done
    stop_server
  done
fi
step "xong luồng B"
