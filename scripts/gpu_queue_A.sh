#!/usr/bin/env bash
# Hàng đợi GPU luồng A (mục 1): backbone chính cho rubric + ECGJudge. Chạy từ gốc repo, nên trong tmux:
#     CUDA_VISIBLE_DEVICES=0 bash scripts/gpu_queue_A.sh            # mọi bước theo thứ tự
#     CUDA_VISIBLE_DEVICES=0 bash scripts/gpu_queue_A.sh 5 6        # chỉ bước 5 và 6
# Có 1 GPU: chạy xen kẽ với luồng B theo đúng cột "Thứ tự" (1,2 B -> 3 A -> 4 B -> 5,6,7 A -> 8,9 A / 10 B).
# Bước 8 (chỉnh ECGJudge trên dev) là việc tương tác: chỉ bật server, bạn tự chạy vòng chỉnh.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_queue_lib.sh
STEPS=("$@")
PORT=${PORT:-8000}
URL="http://localhost:${PORT}/v1"

if want 3; then
  step "3 A: bộ trích B + F1-ECGBERT tái tạo (1-3 giờ)"
  python scripts/08_train_extractor_b.py
fi

if want 5; then
  step "5 A: BERTScore y sinh + xlm-roberta-large (E8)"
  python scripts/11_run_metric.py --group encoders
  step "5 A (CPU cũng được): BLEU, ROUGE-L, METEOR, CIDEr-D; SCP-F1, F1-ECGBERT, Struct-Rule"
  python scripts/11_run_metric.py --group no_gpu
  python scripts/11_run_metric.py --group labels
fi

if want 6; then
  step "6 A: backbone chính — mọi rubric trên toàn ECGErr + MIMIC + E7 + E8 + E9 (một lần bật server)"
  start_server judges main "$PORT"
  python scripts/11_run_metric.py --group rubrics --backbone main --run 0 --base-url "$URL"
  stop_server
fi

if want 7; then
  step "7 A: GREEN, RaTEScore, CRIMSON (mô hình riêng của từng metric)"
  python scripts/11_run_metric.py --metric green ratescore
  # CRIMSON (quyết định 22) chạy trong môi trường riêng (requirements-crimson.txt: transformers>=5.3, vllm>=0.18).
  #   GPU có bfloat16 (L4, A100): mặc định.   Kaggle 2×T4: CRIMSON_GPUS=0,1 CRIMSON_ARGS="--dtype float32 --tp 2".
  #   Một T4: không chạy được (vLLM từ chối float16, float32 không vừa 16 GB); CRIMSONMetric báo lỗi trước khi tải mô hình.
  CRIMSON_PY=${CRIMSON_PY:-python}
  CRIMSON_GPUS=${CRIMSON_GPUS:-${CUDA_VISIBLE_DEVICES:-0}}
  read -r -a CRIMSON_ARGV <<< "${CRIMSON_ARGS:-}"
  # dừng hàng đợi nếu dtype/GPU/phiên bản này làm hỏng CRIMSON
  CUDA_VISIBLE_DEVICES=$CRIMSON_GPUS "$CRIMSON_PY" scripts/14_crimson_smoke.py "${CRIMSON_ARGV[@]}"
  # tiến trình riêng: vLLM giữ GPU tới khi thoát
  CUDA_VISIBLE_DEVICES=$CRIMSON_GPUS "$CRIMSON_PY" scripts/11_run_metric.py --metric crimson "${CRIMSON_ARGV[@]}"
fi

if want 8; then
  step "8 A: server backbone chính cho vòng chỉnh ECGJudge trên dev (12-14/12). Ctrl-C khi xong."
  echo "Trong cửa sổ khác: python scripts/11_run_metric.py --metric ecgjudge single_same_info single_with_tool single_same_budget --subset dev_tuning --base-url $URL"
  echo "                   python scripts/12_analyze.py e6 --split dev   (chỉ để xem; bảng chính chạy sau judge-frozen)"
  echo "Tối 14/12: git commit prompts/ecgjudge prompts/single_judge src/ecgmeta/judges; git tag judge-frozen"
  start_server judges main "$PORT"
  wait "$SERVER_PID"
fi

if want 9; then
  step "9 A: ECGJudge + 3 judge đơn trên 5.000 bộ ba held-out (+ đối chứng, + dev_tuning cho δ); ECGJudge trên E7/E9"
  start_server judges main "$PORT"
  python scripts/11_run_metric.py --group judges --subset e6 --backbone main --run 0 --base-url "$URL"
  python scripts/11_run_metric.py --metric ecgjudge --datasets e7 --backbone main --run 0 --base-url "$URL"
  stop_server
  python scripts/11_run_metric.py --metric struct_rule --subset e6   # đối chứng không dùng LLM (thường đã có từ bước 5)
fi
step "xong luồng A"
