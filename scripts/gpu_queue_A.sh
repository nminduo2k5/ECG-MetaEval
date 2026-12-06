#!/usr/bin/env bash
# Hàng đợi GPU luồng A (mục 1): backbone chính cho rubric + ECGJudge. Chạy từ gốc repo, nên trong tmux:
#     CUDA_VISIBLE_DEVICES=0 bash scripts/gpu_queue_A.sh            # mọi bước theo thứ tự
#     CUDA_VISIBLE_DEVICES=0 bash scripts/gpu_queue_A.sh 5 6        # chỉ bước 5 và 6
# Có 1 GPU: chạy xen kẽ với luồng B theo đúng cột "Thứ tự" (1,2 B -> 3 A -> 4 B -> 5,6,7 A -> 8,9 A / 10 B).
# Trên Colab/Kaggle mỗi bước là một stage (src/ecgmeta/stages.py, scripts/run_stage.sh; docs/COLAB_KAGGLE.md).
#   ECGMETA_GPU_ONLY=1   bỏ phần CPU (nhóm no_gpu, Struct-Rule): chạy ở nhà
#   A7_PARTS="green ratescore crimson"   phần nào của bước 7 (mỗi phần một profile GPU riêng)
#   A8_INTERACTIVE=1     bước 8 chỉ bật server cho vòng chỉnh tay (mặc định: chấm 4 judge trên dev_tuning rồi tắt)
#   BENCH_MODELS="main q30b_4bit ..."   bước bench (chỉ chạy khi gọi tên): tốc độ trên cặp pilot CHỈ dev
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_queue_lib.sh
STEPS=("$@")
PORT=${PORT:-8000}
URL="http://localhost:${PORT}/v1"

if want_only bench; then
  step "bench: tốc độ từng backbone trên cặp pilot CHỈ dev (outputs/bench/, không bao giờ vào outputs/raw)"
  for bb in ${BENCH_MODELS:-main}; do
    deadline_ok || { echo "[queue] hết giờ phiên: dừng trước $bb"; break; }
    start_server judges "$bb" "$PORT"
    # shellcheck disable=SC2086
    python scripts/bench_vllm.py --role "$bb" --base-url "$URL" ${BENCH_ARGS:-}
    stop_server
    [ "$bb" = "main" ] || purge_hf_cache judges "$bb"
  done
fi

if want 3; then
  step "3 A: bộ trích B + F1-ECGBERT tái tạo (1-3 giờ)"
  python scripts/08_train_extractor_b.py
fi

if want 5; then
  step "5 A: BERTScore y sinh + xlm-roberta-large (E8)"
  python scripts/11_run_metric.py --group encoders
  step "5 A (CPU cũng được): BLEU, ROUGE-L, METEOR, CIDEr-D; SCP-F1, F1-ECGBERT, Struct-Rule"
  gpu_only || python scripts/11_run_metric.py --group no_gpu
  python scripts/11_run_metric.py --group labels
fi

if want 6; then
  step "6 A: backbone chính — mọi rubric trên toàn ECGErr + MIMIC + E7 + E8 + E9 (một lần bật server)"
  start_server judges main "$PORT"
  python scripts/11_run_metric.py --group rubrics --backbone main --run 0 --base-url "$URL" ${SHARD:+--shard "$SHARD"}
  stop_server
fi

if want 7; then
  A7_PARTS=${A7_PARTS:-"green ratescore crimson"}
  step "7 A: $A7_PARTS (mô hình riêng của từng metric)"
  for part in $A7_PARTS; do
    case "$part" in
      green)       # venv riêng (scripts/bootstrap_env.sh): GREEN_PY
        "${GREEN_PY:-python}" scripts/11_run_metric.py --metric green ;;
      ratescore)   # venv riêng: RATESCORE_PY
        "${RATESCORE_PY:-python}" scripts/11_run_metric.py --metric ratescore ;;
      crimson)
        # CRIMSON (quyết định 22) chạy trong venv riêng (requirements-crimson.txt, ghim vLLM 0.32.0): CRIMSON_PY.
        # Chỉ GPU có bfloat16 (L4, A100; stage transfer_crimson): Gemma 3 không chạy float16, float32 vỡ giới hạn
        # shared memory của Triton trên T4 (runtime R5). CRIMSONMetric báo lỗi trước khi tải mô hình.
        CRIMSON_PY=${CRIMSON_PY:-python}
        CRIMSON_GPUS=${CRIMSON_GPUS:-${CUDA_VISIBLE_DEVICES:-0}}
        read -r -a CRIMSON_ARGV <<< "${CRIMSON_ARGS:-}"
        # dừng hàng đợi nếu dtype/GPU/phiên bản này làm hỏng CRIMSON
        CUDA_VISIBLE_DEVICES=$CRIMSON_GPUS "$CRIMSON_PY" scripts/14_crimson_smoke.py "${CRIMSON_ARGV[@]}"
        # tiến trình riêng: vLLM giữ GPU tới khi thoát
        CUDA_VISIBLE_DEVICES=$CRIMSON_GPUS "$CRIMSON_PY" scripts/11_run_metric.py --metric crimson "${CRIMSON_ARGV[@]}" ;;
      *) echo "A7_PARTS: phần không biết: $part" >&2; exit 2 ;;
    esac
  done
fi

if want 8; then
  if [ "${A8_INTERACTIVE:-0}" = "1" ]; then
    step "8 A: server backbone chính cho vòng chỉnh ECGJudge trên dev (12-14/12). Ctrl-C khi xong."
    echo "Trong cửa sổ khác: python scripts/11_run_metric.py --metric ecgjudge single_same_info single_with_tool single_same_budget --subset dev_tuning --base-url $URL"
    echo "                   python scripts/12_analyze.py e6-precision   (chỉ dev_tuning; bảng e6 held-out chạy sau judge-frozen)"
    echo "Tối 14/12: git commit prompts/ecgjudge prompts/single_judge src/ecgmeta/judges; git tag judge-frozen"
    start_server judges main "$PORT"
    wait "$SERVER_PID"
  else
    # Colab/Kaggle: một lượt chỉnh = một commit + một bundle mới (docs/COLAB_KAGGLE.md); kết quả xem ở nhà.
    step "8 A: một lượt chỉnh ECGJudge — ECGJudge + 3 judge đơn trên dev_tuning (dev ECG × loại lỗi dev)"
    start_server judges main "$PORT"
    python scripts/11_run_metric.py --metric ecgjudge single_same_info single_with_tool single_same_budget \
      --subset dev_tuning --backbone main --run 0 --base-url "$URL"
    stop_server
  fi
fi

if want 9; then
  step "9 A: ECGJudge + 3 judge đơn trên 5.000 bộ ba held-out (+ đối chứng, + dev_tuning cho δ); ECGJudge trên E7/E9"
  start_server judges main "$PORT"
  python scripts/11_run_metric.py --group judges --subset e6 --backbone main --run 0 --base-url "$URL" ${SHARD:+--shard "$SHARD"}
  python scripts/11_run_metric.py --metric ecgjudge --datasets e7 --backbone main --run 0 --base-url "$URL"
  stop_server
  gpu_only || python scripts/11_run_metric.py --metric struct_rule --subset e6   # đối chứng không LLM (thường đã có từ bước 5)
fi
finish_queue "luồng A"
