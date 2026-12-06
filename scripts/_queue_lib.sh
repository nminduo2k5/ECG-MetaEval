#!/usr/bin/env bash
# Hàm dùng chung cho gpu_queue_A.sh / gpu_queue_B.sh: bật server, chờ sẵn sàng, tắt server, hạn giờ phiên.
#
# start_server <nhóm> <vai> <cổng>: bật scripts/serve_vllm.sh trong một process group riêng (setsid), chỉ coi là sẵn
#   sàng khi /v1/models liệt kê đúng served name VÀ outputs/servers/<SERVER_ID>.final.json đã ghi (finalize-manifest
#   khớp kế hoạch). serve_vllm.sh tự từ chối tổ hợp mô hình × GPU sai (mã 3) và tự dừng khi server lệch kế hoạch (mã 4).
# stop_server: dừng cả process group, rồi chờ bộ nhớ GPU về dưới 1 GiB (tối đa 120 s) trước mô hình tiếp theo.
# purge_hf_cache <nhóm> <vai>...: xóa cache Hugging Face của mô hình vừa chạy (chỉ trên Colab/Kaggle: đĩa phiên có hạn).
# deadline_ok: sai khi đã quá ECGMETA_DEADLINE_UTC (đặt bởi scripts/notebook_main.py); vòng lặp dừng sạch để kịp lưu.
# finish_queue <tên>: dòng cuối của hàng đợi; thoát mã 75 nếu hạn giờ đã cắt bớt việc (stage chưa xong, chạy lại để làm tiếp).
# gpu_only: đúng khi ECGMETA_GPU_ONLY=1 (phiên GPU bỏ các bước CPU: finalize, eval-sets, build_pairs, collect, no_gpu).
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p logs
SERVER_PID=""
SERVER_PGID=""
SERVER_ID=""

gpu_only() { [ "${ECGMETA_GPU_ONLY:-0}" = "1" ]; }

DEADLINE_HIT=0
EXIT_DEADLINE=75   # queue stopped at the session deadline: work is left; rerun the stage to resume

deadline_ok() {  # also remembers that the deadline stopped work, so finish_queue exits 75 instead of 0
  if python -c "import sys; from ecgmeta.runtime import deadline_ok as ok; sys.exit(0 if ok() else 1)"; then
    return 0
  fi
  [ "$DEADLINE_HIT" = "1" ] || echo "[queue] hết giờ phiên (ECGMETA_DEADLINE_UTC): bỏ phần còn lại" >&2
  DEADLINE_HIT=1
  return 1
}

finish_queue() {  # finish_queue <name>: last line of a queue; exit 75 when the deadline cut it short
  step "xong $1"
  deadline_ok || true   # 11_run_metric stops its own loop at the deadline and exits 0: count that too
  if [ "$DEADLINE_HIT" = "1" ]; then
    echo "[queue] $1 dừng vì hết giờ phiên: chưa xong, chạy lại cùng stage để làm tiếp (mã $EXIT_DEADLINE)" >&2
    exit "$EXIT_DEADLINE"
  fi
}

_gpu_used_mib() {  # max memory in use over the visible GPUs (0 without nvidia-smi)
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | sort -n | tail -1 | tr -d ' ' || echo 0
}

_wait_gpu_free() {  # _wait_gpu_free [pgid]: wait up to 120 s, then SIGKILL what is left of that process group
  local used pg=${1:-}
  for _ in $(seq 1 24); do
    used=$(_gpu_used_mib); used=${used:-0}
    [ "$used" -lt 1024 ] && return 0
    sleep 5
  done
  echo "[queue] bộ nhớ GPU vẫn dùng ${used} MiB sau 120 s" >&2
  if [ -n "$pg" ]; then kill -KILL -- "-$pg" 2> /dev/null || true; sleep 10; fi
}

start_server() {  # start_server <group> <role> <port>
  local group=$1 role=$2 port=$3 launch final
  if curl -sf "http://localhost:${port}/v1/models" > /dev/null 2>&1; then
    echo "[queue] cổng $port đã có server trả lời: tắt nó trước (không chạy hai mô hình trên một cổng)" >&2
    return 1
  fi
  launch="logs/launch_${group}_${role}_${port}_$(date -u +%Y%m%dT%H%M%SZ).log"
  echo "[$(date '+%F %T')] bật $group.$role cổng $port (GPU ${CUDA_VISIBLE_DEVICES:-mặc định}) -> $launch"
  if command -v setsid > /dev/null 2>&1; then
    setsid bash scripts/serve_vllm.sh "$group" "$role" "$port" > "$launch" 2>&1 &
  else
    bash scripts/serve_vllm.sh "$group" "$role" "$port" > "$launch" 2>&1 &
  fi
  SERVER_PID=$!
  SERVER_PGID=$(ps -o pgid= "$SERVER_PID" 2> /dev/null | tr -d ' ')
  SERVER_ID=""
  for _ in $(seq 1 360); do
    if [ -z "$SERVER_ID" ]; then
      SERVER_ID=$(grep -o 'srv-[0-9TZ]*-[0-9a-f]*' "$launch" 2> /dev/null | head -1 || true)
    fi
    if ! kill -0 "$SERVER_PID" 2> /dev/null; then
      wait "$SERVER_PID" 2> /dev/null; local rc=$?
      echo "server dừng sớm (mã $rc; 3 = tổ hợp bị cấm, 4 = lệch kế hoạch), xem $launch" >&2
      SERVER_PID=""; return 1
    fi
    final="outputs/servers/${SERVER_ID}.final.json"
    if [ -n "$SERVER_ID" ] && [ -f "$final" ] && curl -sf "http://localhost:${port}/v1/models" > /dev/null; then
      if python -c "import json,sys; sys.exit(0 if json.load(open('$final', encoding='utf-8')).get('consistent') else 1)"; then
        echo "[$(date '+%F %T')] server $SERVER_ID sẵn sàng (manifest đã finalize)"; return 0
      fi
      echo "server $SERVER_ID lệch kế hoạch (xem $final)" >&2; stop_server; return 1
    fi
    sleep 10
  done
  echo "server không lên sau 1 giờ" >&2; stop_server; return 1
}

stop_server() {
  if [ -n "$SERVER_PID" ]; then
    local pg=""
    if [ -n "$SERVER_PGID" ] && [ "$SERVER_PGID" != "$(ps -o pgid= $$ | tr -d ' ')" ]; then
      pg=$SERVER_PGID
      kill -TERM -- "-$pg" 2> /dev/null || true
    else
      kill -TERM "$SERVER_PID" 2> /dev/null || true
    fi
    wait "$SERVER_PID" 2> /dev/null || true
    SERVER_PID=""; SERVER_PGID=""
    _wait_gpu_free "$pg"   # trả bộ nhớ GPU trước khi bật mô hình tiếp theo
  fi
}
trap stop_server EXIT

purge_hf_cache() {  # purge_hf_cache <group> <role>...: only on Colab/Kaggle (never the home cache)
  local group=$1; shift
  local plat; plat=$(python -c "from ecgmeta.io_utils import detect_platform as d; print(d())")
  if [ "$plat" = "local" ] && [ "${ECGMETA_PURGE_HF:-0}" != "1" ]; then return 0; fi
  local role id
  for role in "$@"; do
    id=$(python -c "from ecgmeta.config import models; print(models()['$group']['$role']['hf_id'])")
    local d="${HF_HOME:-$HOME/.cache/huggingface}/hub/models--${id//\//--}"
    if [ -d "$d" ]; then echo "[queue] xóa cache HF $d"; rm -rf "$d"; fi
  done
}

step() {  # step <tên>: in mốc thời gian (ghi tốc độ thật vào LOG.md / RULES.md mục 5.7)
  echo; echo "==== [$(date '+%F %T')] $* ===="
}

want() {  # want <bước>...: true nếu một trong các bước được chọn (không có đối số = chạy tất cả)
  [ ${#STEPS[@]} -eq 0 ] && return 0
  want_only "$@"
}

want_only() {  # want_only <bước>...: chỉ khi được gọi tên (bước không thuộc lượt chạy "tất cả", vd. bench)
  local s w; for s in "${STEPS[@]}"; do for w in "$@"; do [ "$s" = "$w" ] && return 0; done; done; return 1
}

yaml_get() {  # yaml_get <config> <python expression on c>: one value of configs/<config>.yaml
  python -c "from ecgmeta.config import load_yaml; c = load_yaml('$1'); v = $2; print(' '.join(map(str, v)) if isinstance(v, (list, tuple)) else v)"
}
