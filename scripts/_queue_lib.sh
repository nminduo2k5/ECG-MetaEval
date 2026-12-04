#!/usr/bin/env bash
# Hàm dùng chung cho gpu_queue_A.sh / gpu_queue_B.sh: bật server, chờ sẵn sàng, tắt server.
mkdir -p logs
SERVER_PID=""

start_server() {  # start_server <group> <role> <port>
  local group=$1 role=$2 port=$3
  echo "[$(date '+%F %T')] bật $group.$role cổng $port (GPU ${CUDA_VISIBLE_DEVICES:-mặc định})"
  bash scripts/serve_vllm.sh "$group" "$role" "$port" > "logs/vllm_${role}_${port}.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 360); do
    if curl -sf "http://localhost:${port}/v1/models" > /dev/null; then
      echo "[$(date '+%F %T')] server sẵn sàng"; return 0
    fi
    if ! kill -0 "$SERVER_PID" 2> /dev/null; then
      echo "server dừng sớm, xem logs/vllm_${role}_${port}.log"; return 1
    fi
    sleep 10
  done
  echo "server không lên sau 1 giờ"; stop_server; return 1
}

stop_server() {
  if [ -n "$SERVER_PID" ]; then
    kill "$SERVER_PID" 2> /dev/null || true
    wait "$SERVER_PID" 2> /dev/null || true
    SERVER_PID=""
    sleep 15   # trả bộ nhớ GPU trước khi bật mô hình tiếp theo
  fi
}
trap stop_server EXIT

step() {  # step <tên>: in mốc thời gian (ghi tốc độ thật vào LOG.md / RULES.md mục 5.7)
  echo; echo "==== [$(date '+%F %T')] $* ===="
}

want() {  # want <số bước>: true nếu bước được chọn (không có đối số = chạy tất cả)
  [ ${#STEPS[@]} -eq 0 ] && return 0
  local s; for s in "${STEPS[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1
}
