#!/usr/bin/env bash
# Bật server vLLM cho một mô hình trong configs/models.yaml (mục 6.2).
#     bash scripts/serve_vllm.sh judges main            # backbone chính
#     bash scripts/serve_vllm.sh judges q30b_4bit 8001
#     bash scripts/serve_vllm.sh rewriters main
#     bash scripts/serve_vllm.sh report_generators PULSE-7B
# Mỗi GPU chỉ giữ MỘT mô hình (mục 1). Chọn GPU bằng CUDA_VISIBLE_DEVICES=0|1.
set -euo pipefail
GROUP=${1:?group: judges|rewriters|report_generators}
ROLE=${2:?role, ví dụ main}
PORT=${3:-}

read -r HF_ID REVISION MAXLEN GPU_UTIL SEED DEFPORT EXTRA < <(python - "$GROUP" "$ROLE" <<'EOF'
import sys, yaml
from pathlib import Path
root = Path("configs")
m = yaml.safe_load((root / "models.yaml").read_text(encoding="utf-8"))
d = m["vllm_defaults"]; c = m[sys.argv[1]][sys.argv[2]]
rev = c.get("revision") or "TODO"
extra = " ".join(c.get("extra_args") or [])
print(c["hf_id"], rev, d["max_model_len"], d["gpu_memory_utilization"], d["seed"], d["port"], extra or "-")
EOF
)
PORT=${PORT:-$DEFPORT}
[ "$EXTRA" = "-" ] && EXTRA=""
REV_ARGS=()
if [ "$REVISION" = "TODO" ]; then
  echo "[cảnh báo] $GROUP.$ROLE chưa có revision trong configs/models.yaml: điền commit hash HF trước khi chạy thật" >&2
else
  REV_ARGS=(--revision "$REVISION" --tokenizer-revision "$REVISION")   # tokenizer pinned too
fi
echo "vllm serve $HF_ID port $PORT (vllm $(python -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo '?'))"
# --enable-prefix-caching: hướng dẫn dài của rubric đặt ở đầu prompt, báo cáo ở cuối -> dùng lại prefix
exec vllm serve "$HF_ID" "${REV_ARGS[@]}" --max-model-len "$MAXLEN" --gpu-memory-utilization "$GPU_UTIL" \
  --enable-prefix-caching --seed "$SEED" --port "$PORT" $EXTRA
