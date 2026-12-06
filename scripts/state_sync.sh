#!/usr/bin/env bash
# Đồng bộ state của phiên GPU với nơi lưu bền (scripts/notebook_main.py tự làm việc này; file này để chạy tay).
#     bash scripts/state_sync.sh pull                 # resume: ráp lại state đã đẩy, không ghi đè
#     bash scripts/state_sync.sh push                 # đẩy phần mới một lần
#     bash scripts/state_sync.sh push-loop [giây]     # đẩy định kỳ tới khi có file $ECGMETA_STATE/.persist/stop
# Đích ($ECGMETA_STATE_TARGET, mặc định theo nền tảng):
#   Colab : /content/drive/MyDrive/ecgmeta/state/<stage>    (Drive đã mount)
#   Kaggle: hf:<user>/<repo-riêng-tư>/<stage>               (token HF_TOKEN_STATE, quyền ghi; không in ra)
# Cách lưu: phần (part) bất biến <file>@@g<thế hệ>@<đầu>-<cuối>; mỗi lần chỉ gửi byte mới của file ghi tiếp, không bao
# giờ dùng --delete hay ghi đè (src/ecgmeta/stages.py). Ở nhà: python -m ecgmeta.stages state assemble --target ... --out ...
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
ACTION=${1:?pull | push | push-loop}
STATE=${ECGMETA_STATE:?đặt ECGMETA_STATE}
STAGE=${ECGMETA_STAGE:-default}
if [ -z "${ECGMETA_STATE_TARGET:-}" ]; then
  if [ -d /content/drive/MyDrive ]; then
    ECGMETA_STATE_TARGET="/content/drive/MyDrive/ecgmeta/state/$STAGE"
  else
    echo "[state_sync] đặt ECGMETA_STATE_TARGET (Kaggle: hf:<user>/<repo>/$STAGE)" >&2; exit 2
  fi
fi
case "$ACTION" in
  pull) python -m ecgmeta.stages state pull --state "$STATE" --target "$ECGMETA_STATE_TARGET" ;;
  push) python -m ecgmeta.stages state push --state "$STATE" --target "$ECGMETA_STATE_TARGET" ;;
  push-loop)
    python -m ecgmeta.stages state push --state "$STATE" --target "$ECGMETA_STATE_TARGET" \
      --every "${2:-600}" --until-file "$STATE/.persist/stop" ;;
  *) echo "pull | push | push-loop" >&2; exit 2 ;;
esac
