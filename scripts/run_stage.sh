#!/usr/bin/env bash
# Chạy một stage GPU (src/ecgmeta/stages.py) trong venv của phiên. scripts/notebook_main.py gọi file này; chạy tay:
#     WORK=/content/ecgmeta ECGMETA_STATE=/content/state bash scripts/run_stage.sh rubrics_main
# 1. kích hoạt $ECGMETA_VENV (mặc định $WORK/venv): mọi `python` / `vllm` của hàng đợi là của venv đó, không phải Python
#    hệ thống của Colab/Kaggle; dừng nếu sys.prefix khác venv
# 2. ECGMETA_PROFILE (nhận từ GPU), ECGMETA_SESSION (+ manifest outputs/sessions/<phiên>.json)
# 3. scripts/preflight.py --stage (FAIL -> dừng, mã 5)
# 4. các lệnh của stage (`python -m ecgmeta.stages commands <stage>`), theo thứ tự; lệnh lỗi -> dừng
# 5. runtime session-end (mã thoát, số giờ). Mã 75 = hàng đợi dừng vì hết giờ phiên: chạy lại stage để làm tiếp
# Biến tùy chọn: CRIMSON_PY / GREEN_PY / RATESCORE_PY (mặc định: venv riêng trong $WORK nếu có), GEN_COMMAND_<mô hình>
# (mặc định theo scripts/generators/setup_*.sh), SHARD=i/n, E5_BACKBONES, A7_PARTS, BENCH_MODELS.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
STAGE=${1:?stage: python -m ecgmeta.stages list}
VENV=${ECGMETA_VENV:-${WORK:+$WORK/venv}}
if [ -z "$VENV" ] || [ ! -f "$VENV/bin/activate" ]; then
  echo "[stage] không thấy venv (${VENV:-chưa đặt ECGMETA_VENV/WORK}): chạy scripts/bootstrap_env.sh trước" >&2
  exit 5
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
export ECGMETA_VENV=$VENV PATH="$VENV/bin:$PATH" PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PREFIX=$(python -c 'import sys; print(sys.prefix)')
if [ "$(cd "$PREFIX" && pwd -P)" != "$(cd "$VENV" && pwd -P)" ]; then
  echo "[stage] python chạy từ $PREFIX, không phải venv $VENV" >&2
  exit 5
fi
W=${WORK:-$(dirname "$VENV")}
for v in crimson green ratescore; do
  var="$(echo "$v" | tr '[:lower:]' '[:upper:]')_PY"
  if [ -z "${!var:-}" ] && [ -x "$W/venv-$v/bin/python" ]; then export "$var=$W/venv-$v/bin/python"; fi
done

if [ -z "${ECGMETA_PROFILE:-}" ]; then
  # a separate assignment: `export X=$(cmd) || exit` would hide the exit code of cmd
  ECGMETA_PROFILE=$(python -m ecgmeta.runtime detect) || { echo "[stage] không nhận được profile GPU" >&2; exit 5; }
fi
[ -n "$ECGMETA_PROFILE" ] || { echo "[stage] không nhận được profile GPU" >&2; exit 5; }
export ECGMETA_PROFILE
export ECGMETA_STAGE=$STAGE
export ECGMETA_SESSION=${ECGMETA_SESSION:-}
if [ -z "$ECGMETA_SESSION" ] || [ ! -f "outputs/sessions/$ECGMETA_SESSION.json" ]; then
  ECGMETA_SESSION=$(python -m ecgmeta.runtime session-start --stage "$STAGE") || exit 5
fi
export ECGMETA_SESSION

# report generators (adapter=command): defaults of scripts/generators/setup_*.sh for this profile
if [[ "$STAGE" == gen_* ]]; then
  GPUS=$(python -c "import os; from ecgmeta.runtime import get_profile; print(','.join(map(str, range(get_profile(os.environ['ECGMETA_PROFILE'])['gpu_count']))))")
  DT=$(python -c "import os; from ecgmeta.runtime import get_profile; print('bfloat16' if get_profile(os.environ['ECGMETA_PROFILE'])['bf16'] else 'float16')")
  export GEN_COMMAND_PULSE_7B=${GEN_COMMAND_PULSE_7B:-"$W/venv-pulse/bin/python scripts/generators/pulse.py --manifest {manifest} --repo $W/PULSE --model-dir $W/models/PULSE-7B"}
  export GEN_COMMAND_GEM=${GEN_COMMAND_GEM:-"$W/venv-gem/bin/python scripts/generators/gem.py --manifest {manifest} --repo $W/GEM --model-dir $W/models/GEM --gpus $GPUS"}
  export GEN_COMMAND_ECG_R1_8B=${GEN_COMMAND_ECG_R1_8B:-"$W/venv-ecgr1/bin/python scripts/generators/ecg_r1.py --manifest {manifest} --repo $W/ECG-R1 --dtype $DT"}
fi

echo "[stage] $STAGE | profile $ECGMETA_PROFILE | session $ECGMETA_SESSION | deadline ${ECGMETA_DEADLINE_UTC:-none}"
python scripts/preflight.py --stage "$STAGE"
rc=$?
if [ $rc -eq 0 ]; then
  mapfile -t CMDS < <(python -m ecgmeta.stages commands "$STAGE")
  for c in "${CMDS[@]}"; do
    echo "[stage] \$ $c"
    bash -c "$c"
    rc=$?
    if [ $rc -eq 75 ]; then echo "[stage] hết giờ phiên: stage CHƯA xong, chạy lại để làm tiếp (mã 75)" >&2; break; fi
    [ $rc -eq 0 ] || { echo "[stage] lệnh lỗi (mã $rc): $c" >&2; break; }
  done
else
  echo "[stage] preflight FAIL: không chạy stage" >&2
  rc=5
fi
python -m ecgmeta.runtime session-end --session "$ECGMETA_SESSION" --status "$rc" > /dev/null || true
echo "[stage] xong $STAGE (mã $rc)"
exit $rc
