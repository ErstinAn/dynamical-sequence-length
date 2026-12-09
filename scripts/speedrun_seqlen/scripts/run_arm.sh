#!/usr/bin/env bash
# usage: WORK=/path/to/work bash scripts/run_arm.sh <arm> <tag>
# One training run of <arm> on the 8 local GPUs; stdout+stderr -> $WORK/runs/<arm>_<tag>.out
# Exit 3 = wrong hardware/driver (no run). Otherwise the trainer's exit code (124 = timeout).
set -uo pipefail
ARM=$1; TAG=$2
: "${WORK:?set WORK}"
HERE=$(cd "$(dirname "$0")" && pwd)
source "$WORK/env.sh" || { echo "cannot source $WORK/env.sh (run setup_env.sh)"; exit 2; }
mkdir -p "$WORK/runs"
# Hardware guard: exactly 8 GPUs, all of the required model (default H200), driver >= 580.
REQUIRE_GPU=${REQUIRE_GPU:-H200}
GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)
NGPU=$(echo "$GPUS" | grep -c "$REQUIRE_GPU")
if [ "$NGPU" -ne 8 ] || [ "$(echo "$GPUS" | grep -c .)" -ne 8 ]; then
  echo "ABORT: need 8x $REQUIRE_GPU on this node, found:"; echo "$GPUS"; exit 3
fi
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
if [ "${DRV%%.*}" -lt 580 ]; then echo "ABORT: driver $DRV < 580 (CUDA 13 kernels slow or failing)"; exit 3; fi
OUT=$WORK/runs/${ARM}_${TAG}.out
(
  set -e
  # every experiment variable is set by the arm alone; nothing is inherited
  unset TRAIN_SEED NUM_SCHED NUM_SCHEDULED_ITERATIONS WS_SCHEDULE WS_EXT_LAST WINDOW_SCHEDULE VAL_LOSS_EVERY_ARM
  [ -n "${VAL_LOSS_EVERY:-}" ] && VAL_LOSS_EVERY_ARM=$VAL_LOSS_EVERY
  unset VAL_LOSS_EVERY
  source "$HERE/arms.sh"
  export DATA_PATH=$WORK/upstream
  # node-local compile caches: a network-FS cache made Track 2 compiles take 5-18 min per shape
  LC=${LOCAL_CACHE:-/tmp/$USER-seqlen-cache}
  export TORCHINDUCTOR_CACHE_DIR=$LC/inductor TRITON_CACHE_DIR=$LC/triton
  mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
  cd "$RUN_DIR"
  echo "gpu=$(echo "$GPUS" | head -1) x$NGPU driver=$DRV"
  echo "node_id=$(hostname | sha1sum | cut -c1-8)"   # hashed: identifies the node without naming it
  echo "arm=$ARM tag=$TAG date=$(date -Is) F=$F WINDOW_SCHEDULE=${WINDOW_SCHEDULE:-} WS_SCHEDULE=${WS_SCHEDULE:-} NUM_SCHEDULED_ITERATIONS=${NUM_SCHEDULED_ITERATIONS:-} NUM_SCHED=${NUM_SCHED:-} VAL_LOSS_EVERY=${VAL_LOSS_EVERY:-}"
  set +e
  timeout ${RUN_TIMEOUT:-120m} torchrun --standalone --nproc_per_node=8 "$F"
  rc=$?
  echo "run_arm: exit=$rc"
  exit $rc
) > "$OUT" 2>&1
rc=$?
echo "$(date -Is) $ARM $TAG rc=$rc $(grep -oE 'step:[0-9]+/[0-9]+ val_loss:\S+ train_time:\S+' "$OUT" | tail -1)"
exit $rc
