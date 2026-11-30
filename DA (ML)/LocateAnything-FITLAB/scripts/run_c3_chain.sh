#!/usr/bin/env bash
# C3 chain without the tmux queue (the coder container has no tmux): extract train shards,
# extract heldout shards, train the head. Each step waits for NEED_GB free VRAM first and
# extraction always passes --resume, so re-running this script after a crash or a container
# reset continues where it stopped (finished extractions are skipped by c3_extract itself).
#   setsid nohup bash scripts/run_c3_chain.sh > runs/$(hostname)/c3_chain_$(date +%m%d_%H%M).log 2>&1 < /dev/null &
#   DRY=1 bash scripts/run_c3_chain.sh     # print the steps only
# Env: PER_TRAIN (1500), PER_HELDOUT (200), EPOCHS (10), NEED_GB (10 train / 11 heldout extract, 3 for train),
#      MAX_TRIES per step (3, VRAM failures only), WAIT_MAX_MIN (240), TAG (v1) -> $SHARED/cache/c3/{train,heldout}_$TAG.
# C3 v2 (visual cross-attention head): HEAD=v2 (TAG defaults to v2) extracts with
#   --visual-states (shards ~35 GB for the default train set, VIS_POOL=2 -> ~9 GB) and trains with
#   scripts/c3_train_v2.py (V1_HEAD: v1 head.pt reported next to v2; EPOCHS default 12).
set -uo pipefail
cd "$(dirname "$0")/.."
export LA_VENV="${LA_VENV:-$PWD/.venv312}"
source env/fitlab.env
export TMPDIR="${TMPDIR:-$PWD/runs/tmp}"; mkdir -p "$TMPDIR"
HEAD=${HEAD:-v1}
if [ "$HEAD" = v2 ]; then TAG=${TAG:-v2}; else TAG=${TAG:-v1}; fi
EXTRA_EXTRACT=()
[ "$HEAD" = v2 ] && EXTRA_EXTRACT=(--visual-states --vis-pool "${VIS_POOL:-1}" --shard-size "${SHARD_SIZE:-5000}")
TRAIN_DIR=$SHARED/cache/c3/train_$TAG
HELD_DIR=$SHARED/cache/c3/heldout_$TAG
MAX_TRIES=${MAX_TRIES:-3}

log() { echo "[c3chain $(date '+%F %T')] $*"; }

free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk '{print int($1/1024)}'; }

wait_vram() {  # wait_vram NEED_GB: 1 after WAIT_MAX_MIN (240) so a hook never blocks its caller forever
  local need=$1 n=0 max=$(( ${WAIT_MAX_MIN:-240} * 2 ))
  while [ "$(free_gb)" -lt "$need" ]; do
    [ "$n" -ge "$max" ] && { log "gave up waiting for ${need} GB after ${WAIT_MAX_MIN:-240} min"; return 1; }
    [ $((n % 20)) -eq 0 ] && log "waiting for ${need} GB free (now $(free_gb) GB)"
    n=$((n + 1)); sleep 30
  done
}

# Retry only VRAM problems (exit 3 or an OOM in the step log), as run_c2_chain.sh does since
# 2026-10-30: a deterministic error would otherwise burn MAX_TRIES x (load + 10 min) of GPU slot.
retryable() {  # retryable RC LOG
  [ "$1" -eq 3 ] && return 0
  [ -f "$2" ] && tail -n 300 "$2" | grep -qE "OutOfMemoryError|CUDA out of memory" && return 0
  return 1
}

# extract_done DIR: finished extraction (meta.json complete), so the step needs no VRAM wait
extract_done() {
  python - "$1/meta.json" <<'PY' 2>/dev/null
import json, sys
sys.exit(0 if json.load(open(sys.argv[1])).get("complete") is True else 1)
PY
}

step() {  # step NAME NEED_GB CMD...
  local name=$1 need=$2; shift 2
  if [ -n "${DRY:-}" ]; then log "DRY $name (need ${need} GB): $*"; return 0; fi
  local slog="$TMPDIR/c3chain_${name}_$$.log" rc
  for try in $(seq 1 "$MAX_TRIES"); do
    wait_vram "$need" || return 1
    log "$name: start (try $try/$MAX_TRIES, free $(free_gb) GB)"
    "$@" 2>&1 | tee "$slog"; rc=${PIPESTATUS[0]}
    log "$name: exit $rc"
    [ "$rc" -eq 0 ] && return 0
    retryable "$rc" "$slog" || { log "$name: not a VRAM problem; giving up"; return 1; }
    [ "$try" -lt "$MAX_TRIES" ] && sleep 600
  done
  return 1
}

log "python $(command -v python), out $TRAIN_DIR $HELD_DIR"
extract_done "$TRAIN_DIR" && log "extract_train: already complete" || \
step extract_train "${NEED_GB:-10}" python scripts/c3_extract.py --split train \
  --per-dataset "${PER_TRAIN:-1500}" --out "$TRAIN_DIR" --resume "${EXTRA_EXTRACT[@]}" || exit 1
extract_done "$HELD_DIR" && log "extract_heldout: already complete" || \
step extract_heldout "${NEED_GB:-11}" python scripts/c3_extract.py --split heldout \
  --per-dataset "${PER_HELDOUT:-200}" --out "$HELD_DIR" --resume "${EXTRA_EXTRACT[@]}" || exit 1
if [ "$HEAD" = v2 ]; then
  V1_ARGS=()
  [ -n "${V1_HEAD:-}" ] && V1_ARGS=(--v1-head "$V1_HEAD")
  step train_v2 "${TRAIN_NEED_GB:-6}" python scripts/c3_train_v2.py --train "$TRAIN_DIR" --val "$HELD_DIR" \
    --epochs "${EPOCHS:-12}" "${V1_ARGS[@]}" || exit 1
else
  step train 3 python scripts/c3_train.py --train "$TRAIN_DIR" --val "$HELD_DIR" \
    --epochs "${EPOCHS:-10}" || exit 1
fi
log "done"
