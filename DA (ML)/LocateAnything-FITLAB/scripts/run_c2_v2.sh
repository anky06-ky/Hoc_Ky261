#!/usr/bin/env bash
# C2 v2 gates G0-G2 for seed 0 (notes/design/c2_v2.md), slotted between v1 chain steps (Phong,
# 2026-11-02): stop the v1 chain and its watchdog first (the running v1 eval is detached and keeps
# going), then this script
#   0. waits for the v1 step in progress (WAIT_KEY, default eval_c2_ocr_gt_s0) to write exit_code
#   G0. pseudo labels for configs/c2_v2.yaml (cache/c2/pseudo_v2.jsonl, resumes past the v1 rows)
#       + the stock COCO held-out baseline for checkpoint selection (scripts/c2_select.py --stock)
#   G1. trains c2_v2 seed 0 (2 epochs, grab mode as in run_c2_chain.sh), then c2_select.py picks
#       the epoch that passes the COCO guard (exit 4: none does -> G2 skipped)
#   G2. quick eval of the selected adapter: Dense200 + COCO bal, fast/hybrid, greedy + seed 0
#   end. relaunches the v1 chain and its watchdog (they resume where they stopped), also on failure.
#   setsid nohup bash scripts/run_c2_v2.sh > runs/$(hostname)/c2_v2_$(date +%m%d_%H%M).log 2>&1 < /dev/null &
# State: cache/c2/v2_state/ (STATUS, <step>.run_dir). Rerunning skips finished steps.
# Env: WAIT_KEY, N_COCO (30, held-out COCO images for selection), NEED_GB_PSEUDO (10), NEED_GB_EVAL (9.5), NEED_GB_TRAIN (v1 smoke peak + VRAM_MARGIN_GB 1.5),
#      MAX_TRIES (20), GRAB_POLL_S (5), GRAB_WAIT_MIN (1440), RESUME_V1 (1).
set -uo pipefail
cd "$(dirname "$0")/.."
export LA_VENV="${LA_VENV:-$PWD/.venv312}"
source env/fitlab.env
export TMPDIR="${TMPDIR:-$PWD/runs/tmp}"; mkdir -p "$TMPDIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MAX_TRIES=${MAX_TRIES:-20}
CKPT_DIR=$SHARED/cache/c2/ckpt
V1_STATE=$SHARED/cache/c2/chain_state
STATE_DIR=$SHARED/cache/c2/v2_state; mkdir -p "$STATE_DIR"
STATUS=$STATE_DIR/STATUS
WAIT_KEY=${WAIT_KEY:-eval_c2_ocr_gt_s0}
NEED_EVAL=${NEED_GB_EVAL:-9.5}
N_COCO=${N_COCO:-30}
LAST_LOG=""
LOG_OFFSET=0

log() { echo "[c2v2 $(date '+%F %T')] $*"; }
status() { log "$*"; echo "$(date '+%F %T') $*" > "$STATUS"; }

resume_v1() {
  [ "${RESUME_V1:-1}" = "1" ] || return 0
  pgrep -f '^bash scripts/run_c2_chain.sh' > /dev/null || {
    local l="runs/$(hostname)/c2_chain_$(date +%m%d_%H%M).log"
    log "relaunching the v1 chain -> $l"
    setsid nohup bash scripts/run_c2_chain.sh > "$l" 2>&1 < /dev/null &
  }
  pgrep -f '^bash scripts/c2_watchdog.sh' > /dev/null || {
    log "relaunching the v1 watchdog"
    setsid nohup bash scripts/c2_watchdog.sh >> "runs/$(hostname)/c2_watchdog.log" 2>&1 < /dev/null &
  }
}
fail() { status "FAILED: $*"; resume_v1; exit 1; }

mark_log() { LAST_LOG=$1; LOG_OFFSET=$(stat -c%s "$1" 2>/dev/null || echo 0); }

retryable() {  # exit 3 (no VRAM) or an OOM / NO_VRAM in what this attempt appended to its log
  [ "$1" -eq 3 ] && return 0
  [ "$1" -eq 4 ] && return 1  # c2_select: no epoch passes the guard
  [ -n "$LAST_LOG" ] && [ -f "$LAST_LOG" ] && \
    tail -c "+$((LOG_OFFSET + 1))" "$LAST_LOG" | tail -n 300 | grep -qE "NO_VRAM|OutOfMemoryError|CUDA out of memory" && return 0
  return 1
}

step() {  # step NAME CMD...: retried on VRAM shortage only; returns the command's last exit code
  local name=$1; shift
  for try in $(seq 1 "$MAX_TRIES"); do
    status "$name: running (try $try/$MAX_TRIES)"
    LAST_LOG=""; LOG_OFFSET=0
    "$@"; local rc=$?
    log "$name: exit $rc"
    { [ $rc -eq 0 ] || ! retryable "$rc"; } && return "$rc"
    log "$name: VRAM shortage, retry in 10 min"; sleep 600
  done
  return 3
}

# 0. the v1 step in progress (detached eval) finishes first: one GPU job of ours at a time
f="$V1_STATE/$WAIT_KEY.run_dir"
if [ -f "$f" ]; then
  rd="$(cat "$f")"
  while [ ! -f "$rd/exit_code" ]; do status "waiting for v1 $WAIT_KEY ($rd)"; sleep 300; done
  log "v1 $WAIT_KEY ended with exit $(cat "$rd/exit_code")"
fi

# G0. pseudo labels + stock selection baseline
if [ -f cache/c2/pseudo_v2.jsonl.done ]; then log "pseudo_v2: already done"; else
  pseudo() {
    mark_log "$STATE_DIR/pseudo.log"
    python scripts/c2_pseudolabel.py --config configs/c2_v2.yaml --min-free-vram-gb "${NEED_GB_PSEUDO:-10}" \
      --wait-free-vram-max-min "${GRAB_WAIT_MIN:-1440}" 2>&1 | tee -a "$LAST_LOG"
    return "${PIPESTATUS[0]}"
  }
  step pseudo pseudo || fail "pseudo labels (log $STATE_DIR/pseudo.log)"
fi
select_stock() {
  mark_log "$STATE_DIR/select_stock.log"
  python scripts/c2_select.py --config configs/c2_v2.yaml --stock --n-coco "$N_COCO" --min-free-vram-gb "$NEED_EVAL" \
    --wait-free-vram-max-min "${GRAB_WAIT_MIN:-1440}" --poll-s "${GRAB_POLL_S:-5}" 2>&1 | tee -a "$LAST_LOG"
  return "${PIPESTATUS[0]}"
}
step select_stock select_stock || fail "stock selection baseline (log $STATE_DIR/select_stock.log)"

# G1. train seed 0 (run dir like run_c2_chain.sh arm_run_dir: NFS checkpoints, seeds [0], grab)
NEED_TRAIN=${NEED_GB_TRAIN:-$(python - "$(cat "$V1_STATE/c2_ocr_smoke.run_dir")/train/smoke.json" "${VRAM_MARGIN_GB:-1.5}" <<'EOF'
import json, math, sys
d = json.load(open(sys.argv[1]))
peak = max(v["peak_mb_max"] for v in d["by_length"].values()) / 1024
print(math.ceil((peak + float(sys.argv[2])) * 2) / 2)
EOF
)} || fail "no training VRAM need (v1 smoke.json)"
f="$STATE_DIR/c2_v2_s0.run_dir"
if [ -f "$f" ] && [ -d "$(cat "$f")" ]; then trd="$(cat "$f")"; else
  trd="$(python -m la.runner.rundir create --job c2_v2_s0)" || fail "run dir"
  sed -e "s#dir: \"/var/tmp/\${USER}/la/ckpt\"#dir: \"$CKPT_DIR\"#" -e "s/^  seeds: \[0, 1, 2\]/  seeds: [0]/" \
    configs/c2_v2.yaml > "$trd/config.yaml"
  grep -q "$CKPT_DIR" "$trd/config.yaml" && grep -q "^  seeds: \[0\]" "$trd/config.yaml" || fail "config rewrite in $trd"
  echo "$trd" > "$f"
fi
python - "$trd/config.yaml" "$NEED_TRAIN" "${GRAB_POLL_S:-5}" "${GRAB_WAIT_MIN:-1440}" "${VRAM_MARGIN_GB:-1.5}" <<'EOF' || fail "grab settings"
import sys, yaml
path, need, poll, wait, margin = sys.argv[1], *map(float, sys.argv[2:])
cfg = yaml.safe_load(open(path))
cfg.setdefault("runtime", {}).update(min_free_vram_gb=need, vram_poll_s=poll, wait_free_vram_max_min=wait,
                                     reserve_vram_gb=max(need - margin, 0.0))
yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
EOF
train() {
  mark_log "$trd/log.txt"
  [ "$(cat "$trd/exit_code" 2>/dev/null)" = "0" ] && { log "c2_v2_s0: already trained ($trd)"; return 0; }
  rm -f "$trd/exit_code"
  log "c2_v2_s0: run dir $trd, needs $NEED_TRAIN GB"
  python scripts/train.py --run-dir "$trd" 2>&1 | tee -a "$trd/log.txt"
  local rc=${PIPESTATUS[0]}; echo "$rc" > "$trd/exit_code"; return "$rc"
}
step c2_v2_s0 train || fail "c2_v2_s0 training (log $trd/log.txt)"

select_epochs() {
  mark_log "$STATE_DIR/select_s0.log"
  python scripts/c2_select.py --run-dir "$trd" --seed 0 --n-coco "$N_COCO" --min-free-vram-gb "$NEED_EVAL" \
    --wait-free-vram-max-min "${GRAB_WAIT_MIN:-1440}" --poll-s "${GRAB_POLL_S:-5}" 2>&1 | tee -a "$LAST_LOG"
  return "${PIPESTATUS[0]}"
}
step select_s0 select_epochs; rc=$?
if [ $rc -eq 4 ]; then
  status "G1 FAILED: no epoch of c2_v2_s0 passes the COCO guard ($trd/train/seed0/selection.json); G2 skipped"
  resume_v1; exit 0
fi
[ $rc -eq 0 ] || fail "selection (log $STATE_DIR/select_s0.log)"

# G2. quick eval of the selected adapter on Dense200 + COCO bal
f="$STATE_DIR/eval_quick_s0.run_dir"
if [ -f "$f" ] && [ -d "$(cat "$f")" ]; then erd="$(cat "$f")"; else
  erd="$(python -m la.runner.rundir create --job c2_v2_quick_s0)" || fail "eval run dir"
  python - configs/c2_eval_bal.yaml "$erd/config.yaml" "$trd/train/seed0/selected_adapter" "$NEED_EVAL" \
    "${GRAB_POLL_S:-5}" "${GRAB_WAIT_MIN:-1440}" <<'EOF' || fail "eval config"
import sys, yaml
src, dst, adapter, need, poll, wait = sys.argv[1], sys.argv[2], sys.argv[3], *map(float, sys.argv[4:])
cfg = yaml.safe_load(open(src))
cfg["job"] = "c2_v2_quick"
cfg["model"]["adapter"] = adapter
cfg["data"]["datasets"] = ["Dense200", "COCO"]
cfg["generation"].update(modes=["fast", "hybrid"], seeds=[0], mode_seeds={})
cfg["runtime"].update(min_free_vram_gb=need, vram_poll_s=poll, wait_free_vram_max_min=wait, reserve_vram_gb=need)
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False)
EOF
  echo "$erd" > "$f"
fi
quick_eval() {
  mark_log "$erd/log.txt"
  [ "$(cat "$erd/exit_code" 2>/dev/null)" = "0" ] && return 0
  rm -f "$erd/exit_code"
  bash scripts/run_eval.sh "$erd/config.yaml" --resume "$erd" --yes > "$erd/launcher.out" 2>&1 \
    || { cat "$erd/launcher.out"; return 1; }
  sleep 30
  while [ ! -f "$erd/exit_code" ]; do sleep 60; done
  return "$(cat "$erd/exit_code")"
}
step eval_quick_s0 quick_eval || fail "G2 quick eval (log $erd/log.txt)"
status "DONE: G0-G2 of c2_v2 seed 0 (selection $trd/train/seed0/selection.json, quick eval $erd)"
resume_v1
