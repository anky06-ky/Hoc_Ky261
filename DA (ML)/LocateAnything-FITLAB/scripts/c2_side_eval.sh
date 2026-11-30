#!/usr/bin/env bash
# Side eval while a C2 training arm waits for VRAM (Phong, 2026-10-31): evaluate an already trained
# arm on bal with partial CPU offload in the VRAM that is left, and yield as soon as the GPU has
# room for the waiting training job, so training still runs alone.
#   setsid nohup bash scripts/c2_side_eval.sh c2_ocr 0 > runs/$(hostname)/c2_side_eval.log 2>&1 < /dev/null &
# The eval run dir is the one run_c2_chain.sh's eval_arm uses ($STATE_DIR/eval_<arm>_s<seed>.run_dir,
# same config), so the chain later resumes it fully resident. Offload changes placement only
# (numerically identical); timings of these records are not comparable.
# ARM c2_v2: source run dir from cache/c2/v2_state/c2_v2_s<seed>.run_dir and its selected_adapter,
# exactly like the chain's eval_v2 (state key eval_c2_v2_s<seed>).
# Yields (SIGINT to the eval, config restored to resident, exit_code removed) when
#   free VRAM + this eval's share >= the waiting job's need + YIELD_MARGIN_GB,
#   or the waiting job got the GPU / finished / its process (WAIT_PID) is gone,
#   or this script gets SIGTERM/SIGINT (then it yields the same way and exits 0).
# Exit: 0 = eval finished, yielded, or nothing to do; 1 = error (nothing left running).
# Env: BUDGET_GB (4.0, model.gpu_budget_gb), YIELD_MARGIN_GB (0.3), POLL_S (10),
#   the waiting job, either
#     TRAIN_ARM (c2_ocr_gt_s<seed>; its run dir's min_free_vram_gb is the need), or
#     TRAIN_NEED_GB + WAIT_RUN_DIR (+ WAIT_PID): need and run dir given directly (side_worker.sh);
#   RUN_EVAL_ARGS (extra run_eval.sh args, e.g. --parallel when the waiting job is itself a
#     run_eval.sh eval whose pid file would make run_eval.sh refuse),
#   SIDE_HIDE_PID (0; 1: move RD/pid to RD/side_pid once started, so a chain eval launched via
#     run_eval.sh while this one is still stopping does not refuse and fail the chain),
#   SIDE_STATE_DIR / SIDE_V2_STATE / RUN_EVAL (tests: state dirs and launcher path).
set -uo pipefail
cd "$(dirname "$0")/.."
export LA_VENV="${LA_VENV:-$PWD/.venv312}"
source env/fitlab.env
export TMPDIR="${TMPDIR:-$PWD/runs/tmp}"
ARM=${1:?arm, e.g. c2_ocr}; SEED=${2:?seed}
BUDGET=${BUDGET_GB:-4.0}
SHARE=$(awk -v b="$BUDGET" 'BEGIN{print b + 2.0}')     # measured: budget 5 -> process ~7 GB (offload reserve, context)
MARGIN=${YIELD_MARGIN_GB:-0.3}
POLL=${POLL_S:-10}
STATE_DIR=${SIDE_STATE_DIR:-$SHARED/cache/c2/chain_state}
V2_STATE=${SIDE_V2_STATE:-$SHARED/cache/c2/v2_state}
RUN_EVAL=${RUN_EVAL:-scripts/run_eval.sh}
KEY=eval_${ARM}_s$SEED

log() { echo "[side_eval $(date '+%F %T')] $*"; }
free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk '{print $1/1024}'; }
ge() { awk -v a="$1" -v b="$2" 'BEGIN{exit !(a >= b)}'; }

STOP_REQ=0
trap 'STOP_REQ=1' TERM INT

# source (trained) run dir and adapter, as in run_c2_chain.sh eval_arm / eval_v2
if [ "$ARM" = "c2_v2" ]; then
  trd="$(cat "$V2_STATE/c2_v2_s$SEED.run_dir")" || { log "no run dir for c2_v2_s$SEED"; exit 1; }
  AD=selected_adapter
else
  trd="$(cat "$STATE_DIR/${ARM}_s$SEED.run_dir")" || { log "no run dir for ${ARM}_s$SEED"; exit 1; }
  AD=best_adapter
fi
[ "$(cat "$trd/exit_code" 2>/dev/null)" = "0" ] || { log "${ARM}_s$SEED not finished"; exit 1; }
[ -d "$trd/train/seed$SEED/$AD" ] || { log "no $AD in $trd"; exit 1; }

# the waiting job: given directly, or the training arm TRAIN_ARM
if [ -n "${TRAIN_NEED_GB:-}" ]; then
  train_rd=${WAIT_RUN_DIR:?WAIT_RUN_DIR is needed with TRAIN_NEED_GB}
  TRAIN_KEY=$(basename "$train_rd")
  TRAIN_NEED=$TRAIN_NEED_GB
else
  TRAIN_KEY=${TRAIN_ARM:-c2_ocr_gt_s$SEED}
  train_rd="$(cat "$STATE_DIR/$TRAIN_KEY.run_dir")" || { log "no run dir for $TRAIN_KEY"; exit 1; }
  TRAIN_NEED=$(sed -n -E 's/^ *min_free_vram_gb: ([0-9.]+)/\1/p' "$train_rd/config.yaml" | head -1)
fi
[ -n "$TRAIN_NEED" ] || { log "need of $TRAIN_KEY unknown"; exit 1; }
[ -f "$train_rd/exit_code" ] && { log "$TRAIN_KEY already ended; nothing to fill in"; exit 0; }
log "waiting job $TRAIN_KEY needs $TRAIN_NEED GB; eval budget $BUDGET GB (share ~$SHARE GB)"

# eval run dir, created exactly like run_c2_chain.sh eval_run
f="$STATE_DIR/$KEY.run_dir"
if [ -f "$f" ] && [ -d "$(cat "$f")" ]; then rd="$(cat "$f")"; else
  rd="$(python -m la.runner.rundir create --job "c2_eval_bal_${ARM}_s$SEED")" || exit 1
  sed -e "s#\${P4_RUN_DIR}#$trd#" -e "s#\${SEED}#$SEED#" -e "s#/best_adapter\$#/$AD#" \
      -e "s/min_free_vram_gb: [0-9.]*/min_free_vram_gb: ${NEED_GB_EVAL:-11}/" configs/c2_eval_bal.yaml > "$rd/config.yaml"
  grep -q "train/seed$SEED/$AD\$" "$rd/config.yaml" || { log "adapter not set in $rd/config.yaml"; exit 1; }
  echo "$rd" > "$f"
fi
[ "$(cat "$rd/exit_code" 2>/dev/null)" = "0" ] && { log "$KEY already done ($rd)"; exit 0; }
[ -f "$rd/config.resident.yaml" ] || cp "$rd/config.yaml" "$rd/config.resident.yaml"

restore() {
  cp "$rd/config.resident.yaml" "$rd/config.yaml" && rm -f "$rd/config.resident.yaml"
  if [ "$(cat "$rd/exit_code" 2>/dev/null)" != "0" ]; then rm -f "$rd/exit_code"; fi   # chain resumes it
  rm -f "$rd/pid" "$rd/side_pid"  # else run_eval.sh may see the pid alive (zombie or reused) and refuse
  log "config restored to resident ($rd)"
}

# offload budget; reserve_vram_gb 0: a chain-created config may carry the resident GRAB reserve
python - "$rd/config.yaml" "$BUDGET" "$SHARE" <<'EOF' || { restore; exit 1; }
import sys, yaml
path, budget, share = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
cfg = yaml.safe_load(open(path))
cfg["model"]["gpu_budget_gb"] = budget
cfg["runtime"].update(min_free_vram_gb=share, wait_free_vram_max_min=1440)
if "reserve_vram_gb" in cfg["runtime"]:
    cfg["runtime"]["reserve_vram_gb"] = 0.0
yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
EOF
[ "$STOP_REQ" = "1" ] && { log "stop requested before start"; restore; exit 0; }
# shellcheck disable=SC2086
bash "$RUN_EVAL" "$rd/config.yaml" --resume "$rd" --yes ${RUN_EVAL_ARGS:-} > "$rd/launcher_side.out" 2>&1 \
  || { cat "$rd/launcher_side.out"; restore; exit 1; }
pid="$(cat "$rd/pid")" || { log "no pid file after launch"; restore; exit 1; }
if [ "${SIDE_HIDE_PID:-0}" = "1" ]; then mv -f "$rd/pid" "$rd/side_pid"; fi
log "eval started: pid $pid, run dir $rd"
started=$(date +%s)

while true; do
  sleep "$POLL" & wait $!            # wait (not a foreground sleep) so SIGTERM is handled at once
  if [ -f "$rd/exit_code" ]; then
    log "eval ended by itself, exit $(cat "$rd/exit_code")"; restore; exit 0
  fi
  why=""
  [ "$STOP_REQ" = "1" ] && why="stop requested"
  [ -z "$why" ] && [ -f "$train_rd/exit_code" ] && why="$TRAIN_KEY ended"
  [ -z "$why" ] && [ -n "${WAIT_PID:-}" ] && ! kill -0 "$WAIT_PID" 2>/dev/null && why="$TRAIN_KEY process $WAIT_PID gone"
  # the waiting job's last [gpu] line stops being "... needed; polling ..." once it got its VRAM:
  # "... MB free, continuing", followed within seconds by "reserved ... MB for this job"
  [ -z "$why" ] && [ "$(stat -c %Y "$train_rd/log.txt" 2>/dev/null || echo 0)" -gt "$started" ] && \
    tail -c 20000 "$train_rd/log.txt" 2>/dev/null | tr '\r' '\n' | grep '\[gpu\]' | tail -1 \
      | grep -qE "continuing|reserved|could not reserve" \
    && why="$TRAIN_KEY got the GPU"
  fr=$(free_gb)
  [ -n "$fr" ] || fr=0
  # our share counts only once the eval is on the GPU (a pred written since this start);
  # while it still loads it holds ~nothing and yielding would not help the training job
  share=0
  [ -f "$rd/preds.jsonl" ] && [ "$(stat -c %Y "$rd/preds.jsonl" 2>/dev/null || echo 0)" -gt "$started" ] && share=$SHARE
  [ -z "$why" ] && ge "$(awk -v a="$fr" -v s="$share" 'BEGIN{print a + s}')" \
    "$(awk -v n="$TRAIN_NEED" -v m="$MARGIN" 'BEGIN{print n + m}')" && why="free $fr GB + our ~$share GB fits $TRAIN_KEY"
  [ -z "$why" ] && continue
  log "yielding: $why"
  kill -INT -- "-$pid" 2>/dev/null || kill -INT "$pid" 2>/dev/null
  for _ in $(seq 1 60); do [ -f "$rd/exit_code" ] && break; sleep 5; done
  if [ ! -f "$rd/exit_code" ]; then log "eval did not stop on SIGINT; SIGTERM"; kill -TERM -- "-$pid" 2>/dev/null; sleep 20; fi
  restore
  exit 0
done
