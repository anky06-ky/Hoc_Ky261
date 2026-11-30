#!/usr/bin/env bash
# Side worker (2026-11-04): fills the time one of our GPU jobs spends *waiting* for VRAM on the
# shared GPU with offloaded side evals (scripts/c2_side_eval.sh), and gets out of the way as soon
# as the waiting job can start, so training still runs alone.
#
#   setsid nohup bash scripts/side_worker.sh >> runs/$(hostname)/side_worker.log 2>&1 < /dev/null &
#   tail -f runs/$(hostname)/side_worker.log
#   kill -TERM <worker pid>        # yields a running side eval first (can take ~5 min), then exits
#
# Every LOOP_S (30 s):
#   1. List our processes (pgrep -u $UID) running scripts/{train,eval,c3_extract,c3_train,
#      c2_select,c2_pseudolabel}.py. A job with --run-dir RD whose RD/log.txt has as its last
#      [gpu] line "... MB free < N MB needed; polling ..." is *waiting* (need = N MB); waited =
#      min(age of log.txt, process age). Our own side eval (RD/config.resident.yaml present) is
#      "side". Anything else (loading, running on the GPU, no run dir, unreadable log) holds or may
#      hold the GPU: then nothing is started (training runs alone; never two GPU jobs of ours).
#   2. Act only with a waiting job that waited >= WAIT_MIN (10) min, no cooldown, free VRAM below
#      its need (else it is about to start) and free >= share (BUDGET_GB + 2.0) + LEAVE_GB (1.5),
#      so the others keep >= LEAVE_GB.
#   3. Take the first runnable queue item: "eval ARM SEED" lines from SIDE_QUEUE_FILE
#      (runs/$(hostname)/side_queue.txt, re-read every loop, # comments) or SIDE_QUEUE (';'
#      separated; default "eval c2_ocr 1;eval c2_ocr_gt 1"). Skipped: eval run dir already
#      exit_code 0; source arm not finished / no best_adapter (c2_v2: selected_adapter); the run
#      dir is in use (a live process with that --run-dir, or a live RD/pid or RD/side_pid); an item
#      that failed less than FAIL_COOL_S (3600) ago.
#   4. Run c2_side_eval.sh ARM SEED with the waiting job's need/run dir/pid (TRAIN_NEED_GB,
#      WAIT_RUN_DIR, WAIT_PID), SIDE_HIDE_PID=1 and run_eval.sh --parallel (the worker already
#      checked that no job of ours holds the GPU; the waiting job's own pid file would otherwise
#      make run_eval.sh refuse). It yields when free + share >= need + YIELD_MARGIN_GB, when the
#      waiting job got the GPU or ended, or on SIGTERM.
#   5. After a yield, SETTLE_S (90) later: if the waiting job is still polling (others took the
#      freed VRAM), cool down COOL_S (600) before the next start, so there is no thrashing.
# Single instance per host: flock on SIDE_LOCK ($LOCAL_SCRATCH/side_worker.lock, local disk).
# NFS glitches (missing/unreadable files, failing nvidia-smi) skip the loop, never crash it.
# Env: LOOP_S, WAIT_MIN, COOL_S, SETTLE_S, BUDGET_GB (4.0; 3.0 is too small), LEAVE_GB,
#   YIELD_MARGIN_GB (passed through), FAIL_COOL_S, SIDE_QUEUE, SIDE_QUEUE_FILE, SIDE_LOCK,
#   MAX_LOOPS (0 = forever; tests), SIDE_EVAL (tests), SIDE_STATE_DIR / SIDE_V2_STATE (tests).
set -uo pipefail
cd "$(dirname "$0")/.."
export LA_VENV="${LA_VENV:-$PWD/.venv312}"
source env/fitlab.env
export TMPDIR="${TMPDIR:-$PWD/runs/tmp}"

main() {   # the whole script runs from this function: an edit of the file on disk while it runs is harmless
  local host; host=$(hostname)
  LOOP_S=${LOOP_S:-30}; WAIT_MIN=${WAIT_MIN:-10}; COOL_S=${COOL_S:-600}; SETTLE_S=${SETTLE_S:-90}
  BUDGET=${BUDGET_GB:-4.0}; LEAVE_GB=${LEAVE_GB:-1.5}; FAIL_COOL_S=${FAIL_COOL_S:-3600}
  MAX_LOOPS=${MAX_LOOPS:-0}
  STATE_DIR=${SIDE_STATE_DIR:-$SHARED/cache/c2/chain_state}
  V2_STATE=${SIDE_V2_STATE:-$SHARED/cache/c2/v2_state}
  QUEUE_FILE=${SIDE_QUEUE_FILE:-runs/$host/side_queue.txt}
  SIDE_EVAL=${SIDE_EVAL:-scripts/c2_side_eval.sh}
  local lock=${SIDE_LOCK:-$LOCAL_SCRATCH/side_worker.lock}
  SHARE_MB=$(awk -v b="$BUDGET" 'BEGIN{printf "%d", (b + 2.0) * 1024}')
  START_MB=$(awk -v s="$SHARE_MB" -v l="$LEAVE_GB" 'BEGIN{printf "%d", s + l * 1024}')

  mkdir -p "$(dirname "$lock")" 2>/dev/null
  exec 9>"$lock" || { log "cannot open lock $lock"; exit 1; }
  flock -n 9 || { log "another side_worker holds $lock; exit"; exit 1; }

  STOP=0; CHILD=""
  trap 'STOP=1; [ -n "$CHILD" ] && kill -TERM "$CHILD" 2>/dev/null' TERM INT HUP
  declare -gA FAIL_UNTIL=()
  COOL_UNTIL=0; LAST_IDLE=""; LAST_IDLE_T=0
  log "started (pid $$): budget $BUDGET GB (share ~$SHARE_MB MB), start needs >= $START_MB MB free, wait >= $WAIT_MIN min, cooldown $COOL_S s"

  local n=0
  while [ "$STOP" = "0" ]; do
    n=$((n + 1))
    one_loop
    [ "$MAX_LOOPS" -gt 0 ] && [ "$n" -ge "$MAX_LOOPS" ] && break
    [ "$STOP" = "0" ] && { sleep "$LOOP_S" & wait $!; }
  done
  log "exit (stop=$STOP)"
}

log() { echo "[side_worker $(date '+%F %T')] $*"; }
idle() {  # log an idle reason only when it changes (or every 30 min)
  local now; now=$(date +%s)
  if [ "$1" != "$LAST_IDLE" ] || [ $((now - LAST_IDLE_T)) -ge 1800 ]; then
    log "idle: $1"; LAST_IDLE=$1; LAST_IDLE_T=$now
  fi
}
alive() {  # alive PID: running and not a zombie
  [ -n "$1" ] && kill -0 "$1" 2>/dev/null && [ "$(ps -o stat= -p "$1" 2>/dev/null | cut -c1)" != "Z" ]
}

# scan_jobs: fills JOBS with "pid state rd need_mb waited_s" (state: waiting|side|busy|unknown)
scan_jobs() {
  JOBS=()
  local out line pid args rd last need now mt et waited
  out=$(pgrep -u "$(id -u)" -af '^[^ ]*python[0-9.]* +(-[^ ]+ +)*[^ ]*scripts/(train|eval|c3_extract|c3_train|c2_select|c2_pseudolabel)\.py') || true
  now=$(date +%s)
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    pid=${line%% *}; args=${line#* }
    case "$args" in *--estimate*) continue ;; esac     # run_eval.sh's short estimate call
    rd=$(echo "$args" | sed -n -E "s/.*--run-dir[ =]'?([^ ']+)'?.*/\1/p")
    rd=${rd%/}
    if [ -z "$rd" ]; then JOBS+=("$pid busy - 0 0"); continue; fi
    # only train.py / eval.py write their own [gpu] wait lines to RD/log.txt; others count as busy
    case "$args" in *scripts/train.py*|*scripts/eval.py*) ;; *) JOBS+=("$pid busy $rd 0 0"); continue ;; esac
    if [ -f "$rd/config.resident.yaml" ]; then JOBS+=("$pid side $rd 0 0"); continue; fi
    if [ ! -f "$rd/log.txt" ]; then JOBS+=("$pid unknown $rd 0 0"); continue; fi
    last=$(tail -c 20000 "$rd/log.txt" 2>/dev/null | tr '\r' '\n' | grep '\[gpu\]' | tail -1)
    if echo "$last" | grep -q 'MB needed; polling'; then
      need=$(echo "$last" | sed -n -E 's/.*< *([0-9]+) MB needed.*/\1/p')
      mt=$(stat -c %Y "$rd/log.txt" 2>/dev/null) || mt=$now
      et=$(ps -o etimes= -p "$pid" 2>/dev/null | tr -d ' '); [ -n "$et" ] || et=0
      waited=$((now - mt)); [ "$et" -lt "$waited" ] && waited=$et
      [ -n "$need" ] || { JOBS+=("$pid unknown $rd 0 0"); continue; }
      JOBS+=("$pid waiting $rd $need $waited")
    else
      JOBS+=("$pid busy $rd 0 0")
    fi
  done <<< "$out"
}

job_state() {  # job_state PID: state of that pid in a fresh scan ("gone" if not listed)
  local j; scan_jobs
  for j in "${JOBS[@]}"; do
    # shellcheck disable=SC2086
    set -- $j
    [ "$1" = "$TARGET_PID" ] && { echo "$2"; return; }
  done
  echo gone
}

queue_items() {
  if [ -f "$QUEUE_FILE" ]; then
    sed -e 's/#.*//' "$QUEUE_FILE" 2>/dev/null | awk 'NF'
  else
    echo "${SIDE_QUEUE:-eval c2_ocr 1;eval c2_ocr_gt 1}" | tr ';' '\n' | awk 'NF'
  fi
}

# pick_item: PICK="ARM SEED" of the first runnable queue item (return 1 if none); SKIPS = reasons
pick_item() {
  local kind arm seed trd ad rd key now j inuse
  now=$(date +%s); SKIPS=""; PICK=""
  while read -r kind arm seed _; do
    [ "$kind" = "eval" ] && [ -n "$arm" ] && [ -n "$seed" ] || { SKIPS+=" [bad item: $kind $arm $seed]"; continue; }
    key=eval_${arm}_s$seed
    [ "${FAIL_UNTIL[$key]:-0}" -gt "$now" ] && { SKIPS+=" $key:failed-recently"; continue; }
    if [ "$arm" = "c2_v2" ]; then trd=$(cat "$V2_STATE/c2_v2_s$seed.run_dir" 2>/dev/null); ad=selected_adapter
    else trd=$(cat "$STATE_DIR/${arm}_s$seed.run_dir" 2>/dev/null); ad=best_adapter; fi
    [ -n "$trd" ] && [ "$(cat "$trd/exit_code" 2>/dev/null)" = "0" ] && [ -d "$trd/train/seed$seed/$ad" ] \
      || { SKIPS+=" $key:source-not-ready"; continue; }
    rd=$(cat "$STATE_DIR/$key.run_dir" 2>/dev/null); rd=${rd%/}
    if [ -n "$rd" ]; then
      [ "$(cat "$rd/exit_code" 2>/dev/null)" = "0" ] && { SKIPS+=" $key:done"; continue; }
      inuse=0
      for j in "${JOBS[@]}"; do
        # shellcheck disable=SC2086
        set -- $j
        [ "$3" = "$rd" ] && inuse=1
      done
      alive "$(cat "$rd/pid" 2>/dev/null)" && inuse=1
      alive "$(cat "$rd/side_pid" 2>/dev/null)" && inuse=1
      [ "$inuse" = "1" ] && { SKIPS+=" $key:in-use"; continue; }
    fi
    PICK="$arm $seed"; return 0
  done < <(queue_items)
  return 1
}

one_loop() {
  local j busy="" side="" wpid="" wrd="" wneed=0 wwait=0 nwait=0 free now arm seed rc
  scan_jobs
  for j in "${JOBS[@]}"; do
    # shellcheck disable=SC2086
    set -- $j
    case "$2" in
      busy|unknown) busy="$busy $1:$2:$(basename "$3")" ;;
      side) side="$side $1:$(basename "$3")" ;;
      waiting)
        nwait=$((nwait + 1))
        if [ "$4" -gt "$wneed" ]; then wpid=$1; wrd=$3; wneed=$4; wwait=$5; fi ;;
    esac
  done
  [ -n "$busy" ] && { idle "our job holds (or may hold) the GPU:$busy"; return; }
  [ -n "$side" ] && { idle "a side eval of ours is already running:$side"; return; }
  [ -z "$wpid" ] && { idle "no job of ours is waiting for VRAM"; return; }
  [ "$wwait" -lt $((WAIT_MIN * 60)) ] && { idle "$(basename "$wrd") waiting $((wwait / 60)) min < $WAIT_MIN min"; return; }
  now=$(date +%s)
  [ "$COOL_UNTIL" -gt "$now" ] && { idle "cooldown after a lost race, $((COOL_UNTIL - now)) s left"; return; }
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  [[ "$free" =~ ^[0-9]+$ ]] || { idle "nvidia-smi gave no free memory ('$free')"; return; }
  [ "$free" -ge "$wneed" ] && { idle "$free MB free >= $wneed MB: $(basename "$wrd") is about to start"; return; }
  [ "$free" -lt "$START_MB" ] && { idle "$(basename "$wrd") waits for $wneed MB; $free MB free < $START_MB MB to start a side eval"; return; }
  pick_item || { idle "nothing runnable in the queue:$SKIPS"; return; }
  read -r arm seed <<< "$PICK"
  LAST_IDLE=""
  log "$(basename "$wrd") (pid $wpid, $nwait waiting) has waited $((wwait / 60)) min for $wneed MB; $free MB free -> side eval $arm s$seed (budget $BUDGET GB)"
  TRAIN_NEED_GB=$(awk -v m="$wneed" 'BEGIN{printf "%.3f", m / 1024}') WAIT_RUN_DIR=$wrd WAIT_PID=$wpid \
    BUDGET_GB=$BUDGET SIDE_HIDE_PID=1 RUN_EVAL_ARGS=--parallel \
    bash "$SIDE_EVAL" "$arm" "$seed" 9>&- &
  CHILD=$!
  rc=0
  while alive "$CHILD"; do wait "$CHILD"; rc=$?; done   # wait returns early on a trapped signal
  local w; wait "$CHILD" 2>/dev/null; w=$?; [ "$w" -ne 127 ] && rc=$w
  CHILD=""
  local key=eval_${arm}_s$seed rd
  rd=$(cat "$STATE_DIR/$key.run_dir" 2>/dev/null)
  if [ "$rc" -ne 0 ]; then
    FAIL_UNTIL[$key]=$(( $(date +%s) + FAIL_COOL_S ))
    log "side eval $key failed (rc $rc); skipped for $FAIL_COOL_S s"; return
  fi
  if [ -n "$rd" ] && [ "$(cat "$rd/exit_code" 2>/dev/null)" = "0" ]; then
    log "side eval $key finished ($rd)"; return
  fi
  [ "$STOP" = "1" ] && return
  log "side eval $key yielded; checking in $SETTLE_S s whether $(basename "$wrd") got the GPU"
  sleep "$SETTLE_S" & wait $!
  TARGET_PID=$wpid
  local st; st=$(job_state)
  if [ "$st" = "waiting" ]; then
    COOL_UNTIL=$(( $(date +%s) + COOL_S ))
    log "lost race: $(basename "$wrd") still waiting (others took the VRAM); cooldown $COOL_S s"
  else
    log "$(basename "$wrd") is now '$st'"
  fi
}

main "$@"
exit
