#!/usr/bin/env bash
# GPU job queue in one tmux session (la-queue) that keeps the GPU as full as it safely can.
#
#   scripts/queue.sh start                     start the worker in tmux session la-queue
#   scripts/queue.sh add NAME [OPTS] -- 'CMD'  append a job; OPTS:
#        --need-gb N      free VRAM (nvidia-smi) required before it starts (default 10)
#        --exclusive      runs only when no other process uses the GPU (speed measurements)
#        --cpu            does not use the GPU: no slot, no VRAM check
#        --after A,B      starts only after jobs A and B are done (fails if one of them failed)
#   scripts/queue.sh status                    running / pending / done / failed + last log lines
#   scripts/queue.sh stop                      worker stops starting jobs and exits when idle
#
# Scheduling (every 30 s): jobs are scanned in name order and each one whose dependencies are
# done is started if it fits: GPU processes (nvidia-smi compute apps, ours and anyone else's)
# < SLOTS (default 2), free VRAM >= need-gb, and for --exclusive no GPU process at all. A job
# that does not fit is skipped for now, so a later job may start first. After starting a GPU job
# the worker waits until the GPU shows one more process (max 10 min) before starting another,
# so a loading model is never double-booked.
# State lives in runs/queue/ (gitignored): pending/ running/ done/ failed/ hold NNN-NAME.sh,
# logs/NNN-NAME.log the job output, queue.log the worker log.
# Inside a job, `qrun LAUNCHER ARGS...` runs scripts/run_eval.sh / run_train.sh / run_smoke.sh
# and blocks until that run's exit_code exists, returning it.
# Never kills any process or session.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
Q="$ROOT/runs/queue"
SESSION="la-queue"
SLOTS="${LA_QUEUE_SLOTS:-2}"
mkdir -p "$Q"/{pending,running,done,failed,logs}

log() { echo "[queue $(date '+%F %T')] $*" | tee -a "$Q/queue.log"; }

gpu_procs() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true; }
free_gb() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | awk '{printf "%d", $1/1024}'
}
field() { sed -n "s/^# $2: *//p" "$1" | head -1; }

# Dependencies of a job: 0 = all done, 1 = still waiting, 2 = one failed.
deps_state() {
  local after d
  after="$(field "$1" after)"
  [ -z "$after" ] && return 0
  for d in ${after//,/ }; do
    ls "$Q"/failed/[0-9][0-9][0-9]-"$d".sh >/dev/null 2>&1 && return 2
    ls "$Q"/done/[0-9][0-9][0-9]-"$d".sh >/dev/null 2>&1 || return 1
  done
  return 0
}

launch() {
  local job="$1" name; name="$(basename "$job" .sh)"
  mv "$job" "$Q/running/"
  log "start $name (gpu procs $(gpu_procs), free $(free_gb) GB)"
  nvidia-smi > "$Q/logs/$name.nvidia_smi_start.txt" 2>&1 || true
  (
    t0=$SECONDS
    ( cd "$ROOT" && unset TMUX && source "$ROOT/scripts/queue_lib.sh" && source "$Q/running/$name.sh" ) \
      > "$Q/logs/$name.log" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ]; then mv "$Q/running/$name.sh" "$Q/done/"; else mv "$Q/running/$name.sh" "$Q/failed/"; fi
    log "end $name rc=$rc after $(( (SECONDS - t0) / 60 )) min"
  ) &
}

worker() {
  log "worker started (pid $$, slots $SLOTS)"
  rm -f "$Q/stop"
  local last_wait="" job name st procs
  while true; do
    if [ -f "$Q/stop" ]; then
      if [ -z "$(ls "$Q"/running/*.sh 2>/dev/null)" ]; then log "stop requested, exiting"; rm -f "$Q/stop"; exit 0; fi
      sleep 30; continue
    fi
    for job in $(ls "$Q"/pending/*.sh 2>/dev/null | sort); do
      name="$(basename "$job" .sh)"
      deps_state "$job"; st=$?
      if [ "$st" -eq 2 ]; then
        mv "$job" "$Q/failed/"; log "skip $name: a dependency failed"; continue
      fi
      [ "$st" -eq 1 ] && continue
      if [ "$(field "$job" cpu)" = "yes" ]; then launch "$job"; continue; fi
      procs="$(gpu_procs)"
      local need; need="$(field "$job" need_gb)"; need="${need:-10}"
      if [ "$(field "$job" exclusive)" = "yes" ]; then
        { [ "$procs" -eq 0 ] && [ -z "$(ls "$Q"/running/*.sh 2>/dev/null | xargs -r grep -L '^# cpu: yes' 2>/dev/null)" ]; } || continue
      else
        [ "$procs" -lt "$SLOTS" ] && [ "$(free_gb)" -ge "$need" ] || continue
      fi
      launch "$job"
      # wait for the new process to show up on the GPU before booking another slot
      local t=0
      while [ "$(gpu_procs)" -le "$procs" ] && [ "$t" -lt 600 ] && [ -f "$Q/running/$name.sh" ]; do sleep 15; t=$((t + 15)); done
      break
    done
    if [ -n "$(ls "$Q"/pending/*.sh 2>/dev/null)" ]; then
      local now; now="$(date +%H)"
      if [ "$now" != "$last_wait" ]; then
        log "waiting: $(ls "$Q"/pending | wc -l) pending, $(ls "$Q"/running/*.sh 2>/dev/null | wc -l) running, gpu procs $(gpu_procs), free $(free_gb) GB"
        last_wait="$now"
      fi
    fi
    sleep 30
  done
}

case "${1:-}" in
  start)
    command -v tmux >/dev/null || { echo "tmux not installed" >&2; exit 1; }
    if tmux has-session -t "$SESSION" 2>/dev/null; then echo "$SESSION already running"; exit 0; fi
    tmux new-session -d -s "$SESSION" "bash '$ROOT/scripts/queue.sh' worker"
    echo "started tmux session $SESSION; watch: tmux attach -t $SESSION (detach Ctrl-b d) or scripts/queue.sh status"
    ;;
  worker) worker ;;
  add)
    shift
    name="${1:?usage: queue.sh add NAME [OPTS] -- 'CMD'}"; shift
    need=10; excl=no; cpu=no; after=""
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do
      case "$1" in
        --need-gb) need="${2:?}"; shift 2 ;;
        --exclusive) excl=yes; shift ;;
        --cpu) cpu=yes; shift ;;
        --after) after="${2:?}"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
      esac
    done
    [ "${1:-}" = "--" ] || { echo "usage: queue.sh add NAME [OPTS] -- 'CMD'" >&2; exit 2; }
    shift
    [[ "$name" =~ ^[a-z0-9_]+$ ]] || { echo "NAME must match [a-z0-9_]+" >&2; exit 2; }
    n=$(( $(ls "$Q"/{pending,running,done,failed}/*.sh 2>/dev/null | wc -l) + 1 ))
    f="$Q/pending/$(printf '%03d' "$n")-$name.sh"
    { echo "# queued $(date -Iseconds)"; echo "# need_gb: $need"; echo "# exclusive: $excl"
      echo "# cpu: $cpu"; echo "# after: $after"; echo "set -euo pipefail"; echo "$*"; } > "$f"
    echo "queued $(basename "$f")"
    ;;
  status)
    for d in running pending done failed; do
      echo "== $d"
      for f in $(ls "$Q/$d"/*.sh 2>/dev/null); do
        echo "  $(basename "$f" .sh)  [gpu $( [ "$(field "$f" cpu)" = yes ] && echo no || echo "yes, $(field "$f" need_gb) GB")$( [ "$(field "$f" exclusive)" = yes ] && echo ", exclusive")$( [ -n "$(field "$f" after)" ] && echo ", after $(field "$f" after)")]"
      done
    done
    echo "== worker"; tmux has-session -t "$SESSION" 2>/dev/null && echo "  $SESSION running" || echo "  not running"
    echo "  gpu procs $(gpu_procs), free $(free_gb) GB"
    tail -5 "$Q/queue.log" 2>/dev/null
    ;;
  stop) touch "$Q/stop"; echo "worker starts no new job and exits when nothing it started is running" ;;
  *) sed -n '2,24p' "$0"; exit 2 ;;
esac
