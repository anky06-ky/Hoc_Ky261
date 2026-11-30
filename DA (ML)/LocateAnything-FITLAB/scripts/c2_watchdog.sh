#!/usr/bin/env bash
# Watchdog for run_c2_chain.sh: every INTERVAL seconds (3600), relaunch the chain if it died without
# FAILED/DONE in cache/c2/chain_state/STATUS. Runs detached (setsid), so it outlives the login
# session but not a container reset; restart it after a reset:
#   setsid nohup bash scripts/c2_watchdog.sh > runs/$(hostname)/c2_watchdog.log 2>&1 < /dev/null &
# A chain started from another container is invisible to pgrep, so the chain also counts as alive
# while any file under runs/<host>/ or cache/c2/ changed in the last STALE_MIN minutes (30): the
# chain logs every 10 min while waiting for VRAM, training and eval write continuously.
set -uo pipefail
cd "$(dirname "$0")/.."
INTERVAL=${INTERVAL:-3600}
STALE_MIN=${STALE_MIN:-30}
STATUS=cache/c2/chain_state/STATUS
RUNS=runs/$(hostname)

log() { echo "[c2watchdog $(date '+%F %T')] $*"; }

# Alive if a chain or train.py of ours (not eval.py: a side eval runs without a chain) shows up in any of 3 checks 10 s apart: a single
# pgrep missed a live chain on 2026-11-04 13:51 (after an NFS glitch) and a duplicate chain started.
chain_alive() {
  for _ in 1 2 3; do
    pgrep -f '^bash scripts/run_c2_chain.sh' > /dev/null && return 0
    pgrep -f 'scripts/train\.py --run-dir' > /dev/null && return 0
    sleep 10
  done
  return 1
}

if pgrep -f '^bash scripts/c2_watchdog.sh' | grep -vqx "$$"; then
  log "another watchdog is running, exiting"; exit 0
fi

while true; do
  st="$(cat "$STATUS" 2>/dev/null)"
  case "$st" in
    *FAILED*|*DONE*) log "chain finished: $st"; exit 0 ;;
  esac
  if chain_alive; then
    :
  elif [ -n "$(find "$RUNS" cache/c2 -mmin "-${STALE_MIN}" -type f -print -quit 2>/dev/null)" ]; then
    log "no chain process here, but files changed in the last ${STALE_MIN} min; not relaunching"
  else
    l="$RUNS/c2_chain_$(date +%m%d_%H%M).log"
    log "chain not running (status: $st); relaunching -> $l"
    setsid nohup bash scripts/run_c2_chain.sh > "$l" 2>&1 < /dev/null &
  fi
  sleep "$INTERVAL"
done
