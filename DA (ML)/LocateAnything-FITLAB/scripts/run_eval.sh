#!/usr/bin/env bash
# Launch an eval job in tmux, or with setsid when tmux is missing (SPEC §6.7).
#
#   scripts/run_eval.sh CONFIG [--resume RUN_DIR [--retry-errors]] [--yes] [--limit N] [--parallel]
#
# --parallel: allow this job next to running jobs with a different job name (Phong's OK,
# 2026-10-18, when the GPU is otherwise idle). A second copy of the same job still refuses.
# Timings of jobs that share the GPU are not usable for speed comparisons.
#
# --retry-errors (resume only): drop errored lines (OOM, exceptions) from preds.jsonl and rerun
# them. NO_VRAM lines are rerun on every resume anyway.
#
# 1. Refuses if another la-* tmux session still runs a GPU job (its run dir has no exit_code).
# 2. Saves nvidia-smi, prints free memory, prints the estimate. Stops when the estimate is
#    over 30 min and --yes was not given (project rule: announce time and VRAM first).
# 3. Creates the run dir (or reuses RUN_DIR with --resume).
# 4. Starts tmux session la-<job>; log -> RUN_DIR/log.txt, exit code -> RUN_DIR/exit_code.
#    `tee -i` ignores SIGINT, so Ctrl-C in the pane reaches only the runner, which finishes
#    the current line and exits 130 with the log intact.
# Never kills any process or session.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
usage() { echo "usage: $0 CONFIG [--resume RUN_DIR [--retry-errors]] [--yes] [--limit N] [--parallel]" >&2; exit 2; }

CONFIG=""; RESUME=""; YES=0; LIMIT=""; RETRY=0; PARALLEL=0
while [ $# -gt 0 ]; do
  case "$1" in
    --resume) RESUME="${2:?}"; shift 2 ;;
    --yes) YES=1; shift ;;
    --limit) LIMIT="${2:?}"; shift 2 ;;
    --retry-errors) RETRY=1; shift ;;
    --parallel) PARALLEL=1; shift ;;
    -h|--help) usage ;;
    -*) echo "unknown option $1" >&2; usage ;;
    *) [ -z "$CONFIG" ] || usage; CONFIG="$1"; shift ;;
  esac
done
[ -n "$CONFIG" ] || usage
if [ "$RETRY" -eq 1 ] && [ -z "$RESUME" ]; then
  echo "--retry-errors needs --resume RUN_DIR" >&2; usage
fi
if [ -n "$LIMIT" ] && ! [[ "$LIMIT" =~ ^[1-9][0-9]*$ ]]; then
  echo "--limit must be a positive integer, got '$LIMIT'" >&2; exit 2
fi
CONFIG="$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")"
[ -f "$CONFIG" ] || { echo "config not found: $CONFIG" >&2; exit 2; }

# shellcheck disable=SC1091
source "$ROOT/env/fitlab.env"
cd "$ROOT"
PY="${PYTHON:-python}"

JOB="$("$PY" -m la.config "$CONFIG" --field job)"
SESSION="la-$JOB"

# 1. one GPU job at a time
if command -v tmux >/dev/null 2>&1; then
  for s in $(tmux ls -F '#{session_name}' 2>/dev/null | grep '^la-' || true); do
    [ "$s" = "la-queue" ] && continue   # the job queue itself (scripts/queue.sh) is not a job
    # `|| true`: show-environment fails for a session without LA_RUN_DIR (pipefail + set -e
    # would otherwise exit silently); such a session counts as busy below.
    rd="$(tmux show-environment -t "$s" LA_RUN_DIR 2>/dev/null | sed -n 's/^LA_RUN_DIR=//p' || true)"
    [ "$PARALLEL" -eq 1 ] && [ "$s" != "$SESSION" ] && continue
    if [ -z "$rd" ] || [ ! -f "$rd/exit_code" ]; then
      echo "refusing: tmux session '$s' is still running a job (run dir: ${rd:-unknown})." >&2
      echo "  check it with: tmux attach -t $s" >&2
      exit 1
    fi
  done
fi
# Jobs started without tmux (setsid fallback below) leave RUN_DIR/pid; busy while alive.
for pf in "$ROOT"/runs/*/*/pid; do
  [ -f "$pf" ] || continue
  rd="$(dirname "$pf")"
  # run dirs are named <stamp>_<job>: with --parallel only the same job blocks
  [ "$PARALLEL" -eq 1 ] && [ "${rd%_"$JOB"}" = "$rd" ] && continue
  # a zombie (Z) is dead: the container has no init to reap a detached launch.sh
  if [ ! -f "$rd/exit_code" ] && kill -0 "$(cat "$pf")" 2>/dev/null \
     && [ "$(ps -o stat= -p "$(cat "$pf")" 2>/dev/null | cut -c1)" != "Z" ]; then
    echo "refusing: background job pid $(cat "$pf") is still running (run dir: $rd)." >&2
    exit 1
  fi
done

# 2. GPU state and estimate
SMI_TMP="$(mktemp)"
trap 'rm -f "$SMI_TMP"' EXIT
nvidia-smi > "$SMI_TMP" 2>&1 || true
echo "== GPU =="
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv 2>/dev/null || true
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv 2>/dev/null || true

EST_ARGS=(--config "$CONFIG" --estimate)
[ -n "$RESUME" ] && EST_ARGS+=(--run-dir "$RESUME")
[ -n "$LIMIT" ] && EST_ARGS+=(--limit "$LIMIT")
echo "== estimate =="
EST_OUT="$("$PY" scripts/eval.py "${EST_ARGS[@]}")"
echo "$EST_OUT" | grep -v '^ESTIMATE_'
EST_MIN="$(echo "$EST_OUT" | sed -n 's/^ESTIMATE_MAX_MIN=//p')"
EST_VRAM="$(echo "$EST_OUT" | sed -n 's/^ESTIMATE_VRAM_GB=//p')"
echo "upper estimate: ${EST_MIN:-?} min, peak VRAM ~${EST_VRAM:-?} GB"
if [ "${EST_MIN:-0}" -gt 30 ] && [ "$YES" -ne 1 ]; then
  echo "estimate is over 30 min: report it first, then rerun with --yes." >&2
  exit 2
fi

# 3. run dir
if [ -n "$RESUME" ]; then
  RUN_DIR="$(cd "$RESUME" && pwd)"
  rm -f "$RUN_DIR/exit_code"
else
  RUN_DIR="$("$PY" -m la.runner.rundir create --job "$JOB")"
fi
if [ -f "$RUN_DIR/nvidia_smi_start.txt" ]; then
  mv "$SMI_TMP" "$RUN_DIR/nvidia_smi_resume_$(date +%Y%m%d-%H%M%S).txt"
else
  mv "$SMI_TMP" "$RUN_DIR/nvidia_smi_start.txt"
fi

# 4. tmux
EVAL_ARGS="--config '$CONFIG' --run-dir '$RUN_DIR'"
[ -n "$RESUME" ] && EVAL_ARGS="--run-dir '$RUN_DIR'"
[ -n "$LIMIT" ] && [ -z "$RESUME" ] && EVAL_ARGS="$EVAL_ARGS --limit $LIMIT"
[ "$RETRY" -eq 1 ] && EVAL_ARGS="$EVAL_ARGS --retry-errors"
# Environment variables the config references (e.g. ${P4_RUN_DIR}) are re-exported in
# launch.sh: a tmux server that is already running does not see this shell's environment.
ENV_EXPORTS=""
for v in $(grep -oE '\$\{?[A-Za-z_][A-Za-z0-9_]*' "$CONFIG" | tr -d '${' | sort -u); do
  if [ -n "${!v+x}" ]; then ENV_EXPORTS="${ENV_EXPORTS}export $v=$(printf '%q' "${!v}")"$'\n'; fi
done
cat > "$RUN_DIR/launch.sh" <<EOF
#!/usr/bin/env bash
# Generated by scripts/run_eval.sh at $(date -Iseconds)
cd '$ROOT'
source '$ROOT/env/fitlab.env'
${ENV_EXPORTS}export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY scripts/eval.py $EVAL_ARGS 2>&1 | tee -i -a '$RUN_DIR/log.txt'
echo \${PIPESTATUS[0]} > '$RUN_DIR/exit_code'
EOF
chmod +x "$RUN_DIR/launch.sh"

if command -v tmux >/dev/null 2>&1; then
  tmux new-session -d -s "$SESSION" -e "LA_RUN_DIR=$RUN_DIR" "bash '$RUN_DIR/launch.sh'"
  tmux set-environment -t "$SESSION" LA_RUN_DIR "$RUN_DIR"
  STARTED="tmux session $SESSION"
  ATTACH="tmux attach -t $SESSION        (detach: Ctrl-b d)"
else
  # No tmux on this machine: detach with setsid so the job survives the shell.
  setsid nohup bash "$RUN_DIR/launch.sh" > "$RUN_DIR/nohup.out" 2>&1 < /dev/null &
  echo $! > "$RUN_DIR/pid"
  STARTED="background job pid $(cat "$RUN_DIR/pid") (no tmux; stop with: kill -INT -$(cat "$RUN_DIR/pid"))"
  ATTACH="ps -o pid,etime,cmd -g $(cat "$RUN_DIR/pid")"
fi

cat <<EOF
started $STARTED
run dir: $RUN_DIR
monitor:
  $ATTACH
  tail -f '$RUN_DIR/log.txt'
  cat '$RUN_DIR/status.json'
  cat '$RUN_DIR/exit_code'       (exists when finished; 0 = ok, 130 = interrupted, 3 = aborted)
  watch -n 30 nvidia-smi
resume after a crash or interrupt (add --retry-errors to also rerun OOM/error lines):
  scripts/run_eval.sh '$CONFIG' --resume '$RUN_DIR' --yes
EOF
