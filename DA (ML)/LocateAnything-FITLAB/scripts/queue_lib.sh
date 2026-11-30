# Helpers sourced by every job of scripts/queue.sh (cwd = project root, env/fitlab.env loaded).
# shellcheck disable=SC1091
source "$(pwd)/env/fitlab.env"

# qrun LAUNCHER ARGS...: start scripts/run_eval.sh | run_train.sh | run_smoke.sh, then block
# until the run's exit_code exists; returns it. The run dir is printed and kept in QRUN_DIR.
qrun() {
  local out
  out="$("$@" 2>&1)" || { echo "$out"; return 1; }
  echo "$out"
  QRUN_DIR="$(echo "$out" | sed -n 's/^run dir: //p' | tail -1)"
  [ -n "$QRUN_DIR" ] || { echo "qrun: no 'run dir:' line in launcher output" >&2; return 1; }
  while [ ! -f "$QRUN_DIR/exit_code" ]; do sleep 60; done
  local rc; rc="$(cat "$QRUN_DIR/exit_code")"
  echo "qrun: $QRUN_DIR exit_code=$rc"
  return "$rc"
}
