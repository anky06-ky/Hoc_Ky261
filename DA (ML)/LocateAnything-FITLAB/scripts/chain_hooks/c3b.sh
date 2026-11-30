# C3b (notes/design/c3b_refine.md), Phong 2026-11-05: after the C2 v2 seed-2 eval, before the
# diagnostic eval of v2 s1 ep1. Sourced by after_v2_s2.sh inside the chain (step, log, status,
# CKPT_DIR, STATE_DIR are the chain's). GPU smoke -> train seed 0 -> teacher-forced held-out check.
# Idempotent: each step is skipped once its run dir has exit_code 0 (state key c3b_*).
C3B_NEED=${C3B_NEED_GB:-12.5}

c3b_run_dir() {  # c3b_run_dir KEY JOB: create once, remembered in $STATE_DIR/KEY.run_dir
  local f="$STATE_DIR/$1.run_dir" rd
  if [ -f "$f" ] && [ -d "$(cat "$f")" ]; then cat "$f"; return 0; fi
  rd="$(python -m la.runner.rundir create --job "$2")" || return 1
  sed -e "s#dir: \"/var/tmp/\${USER}/la/ckpt\"#dir: \"$CKPT_DIR\"#" -e "s/^  seeds: \[0, 1, 2\]/  seeds: [0]/" \
    configs/c3b_refine.yaml > "$rd/config.yaml"
  grep -q "$CKPT_DIR" "$rd/config.yaml" && grep -q '^  seeds: \[0\]' "$rd/config.yaml" \
    || { echo "c3b config rewrite failed in $rd" >&2; return 1; }
  python - "$rd/config.yaml" "$C3B_NEED" "${GRAB_POLL_S:-5}" "${GRAB_WAIT_MIN:-1440}" "${VRAM_MARGIN_GB:-1.5}" <<'EOF' || return 1
import sys, yaml
path, need, poll, wait, margin = sys.argv[1], *map(float, sys.argv[2:])
cfg = yaml.safe_load(open(path))
cfg.setdefault("runtime", {}).update(min_free_vram_gb=need, vram_poll_s=poll, wait_free_vram_max_min=wait,
                                     reserve_vram_gb=max(need - margin, 0.0))
yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
EOF
  nvidia-smi > "$rd/nvidia_smi_start.txt" 2>&1
  echo "$rd" > "$f"; echo "$rd"
}

c3b_train() {  # c3b_train KEY JOB [--smoke]
  local rd; rd="$(c3b_run_dir "$1" "$2")" || return 1
  LAST_LOG="$rd/log.txt"
  if [ "$(cat "$rd/exit_code" 2>/dev/null)" = "0" ]; then log "$1: already done ($rd)"; return 0; fi
  rm -f "$rd/exit_code"
  log "$1: run dir $rd"
  python scripts/train.py --run-dir "$rd" ${3:-} 2>&1 | tee -a "$rd/log.txt"
  local rc=${PIPESTATUS[0]}
  echo "$rc" > "$rd/exit_code"
  return "$rc"
}

c3b_heldout() {
  local trd rd f="$STATE_DIR/c3b_heldout_s0.run_dir"
  trd="$(cat "$STATE_DIR/c3b_refine_s0.run_dir")" || return 1
  [ -d "$trd/train/seed0/best_adapter" ] || { echo "no best_adapter in $trd" >&2; return 1; }
  if [ -f "$f" ] && [ -d "$(cat "$f")" ]; then rd="$(cat "$f")"; else
    rd="$(python -m la.runner.rundir create --job c3b_heldout_s0)" || return 1; echo "$rd" > "$f"
  fi
  LAST_LOG="$rd/log.txt"
  if [ "$(cat "$rd/exit_code" 2>/dev/null)" = "0" ]; then log "c3b_heldout_s0: already done"; return 0; fi
  python scripts/c3b_heldout.py --config "$trd/config.yaml" --adapter "$trd/train/seed0/best_adapter" \
    --out "$rd" 2>&1 | tee -a "$rd/log.txt"
  local rc=${PIPESTATUS[0]}
  echo "$rc" > "$rd/exit_code"
  return "$rc"
}

status "c3b: smoke -> train s0 -> held-out check"
step c3b_smoke 0 c3b_train c3b_smoke c3b_refine_smoke --smoke
step c3b_refine_s0 0 c3b_train c3b_refine_s0 c3b_refine_s0
step c3b_heldout_s0 "${C3B_HELDOUT_GB:-10}" c3b_heldout
