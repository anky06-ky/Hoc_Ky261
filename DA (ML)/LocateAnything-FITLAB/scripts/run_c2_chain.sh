#!/usr/bin/env bash
# C2 chain without tmux (the coder container has none):
#   0. wait until the C3 chain is finished (no run_c3_chain.sh / c3_extract / c3_train process)
#   1. pseudo labels: scripts/c2_pseudolabel.py --config configs/c2_ocr.yaml (resumes)
#   2. sanity gate of c2_ocr (--sanity-only)
#   3. smoke of c2_ocr (--smoke): measures the real training peak VRAM; the arms then wait for
#      that + VRAM_MARGIN_GB instead of the 14 GB guess (unless NEED_GB_TRAIN is set)
#   4. eval smoke: the smoke adapter exported like a best adapter, evaluated through the same
#      launcher/config path as the real evals on 1 image per dataset (adapter must be applied in
#      every pred, no error lines), so a broken eval step shows up now, not after ~6 h of training
#   5. per seed (0, 1, 2): c2_ocr (pseudo targets) and c2_ocr_gt (GT control), one run dir per
#      arm and seed (config seeds: [s]), then both best adapters evaluated on the bal subsets
#      (configs/c2_eval_bal.yaml, pairs with p1_bal), so each seed gives a paired C2 result
# Lessons of 2026-10-30: only VRAM shortage / OOM is retried, any
# other failure stops the chain at once with FAILED in $STATE_DIR/STATUS (a deterministic bug used
# to be retried 20x, ~3 h); every step is exercised end to end before the long runs.
# Training checkpoints go to $SHARED/cache/c2/ckpt (NFS) instead of /var/tmp, which does not
# survive a container reset. Re-running this script resumes: finished steps are skipped (pseudo
# .done marker, run dir exit_code 0) and an unfinished arm continues from its checkpoints.
#   setsid nohup bash scripts/run_c2_chain.sh > runs/$(hostname)/c2_chain_$(date +%m%d_%H%M).log 2>&1 < /dev/null &
#   DRY=1 bash scripts/run_c2_chain.sh     # print the steps only
#   bash scripts/c2_status.sh              # one-screen progress
# Env: V2_EVAL_BEFORE (c2_ocr_gt_s1; empty = no v2 full eval), V2_SEEDS ("1 2": v2 train+select+eval after the v1 evals of V2_AFTER_SEED=1; empty = none), N_COCO (30), NEED_GB_PSEUDO (10), NEED_GB_SANITY (10), NEED_GB_SMOKE (12), NEED_GB_TRAIN (from smoke), VRAM_MARGIN_GB (1.5),
#      NEED_GB_EVAL (9.5: resident eval peak 8.5 GB reserved + context), MAX_TRIES per step (20), ARMS ("c2_ocr c2_ocr_gt"), SEEDS ("0 1"),
#      GRAB (1: training arms preload the weights in RAM and grab the GPU as soon as it frees up),
#      GRAB_POLL_S (5), GRAB_WAIT_MIN (1440).
set -uo pipefail
cd "$(dirname "$0")/.."
export LA_VENV="${LA_VENV:-$PWD/.venv312}"
source env/fitlab.env
export TMPDIR="${TMPDIR:-$PWD/runs/tmp}"; mkdir -p "$TMPDIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MAX_TRIES=${MAX_TRIES:-20}
ARMS=${ARMS:-"c2_ocr c2_ocr_gt"}
# v1 seed 2 dropped (2026-11-04): v1 already loses to v2 (COCO regression); its ~1.5-2 GPU days
# go to RefCOCOg and a second trained contribution. SEEDS="0 1 2" restores it.
SEEDS=${SEEDS:-"0 1"}
CKPT_DIR=$SHARED/cache/c2/ckpt
STATE_DIR=$SHARED/cache/c2/chain_state; mkdir -p "$STATE_DIR" "$CKPT_DIR"
STATUS=$STATE_DIR/STATUS
LAST_LOG=""            # log of the step's current attempt, read to tell VRAM shortage from bugs

log() { echo "[c2chain $(date '+%F %T')] $*"; }
status() { log "$*"; [ -n "${DRY:-}" ] || echo "$(date '+%F %T') $*" > "$STATUS"; }
fail() { status "FAILED: $*"; exit 1; }

free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk '{print $1/1024}'; }
lt() { awk -v a="$1" -v b="$2" 'BEGIN{exit !(a < b)}'; }

wait_vram() {
  local need=$1 n=0
  while lt "$(free_gb)" "$need"; do
    [ $((n % 20)) -eq 0 ] && log "waiting for ${need} GB free (now $(free_gb) GB)"
    n=$((n + 1)); sleep 30
  done
}

# exit 3 = the job's own VRAM wait gave up; NO_VRAM / CUDA OOM in the attempt's log = the shared
# GPU filled up under us. Both are worth waiting for; anything else is a bug.
retryable() {
  local rc=$1
  [ "$rc" -eq 3 ] && return 0
  [ -n "$LAST_LOG" ] && [ -f "$LAST_LOG" ] && \
    tail -n 300 "$LAST_LOG" | grep -qE "NO_VRAM|OutOfMemoryError|CUDA out of memory" && return 0
  return 1
}

step_done() {  # step_done NAME: the step's run dir (state key NAME or c2_ocr_NAME) has exit_code 0
  local k f
  for k in "$1" "c2_ocr_$1"; do
    f="$STATE_DIR/$k.run_dir"
    [ -f "$f" ] && [ "$(cat "$(cat "$f")/exit_code" 2>/dev/null)" = "0" ] && return 0
  done
  return 1
}

step() {  # step NAME NEED_GB CMD...
  local name=$1 need=$2; shift 2
  if [ -n "${DRY:-}" ]; then log "DRY $name (need ${need} GB): $*"; return 0; fi
  # a finished step must not wait for VRAM first (it would hold back the next, real job)
  step_done "$name" && { log "$name: already done"; return 0; }
  for try in $(seq 1 "$MAX_TRIES"); do
    status "$name: waiting for ${need} GB (try $try/$MAX_TRIES)"
    wait_vram "$need"
    status "$name: running (try $try/$MAX_TRIES, free $(free_gb) GB)"
    LAST_LOG=""
    "$@"; local rc=$?
    log "$name: exit $rc"
    [ $rc -eq 0 ] && return 0
    retryable "$rc" || fail "$name exit $rc (not a VRAM problem; log: ${LAST_LOG:-?})"
    log "$name: VRAM shortage, retry in 10 min"
    sleep 600
  done
  fail "$name: $MAX_TRIES tries without enough VRAM"
}

# Run dir of an arm: created once, remembered in $STATE_DIR/<job><suffix>.run_dir; its config.yaml
# is the repo config with the checkpoint dir moved to NFS and min_free_vram_gb = NEED_GB.
arm_run_dir() {  # arm_run_dir JOB SUFFIX SEED NEED_GB
  local job=$1 suffix=$2 seed=$3 need=$4 f="$STATE_DIR/$1$2.run_dir" rd
  if [ -f "$f" ] && [ -d "$(cat "$f")" ]; then rd="$(cat "$f")"; else
    rd="$(python -m la.runner.rundir create --job "${job}${suffix}")" || return 1
    sed "s#dir: \"/var/tmp/\${USER}/la/ckpt\"#dir: \"$CKPT_DIR\"#" "configs/$job.yaml" > "$rd/config.yaml"
    grep -q "$CKPT_DIR" "$rd/config.yaml" || { echo "checkpoint dir not rewritten in $rd/config.yaml" >&2; return 1; }
    if [ -n "$seed" ]; then
      sed -i "s/^  seeds: \[0, 1, 2\]/  seeds: [$seed]/" "$rd/config.yaml"
      grep -q "^  seeds: \[$seed\]" "$rd/config.yaml" || { echo "seeds not rewritten in $rd/config.yaml" >&2; return 1; }
    fi
    nvidia-smi > "$rd/nvidia_smi_start.txt" 2>&1
    echo "$rd" > "$f"
  fi
  # train.py rewrites config.yaml resolved (min_free_vram_gb: 14.0 or a previous value)
  sed -i -E "s/min_free_vram_gb: [0-9.]+/min_free_vram_gb: $need/" "$rd/config.yaml"
  grep -q "min_free_vram_gb: $need" "$rd/config.yaml" || { echo "min_free_vram_gb not rewritten in $rd/config.yaml" >&2; return 1; }
  # Training arms grab the GPU: the job loads the weights into RAM, polls every GRAB_POLL_S for
  # up to GRAB_WAIT_MIN, moves to the GPU within seconds once it frees up, then reserves the
  # training peak (need - margin) so nobody else fills the GPU before the first step.
  if [ -n "$seed" ] && [ "${GRAB:-1}" = "1" ]; then
    python - "$rd/config.yaml" "${GRAB_POLL_S:-5}" "${GRAB_WAIT_MIN:-1440}" \
      "$(awk -v n="$need" -v m="${VRAM_MARGIN_GB:-1.5}" 'BEGIN{print n - m}')" <<'EOF' || return 1
import sys, yaml
path, poll, wait, reserve = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
cfg = yaml.safe_load(open(path))
cfg.setdefault("runtime", {}).update(vram_poll_s=poll, wait_free_vram_max_min=wait,
                                     reserve_vram_gb=max(reserve, 0.0))
yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
EOF
  fi
  echo "$rd"
}

train_arm() {  # train_arm JOB --sanity-only|--smoke|SEED NEED_GB
  local job=$1 arg=$2 need=$3 mode="" suffix="" seed="" rd
  case "$arg" in
    --sanity-only) mode=$arg; suffix="_sanity" ;;
    --smoke) mode=$arg; suffix="_smoke" ;;
    *) seed=$arg; suffix="_s$seed" ;;
  esac
  rd="$(arm_run_dir "$job" "$suffix" "$seed" "$need")" || return 1
  LAST_LOG="$rd/log.txt"
  if [ "$(cat "$rd/exit_code" 2>/dev/null)" = "0" ]; then log "$job$suffix: already done ($rd)"; return 0; fi
  rm -f "$rd/exit_code"
  log "$job$suffix: run dir $rd"
  python scripts/train.py --run-dir "$rd" $mode 2>&1 | tee -a "$rd/log.txt"
  local rc=${PIPESTATUS[0]}
  echo "$rc" > "$rd/exit_code"
  return "$rc"
}

# Training VRAM from the smoke: max peak over its lengths (2048, 8192 >= max_seq_len) + margin
# for the CUDA context and fragmentation, rounded up to 0.5 GB.
smoke_need_gb() {
  local rd; rd="$(cat "$STATE_DIR/c2_ocr_smoke.run_dir")" || return 1
  python - "$rd/train/smoke.json" "${VRAM_MARGIN_GB:-1.5}" <<'EOF'
import json, math, sys
d = json.load(open(sys.argv[1]))
peak = max(v["peak_mb_max"] for v in d["by_length"].values()) / 1024
print(math.ceil((peak + float(sys.argv[2])) * 2) / 2)
EOF
}

# Eval of one adapter on bal through run_eval.sh --resume: own run dir (remembered in
# $STATE_DIR/<key>.run_dir), config.yaml = c2_eval_bal.yaml with P4_RUN_DIR/SEED filled in plus
# optional sed EXTRA edits; waits for exit_code. eval_arm is the real eval of an arm and seed.
eval_run() {  # eval_run KEY JOBNAME P4_RUN_DIR SEED NEED_GB [SED_EXPR...]
  local key=$1 jobname=$2 trd=$3 seed=$4 need=$5 f="$STATE_DIR/$1.run_dir" rd; shift 5
  local ad=${ADAPTER_SUB:-best_adapter}  # adapter dir under train/seed<s> (v2: selected_adapter)
  [ -d "$trd/train/seed$seed/$ad" ] || { echo "no $ad in $trd/train/seed$seed" >&2; return 1; }
  if [ -f "$f" ] && [ -d "$(cat "$f")" ]; then rd="$(cat "$f")"; else
    rd="$(python -m la.runner.rundir create --job "$jobname")" || return 1
    sed -e "s#\${P4_RUN_DIR}#$trd#" -e "s#\${SEED}#$seed#" \
        -e "s#/best_adapter\$#/$ad#" \
        -e "s/min_free_vram_gb: [0-9.]*/min_free_vram_gb: $need/" configs/c2_eval_bal.yaml > "$rd/config.yaml"
    grep -q "train/seed$seed/$ad\$" "$rd/config.yaml" || { echo "adapter not set in $rd/config.yaml" >&2; return 1; }
    for e in "$@"; do sed -i -e "$e" "$rd/config.yaml"; done
    echo "$rd" > "$f"
  fi
  # GRAB (as for the training arms): weights wait in RAM, poll GRAB_POLL_S, reserve NEED_GB so
  # the per-sample budget check (device free + own reserved) always passes once loaded
  if [ "${GRAB:-1}" = "1" ] && [ ! -f "$rd/config.resident.yaml" ]; then
    python - "$rd/config.yaml" "$need" "${GRAB_POLL_S:-5}" "${GRAB_WAIT_MIN:-1440}" <<'EOF2' || return 1
import sys, yaml
path, need, poll, wait = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
cfg = yaml.safe_load(open(path))
cfg["runtime"].update(min_free_vram_gb=need, vram_poll_s=poll, wait_free_vram_max_min=wait,
                      reserve_vram_gb=need)
yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
EOF2
  fi
  LAST_LOG="$rd/log.txt"
  if [ "$(cat "$rd/exit_code" 2>/dev/null)" = "0" ]; then log "$key: already done ($rd)"; return 0; fi
  log "$key: run dir $rd"
  bash scripts/run_eval.sh "$rd/config.yaml" --resume "$rd" --yes > "$rd/launcher.out" 2>&1 \
    || { cat "$rd/launcher.out"; return 1; }
  sleep 30
  while [ ! -f "$rd/exit_code" ]; do sleep 60; done
  return "$(cat "$rd/exit_code")"
}

# Full bal eval of the C2 v2 selected adapter (Phong 2026-11-03: inserted before V2_EVAL_BEFORE,
# default c2_ocr_gt_s1, so v2 is judged on SROIE/HierText/DocLayNet before more v1 seeds run).
# Run dir of v2 seed S from cache/c2/v2_state/c2_v2_s<S>.run_dir; same runs as eval_arm.
eval_v2() {  # eval_v2 SEED
  local trd; trd="$(cat "$SHARED/cache/c2/v2_state/c2_v2_s$1.run_dir")" || return 1
  ADAPTER_SUB=selected_adapter eval_run "eval_c2_v2_s$1" "c2_eval_bal_c2_v2_s$1" "$trd" "$1" "${NEED_GB_EVAL:-9.5}"
}

# C2 v2 seeds V2_SEEDS (Phong 2026-11-03: "1 2", after the v1 evals of seed V2_AFTER_SEED=1 and
# before v1 seed 2): per seed train configs/c2_v2.yaml (run dir like scripts/run_c2_v2.sh, state in
# cache/c2/v2_state), c2_select.py picks the epoch passing the COCO guard, then the full bal eval of
# selected_adapter (eval_v2). A seed whose epochs all fail the guard (select exit 4) is logged and
# its eval skipped; the chain goes on.
V2_STATE=$SHARED/cache/c2/v2_state; mkdir -p "$V2_STATE"
train_v2() {  # train_v2 SEED NEED_GB
  local s=$1 need=$2 f="$V2_STATE/c2_v2_s$1.run_dir" rd
  if [ -f "$f" ] && [ -d "$(cat "$f")" ]; then rd="$(cat "$f")"; else
    rd="$(python -m la.runner.rundir create --job "c2_v2_s$s")" || return 1
    sed -e "s#dir: \"/var/tmp/\${USER}/la/ckpt\"#dir: \"$CKPT_DIR\"#" -e "s/^  seeds: \[0, 1, 2\]/  seeds: [$s]/" \
      configs/c2_v2.yaml > "$rd/config.yaml"
    grep -q "$CKPT_DIR" "$rd/config.yaml" && grep -q "^  seeds: \[$s\]" "$rd/config.yaml" \
      || { echo "config rewrite failed in $rd" >&2; return 1; }
    nvidia-smi > "$rd/nvidia_smi_start.txt" 2>&1
    echo "$rd" > "$f"
  fi
  echo "$rd" > "$STATE_DIR/c2_v2_s$s.run_dir"   # step_done c2_v2_s<s> looks here
  python - "$rd/config.yaml" "$need" "${GRAB_POLL_S:-5}" "${GRAB_WAIT_MIN:-1440}" "${VRAM_MARGIN_GB:-1.5}" <<'EOF' || return 1
import sys, yaml
path, need, poll, wait, margin = sys.argv[1], *map(float, sys.argv[2:])
cfg = yaml.safe_load(open(path))
cfg.setdefault("runtime", {}).update(min_free_vram_gb=need, vram_poll_s=poll, wait_free_vram_max_min=wait,
                                     reserve_vram_gb=max(need - margin, 0.0))
yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
EOF
  LAST_LOG="$rd/log.txt"
  if [ "$(cat "$rd/exit_code" 2>/dev/null)" = "0" ]; then log "c2_v2_s$s: already done ($rd)"; return 0; fi
  rm -f "$rd/exit_code"
  log "c2_v2_s$s: run dir $rd, needs $need GB"
  python scripts/train.py --run-dir "$rd" 2>&1 | tee -a "$rd/log.txt"
  local rc=${PIPESTATUS[0]}
  echo "$rc" > "$rd/exit_code"
  return "$rc"
}

select_v2() {  # select_v2 SEED: 0 also when no epoch passes the guard (then no selected_adapter)
  local s=$1 trd; trd="$(cat "$V2_STATE/c2_v2_s$1.run_dir")" || return 1
  if [ -f "$trd/train/seed$s/selection.json" ]; then log "select_v2_s$s: already done"; return 0; fi
  LAST_LOG="$V2_STATE/select_s$s.$(date +%m%d_%H%M%S).log"
  python scripts/c2_select.py --run-dir "$trd" --seed "$s" --n-coco "${N_COCO:-30}" \
    --min-free-vram-gb "${NEED_GB_EVAL:-9.5}" --wait-free-vram-max-min "${GRAB_WAIT_MIN:-1440}" \
    --poll-s "${GRAB_POLL_S:-5}" 2>&1 | tee "$LAST_LOG"
  local rc=${PIPESTATUS[0]}
  [ "$rc" -eq 4 ] && { log "select_v2_s$s: no epoch passes the COCO guard; eval skipped"; return 0; }
  return "$rc"
}

run_v2_seed() {  # run_v2_seed SEED
  local s=$1 g; g=$([ "${GRAB:-1}" = "1" ] && echo 0 || echo "${NEED_GB_EVAL:-9.5}")
  step "c2_v2_s$s" "$([ "${GRAB:-1}" = "1" ] && echo 0 || echo "$NEED_TRAIN")" train_v2 "$s" "$NEED_TRAIN"
  step "select_v2_s$s" "$g" select_v2 "$s"
  if [ -n "${DRY:-}" ] || [ -d "$(cat "$V2_STATE/c2_v2_s$s.run_dir")/train/seed$s/selected_adapter" ]; then
    step "eval_c2_v2_s$s" "$g" eval_v2 "$s"
  else
    log "eval_c2_v2_s$s: skipped (no selected_adapter)"
  fi
}

eval_arm() {  # eval_arm JOB SEED
  local trd; trd="$(cat "$STATE_DIR/$1_s$2.run_dir")" || return 1
  eval_run "eval_$1_s$2" "c2_eval_bal_$1_s$2" "$trd" "$2" "${NEED_GB_EVAL:-9.5}"
}

# Eval smoke: the smoke adapter exported fp16 into <smoke run dir>/train/seed0/best_adapter (the
# layout eval_arm reads), 1 image per dataset, sampling seed 0 only; then every pred must carry
# the adapter and no error.
eval_smoke() {
  local srd rd; srd="$(cat "$STATE_DIR/c2_ocr_smoke.run_dir")" || return 1
  [ -d "$srd/train/seed0/best_adapter" ] || python -c "import sys; from la.train.loop import \
export_adapter_fp16; export_adapter_fp16(sys.argv[1], sys.argv[2])" \
    "$srd/train/smoke_adapter" "$srd/train/seed0/best_adapter" || return 1
  eval_run eval_smoke c2_eval_smoke "$srd" 0 "${NEED_GB_EVAL:-11}" \
    "s/^  limit: null/  limit: 1/" "s/^  seeds: \[0, 1, 2\]/  seeds: [0]/" || return $?
  rd="$(cat "$STATE_DIR/eval_smoke.run_dir")"
  python - "$rd/preds.jsonl" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
bad = [r for r in rows if r.get("error") is not None or not r.get("adapter")]
print(f"eval smoke: {len(rows)} preds, {len(bad)} with an error or without the adapter")
sys.exit(1 if bad or len(rows) < 5 else 0)
EOF
}

# 0. C3 first: one GPU job of ours at a time
if [ -z "${DRY:-}" ]; then
  n=0
  while pgrep -f "run_c3_chain.sh|scripts/c3_extract.py|scripts/c3_train.py" > /dev/null; do
    [ $((n % 60)) -eq 0 ] && status "waiting for the C3 chain to finish"
    n=$((n + 1)); sleep 60
  done
fi

PSEUDO=$(PYTHONPATH=src python -c "from la.train import loop; \
print(loop.load_train_config('configs/c2_ocr.yaml').train.distill.pseudo_path)" 2>/dev/null | tail -1)
log "python $(command -v python), pseudo labels ${PSEUDO:-?}, ckpt $CKPT_DIR, arms: $ARMS"

# 1. pseudo labels
if [ -n "$PSEUDO" ] && [ -f "$PSEUDO.done" ]; then
  log "pseudo labels: already done"
else
  step pseudo "${NEED_GB_PSEUDO:-10}" python scripts/c2_pseudolabel.py --config configs/c2_ocr.yaml
fi

# 2-4. sanity gate, smoke (-> training VRAM), eval smoke
step sanity "${NEED_GB_SANITY:-10}" train_arm c2_ocr --sanity-only "${NEED_GB_SANITY:-10}"   # forward only
step smoke "${NEED_GB_SMOKE:-12}" train_arm c2_ocr --smoke "${NEED_GB_SMOKE:-12}"
if [ -n "${DRY:-}" ]; then NEED_TRAIN=${NEED_GB_TRAIN:-13}; else
  NEED_TRAIN=${NEED_GB_TRAIN:-$(smoke_need_gb)} || fail "smoke.json without peak_mb_max"
fi
log "training needs ${NEED_TRAIN} GB free (smoke peak + ${VRAM_MARGIN_GB:-1.5} GB margin)"
step eval_smoke "${NEED_GB_EVAL:-11}" eval_smoke

# C3 NTP-vs-MTP check (2026-11-04, results/c3_v1_diagnosis.md "Check before v2b"): one optional
# GPU job (~30-35 min, ~11 GB reserved) between c2_ocr_gt_s1 and the seed-1 evals. Waits up to
# C3_NTP_WAIT_MIN (60) for C3_NTP_NEED_GB (12) free; any failure or timeout is logged and the chain
# goes on (rerun it by hand later). C3_NTP=0 disables. Then the CPU analysis -> results/c3_ntp_vs_mtp.md.
c3_ntp_check() {
  if [ -n "${DRY:-}" ]; then log "DRY c3_ntp_extract (waits up to ${C3_NTP_WAIT_MIN:-60} min for ${C3_NTP_NEED_GB:-12} GB)"; return 0; fi
  local f="$STATE_DIR/c3_ntp_extract.run_dir" rd out="$SHARED/cache/c3/heldout_ntp_v1" n=0
  if [ -f "$f" ] && [ -d "$(cat "$f")" ]; then rd="$(cat "$f")"; else
    rd="$SHARED/runs/$(hostname)/$(date +%Y%m%d-%H%M)_c3_ntp_extract"; mkdir -p "$rd"; echo "$rd" > "$f"
  fi
  [ "$(cat "$rd/exit_code" 2>/dev/null)" = "0" ] && { log "c3_ntp_extract: already done"; return 0; }
  while lt "$(free_gb)" "${C3_NTP_NEED_GB:-12}"; do
    n=$((n + 1))
    [ "$n" -gt $(( ${C3_NTP_WAIT_MIN:-60} * 2 )) ] && { log "c3_ntp_extract: no ${C3_NTP_NEED_GB:-12} GB in ${C3_NTP_WAIT_MIN:-60} min; skipped"; return 0; }
    sleep 30
  done
  log "c3_ntp_extract: run dir $rd, out $out"
  nvidia-smi > "$rd/nvidia_smi_start.txt" 2>&1
  python scripts/c3_extract.py --split heldout --per-dataset 200 --ntp-window 8 --out "$out" --resume \
    > "$rd/log.txt" 2>&1
  local rc=$?
  echo "$rc" > "$rd/exit_code"
  if [ "$rc" -ne 0 ]; then log "c3_ntp_extract: exit $rc (log $rd/log.txt); skipped"; return 0; fi
  python scripts/c3_ntp_vs_mtp.py --shards "$out" --out-md results/c3_ntp_vs_mtp.md \
    --out-json results/c3_ntp_vs_mtp.json >> "$rd/log.txt" 2>&1 \
    && log "c3_ntp_extract: done, results/c3_ntp_vs_mtp.md" || log "c3_ntp_vs_mtp.py failed (log $rd/log.txt)"
  return 0
}

# RefCOCOg no-regression evals (2026-11-04; configs/refcocog_stock.yaml, configs/c2_eval_refcocog.yaml,
# 400 queries, ~1.2-1.8 h each): stock once, then each C2 v2 seed's selected_adapter. Same GRAB
# handling and run dir bookkeeping as eval_run. REFCOCOG=0 disables.
eval_ref() {  # eval_ref KEY CFG [P4_RUN_DIR SEED]
  local key=$1 cfg=$2 trd=${3:-} seed=${4:-} f="$STATE_DIR/$1.run_dir" rd need=${NEED_GB_EVAL:-9.5}
  if [ -n "$trd" ] && [ ! -d "$trd/train/seed$seed/selected_adapter" ]; then
    log "$key: no selected_adapter in $trd; skipped"; return 0
  fi
  if [ -f "$f" ] && [ -d "$(cat "$f")" ]; then rd="$(cat "$f")"; else
    rd="$(python -m la.runner.rundir create --job "$key")" || return 1
    sed -e "s#\${P4_RUN_DIR}#$trd#" -e "s#\${SEED}#$seed#" "$cfg" > "$rd/config.yaml"
    [ -z "$trd" ] || grep -q "train/seed$seed/selected_adapter\$" "$rd/config.yaml" \
      || { echo "adapter not set in $rd/config.yaml" >&2; return 1; }
    echo "$rd" > "$f"
  fi
  python - "$rd/config.yaml" "$need" "${GRAB_POLL_S:-5}" "${GRAB_WAIT_MIN:-1440}" <<'EOF2' || return 1
import sys, yaml
path, need, poll, wait = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
cfg = yaml.safe_load(open(path))
cfg.setdefault("runtime", {}).update(min_free_vram_gb=need, vram_poll_s=poll, wait_free_vram_max_min=wait,
                                     reserve_vram_gb=need)
yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
EOF2
  LAST_LOG="$rd/log.txt"
  if [ "$(cat "$rd/exit_code" 2>/dev/null)" = "0" ]; then log "$key: already done ($rd)"; return 0; fi
  log "$key: run dir $rd"
  bash scripts/run_eval.sh "$rd/config.yaml" --resume "$rd" --yes > "$rd/launcher.out" 2>&1 \
    || { cat "$rd/launcher.out"; return 1; }
  sleep 30
  while [ ! -f "$rd/exit_code" ]; do sleep 60; done
  return "$(cat "$rd/exit_code")"
}

# 5. the arms, seed by seed
# Late-bound hooks (2026-11-04): scripts/chain_hooks/<name>.sh is sourced in a subshell when the
# chain reaches <name>, so steps can be added while the chain runs (the file is read at that moment).
# It may use step/eval_ref/log/status. A failing or missing hook never stops the chain.
run_hook() {
  local f="scripts/chain_hooks/$1.sh"
  [ -f "$f" ] || return 0
  log "hook $1: $f"
  if [ -n "${DRY:-}" ]; then log "DRY hook $1"; return 0; fi
  ( set +e; . "$f" ) || log "hook $1 failed (rc $?); continuing"
  return 0
}

for seed in $SEEDS; do
  for job in $ARMS; do
    if [ -n "${V2_EVAL_BEFORE-c2_ocr_gt_s1}" ] && [ "${job}_s$seed" = "${V2_EVAL_BEFORE-c2_ocr_gt_s1}" ]; then
      step eval_c2_v2_s0 "$([ "${GRAB:-1}" = "1" ] && echo 0 || echo "${NEED_GB_EVAL:-9.5}")" eval_v2 0
    fi
    # with GRAB the job itself waits (weights preloaded in RAM), so the chain does not wait first
    step "${job}_s$seed" "$([ "${GRAB:-1}" = "1" ] && echo 0 || echo "$NEED_TRAIN")" \
      train_arm "$job" "$seed" "$NEED_TRAIN"
  done
  if [ "$seed" = "1" ] && [ "${C3_NTP:-1}" = "1" ]; then c3_ntp_check; fi
  # RefCOCOg verdict for v2 s0 early (stock + v2 s0, ~3 h), before the v1 seed-1 evals
  if [ "$seed" = "1" ] && [ "${REFCOCOG:-1}" = "1" ]; then
    step refcocog_stock 0 eval_ref refcocog_stock configs/refcocog_stock.yaml
    step refcocog_c2_v2_s0 0 eval_ref refcocog_c2_v2_s0 configs/c2_eval_refcocog.yaml \
      "$(cat "$V2_STATE/c2_v2_s0.run_dir" 2>/dev/null)" 0
  fi
  # v2 seeds before the v1 seed-1 evals (2026-11-04 21:00): v2 is the main C2 arm, its 3-seed
  # verdict matters more than v1 seed-1 numbers. V2_FIRST=0 restores the old order.
  if [ "$seed" = "${V2_AFTER_SEED-1}" ] && [ "${V2_FIRST:-1}" = "1" ]; then
    for s in ${V2_SEEDS-1 2}; do run_v2_seed "$s"; run_hook "after_v2_s$s"; done
  fi
  for job in $ARMS; do
    step "eval_${job}_s$seed" "$([ "${GRAB:-1}" = "1" ] && echo 0 || echo "${NEED_GB_EVAL:-9.5}")" eval_arm "$job" "$seed"
  done
  if [ "$seed" = "${V2_AFTER_SEED-1}" ] && [ "${V2_FIRST:-1}" != "1" ]; then
    for s in ${V2_SEEDS-1 2}; do run_v2_seed "$s"; run_hook "after_v2_s$s"; done
  fi
done
if [ "${REFCOCOG:-1}" = "1" ]; then
  step refcocog_stock 0 eval_ref refcocog_stock configs/refcocog_stock.yaml
  for s in 0 ${V2_SEEDS-1 2}; do
    f="$V2_STATE/c2_v2_s$s.run_dir"
    if [ -n "${DRY:-}" ] || [ -f "$f" ]; then
      step "refcocog_c2_v2_s$s" 0 eval_ref "refcocog_c2_v2_s$s" configs/c2_eval_refcocog.yaml "$(cat "$f" 2>/dev/null)" "$s"
    fi
  done
fi
run_hook before_done
status "DONE: all arms and evals finished"
