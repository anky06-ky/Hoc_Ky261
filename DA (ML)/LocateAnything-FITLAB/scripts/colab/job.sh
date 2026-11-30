#!/usr/bin/env bash
# Colab training job driven from FITLAB, with a watchdog (2026-11-05, Phong).
#   bash scripts/colab/job.sh start NAME SRC_CONFIG [--smoke]   # new local run dir + launch watchdog
#   bash scripts/colab/job.sh status NAME                       # one-screen status
#   bash scripts/colab/job.sh stop NAME                         # stop watchdog (VM keeps running)
# Watchdog loop (every POLL_S, 60 s):
#   - session missing/dead -> colab new (GPU), upload code + lock + data pack + config, vm_setup.sh,
#     upload the last synced checkpoint, relaunch training (train.py resumes from its checkpoints);
#   - training process gone on the VM without exit_code -> relaunch (resume);
#   - every SYNC_S (900 s) and at the end: run dir + checkpoints pulled back to FITLAB;
#   - exit_code on the VM -> final sync, then `colab stop` (STOP_WHEN_DONE=1) so no compute units burn.
# FITLAB is the source of truth: runs/colab-l4/NAME (run dir, as any other run dir) and
# cache/colab/ckpt/colab-l4__NAME (checkpoints). The VM copy is disposable.
# Env: SESSION (c3b), GPU (L4), POLL_S, SYNC_S, STOP_WHEN_DONE (1), MAX_RESTARTS (20), PACK (data pack dir).
set -uo pipefail
cd "$(dirname "$0")/../.."
P=$PWD
C=${COLAB:-$HOME/.local/colabcli/bin/colab}
S=${SESSION:-c3b}; GPU=${GPU:-L4}
POLL=${POLL_S:-60}; SYNC=${SYNC_S:-900}; MAXR=${MAX_RESTARTS:-20}
HOSTDIR=colab-l4
CMD=${1:?start|status|stop|watch}; NAME=${2:?run name}
LRD=$P/runs/$HOSTDIR/$NAME                     # local run dir (synced copy)
LCK=$P/cache/colab/ckpt/${HOSTDIR}__$NAME      # local checkpoints (synced copy)
VRD=/content/runs/$HOSTDIR/$NAME               # VM run dir
VCK=/content/ckpt/${HOSTDIR}__$NAME            # VM checkpoints (cfg checkpoint.dir = /content/ckpt)
STG=/var/tmp/$USER/colab/$NAME; mkdir -p "$STG"
log() { echo "[colab-job $(date '+%F %T')] $*"; }

# run a bash command on the VM; prints its output; returns its exit code (99 = exec/transport failed)
vm() {
  local q out rc
  q=$(python3 -c 'import json,sys;print(json.dumps(sys.argv[1]))' "$1")
  out=$(printf 'import subprocess\nr=subprocess.run(%s,shell=True,executable="/bin/bash",stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)\nprint(r.stdout,end="")\nprint("__RC__",r.returncode)\n' "$q" \
        | timeout "${2:-600}" "$C" exec -s "$S" 2>&1)
  rc=$(sed -n 's/^__RC__ \([0-9]*\)$/\1/p' <<<"$out" | tail -1)
  sed '/^__RC__ /d' <<<"$out"
  [ -n "$rc" ] || return 99
  return "$rc"
}
alive() { timeout 120 "$C" status -s "$S" </dev/null 2>&1 | grep -qE "Status: (IDLE|BUSY|RUNNING|READY)"; }

pack_code() {  # current tree (incl. uncommitted changes) -> STG/code.tgz, plus .git_head
  git -C "$P" rev-parse HEAD > "$STG/git_head" 2>/dev/null
  (cd "$P" && git ls-files -co --exclude-standard -- src scripts configs env pytest.ini) > "$STG/files.txt"
  tar -czf "$STG/code.tgz" -C "$P" -T "$STG/files.txt" -C "$STG" --transform 's,^git_head$,.git_head,' git_head
}

setup_vm() {
  log "setup: uploading code, lock, pack, config"
  pack_code
  [ -f "$STG/pack.tgz" ] && [ ! "$PACK/manifest.json" -nt "$STG/pack.tgz" ] || tar -czf "$STG/pack.tgz" -C "$PACK" .
  vm "mkdir -p /content/upload $VRD $VCK" 120 >/dev/null || return 1
  for f in "$STG/code.tgz:/content/upload/code.tgz" "$P/env/requirements-lock-coder-2474802010304.txt:/content/upload/lock.txt" \
           "$STG/pack.tgz:/content/upload/pack.tgz" "$P/scripts/colab/vm_setup.sh:/content/vm_setup.sh" \
           "$LRD/config.yaml:$VRD/config.yaml"; do
    timeout 3600 "$C" upload -s "$S" "${f%%:*}" "${f#*:}" </dev/null >/dev/null 2>&1 || { log "upload failed: ${f%%:*}"; return 1; }
  done
  log "setup: vm_setup.sh (first time ~10-15 min: venv + 7 GB weights)"
  vm "bash /content/vm_setup.sh" 3600 | tail -5 || { log "vm_setup failed"; return 1; }
  # restore the last synced state (run dir logs + checkpoints) so train.py resumes
  if [ -d "$LCK" ] && [ -n "$(ls -A "$LCK" 2>/dev/null)" ]; then
    tar -czf "$STG/restore.tgz" -C "$P/cache/colab/ckpt" "${HOSTDIR}__$NAME" -C "$P/runs/$HOSTDIR" "$NAME"
    timeout 3600 "$C" upload -s "$S" "$STG/restore.tgz" /content/upload/restore.tgz </dev/null >/dev/null 2>&1 \
      && vm "mkdir -p /content/runs/$HOSTDIR && tar -xzf /content/upload/restore.tgz -C /content/ckpt ${HOSTDIR}__$NAME && tar -xzf /content/upload/restore.tgz -C /content/runs/$HOSTDIR $NAME && rm -f $VRD/exit_code" 600 >/dev/null \
      && log "setup: restored checkpoints from FITLAB"
  fi
}

launch() {
  local extra=""; [ -f "$LRD/.smoke" ] && extra="--smoke"
  vm "cd /content/la && tmux kill-session -t train 2>/dev/null; tmux new -d -s train \"export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; /content/venv/bin/python scripts/colab/vm_train.py --pack /content/pack -- --run-dir $VRD $extra 2>&1 | tee -a $VRD/log.txt; echo \\\${PIPESTATUS[0]} > $VRD/exit_code\"" 120 >/dev/null \
    && log "launched training in tmux 'train' on the VM ($VRD $extra)"
}

sync_back() {  # VM -> FITLAB (run dir + checkpoints), atomic per file set
  vm "tar -czf /content/sync.tgz -C /content/runs/$HOSTDIR $NAME -C /content/ckpt ${HOSTDIR}__$NAME 2>/dev/null; ls -la /content/sync.tgz | awk '{print \$5}'" 900 >/dev/null || return 1
  timeout 3600 "$C" download -s "$S" /content/sync.tgz "$STG/sync.tgz" </dev/null >/dev/null 2>&1 || { log "sync: download failed"; return 1; }
  rm -rf "$STG/x" && mkdir -p "$STG/x" && tar -xzf "$STG/sync.tgz" -C "$STG/x" || return 1
  mkdir -p "$LRD" "$LCK"
  cp -a "$STG/x/$NAME/." "$LRD/"
  [ -d "$STG/x/${HOSTDIR}__$NAME" ] && rsync -a --delete "$STG/x/${HOSTDIR}__$NAME/" "$LCK/" 2>/dev/null \
    || { [ -d "$STG/x/${HOSTDIR}__$NAME" ] && rm -rf "$LCK" && cp -a "$STG/x/${HOSTDIR}__$NAME" "$LCK"; }
  date +%s > "$LRD/.last_sync"
  log "sync: $(du -sh "$STG/sync.tgz" | cut -f1) -> $LRD"
}

watch() {
  local restarts=0 last_sync=0 st
  log "watchdog: session $S ($GPU), run $NAME, pid $$"
  echo $$ > "$LRD/.watchdog_pid"
  while true; do
    if ! alive; then
      [ "$restarts" -ge "$MAXR" ] && { log "giving up after $restarts restarts"; exit 1; }
      restarts=$((restarts + 1))
      log "session $S not alive -> new VM (restart $restarts/$MAXR)"
      timeout 900 "$C" stop -s "$S" </dev/null >/dev/null 2>&1
      timeout 1800 "$C" new -s "$S" --gpu "$GPU" </dev/null 2>&1 | tail -2
      alive || { log "colab new failed; retry in 5 min"; sleep 300; continue; }
      setup_vm && launch || { log "setup/launch failed; retry in 5 min"; sleep 300; continue; }
      last_sync=$(date +%s)
    fi
    st=$(vm "if [ ! -f /content/.la_setup/weights ] || [ ! -f $VRD/config.yaml ]; then echo NOSETUP; elif [ -f $VRD/exit_code ]; then echo EXIT \$(cat $VRD/exit_code); elif tmux has-session -t train 2>/dev/null; then echo RUNNING; else echo GONE; fi" 120 | tail -1)
    case "$st" in
      EXIT*)
        log "training ended on the VM: $st"; sync_back || sync_back
        if [ "${STOP_WHEN_DONE:-1}" = 1 ]; then timeout 900 "$C" stop -s "$S" </dev/null >/dev/null 2>&1; log "VM stopped (compute units released)"; fi
        rm -f "$LRD/.watchdog_pid"; exit 0 ;;
      NOSETUP)
        log "VM alive but not set up -> setup + launch"
        setup_vm && launch || { log "setup/launch failed; retry in 5 min"; sleep 300; continue; } ;;
      GONE)
        log "training process gone without exit_code -> sync + relaunch (resume)"
        sync_back; launch ;;
      RUNNING) ;;
      *) log "status check failed ($st); retry next poll" ;;
    esac
    if [ $(( $(date +%s) - last_sync )) -ge "$SYNC" ]; then sync_back && last_sync=$(date +%s); fi
    sleep "$POLL"
  done
}

case "$CMD" in
  start)
    SRC=${3:?source config}; mkdir -p "$LRD"
    [ "${4:-}" = "--smoke" ] && touch "$LRD/.smoke"
    # same config, paths rewritten for the VM
    "$P/.venv312/bin/python" - "$SRC" "$LRD/config.yaml" "$(cat "$PACK/manifest.json" | python3 -c 'import json,sys;print(json.load(sys.stdin)["pseudo"] or "")')" <<'EOF'
import sys, yaml
src, dst, pseudo = sys.argv[1:4]
cfg = yaml.safe_load(open(src))
cfg["model"]["dir"] = "/content/models/LocateAnything-3B"
cfg["train"]["checkpoint"]["dir"] = "/content/ckpt"
if pseudo and cfg["train"].get("distill", {}).get("pseudo_path"):
    cfg["train"]["distill"]["pseudo_path"] = "/content/pack/pseudo/" + pseudo
rt = cfg.setdefault("runtime", {})
rt.update(wait_free_vram_max_min=10)          # own GPU: no long VRAM hunt
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False)
EOF
    setsid nohup env SESSION="$S" GPU="$GPU" PACK="$PACK" bash "$0" watch "$NAME" >> "$LRD/watchdog.log" 2>&1 < /dev/null &
    echo "watchdog started; log: $LRD/watchdog.log" ;;
  watch) : "${PACK:?PACK}"; mkdir -p "$LRD"; watch ;;
  stop)
    pid=$(cat "$LRD/.watchdog_pid" 2>/dev/null) && kill "$pid" && echo "watchdog $pid stopped (VM still running: colab stop -s $S)" ;;
  status)
    echo "== watchdog"; pid=$(cat "$LRD/.watchdog_pid" 2>/dev/null); [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && echo "alive (pid $pid)" || echo "not running"
    tail -n 5 "$LRD/watchdog.log" 2>/dev/null
    echo "== colab"; "$C" usage </dev/null 2>&1 | tail -3; timeout 120 "$C" status -s "$S" </dev/null 2>&1 | tail -1
    echo "== VM"; vm "nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader; tail -c 2000 $VRD/log.txt | tr '\r' '\n' | grep -v '^\$' | tail -4 | cut -c1-200; tail -n1 $VRD/train/seed*/train_log.jsonl 2>/dev/null | cut -c1-160" 120
    echo "== last sync to FITLAB: $( [ -f "$LRD/.last_sync" ] && date -d @"$(cat "$LRD/.last_sync")" '+%F %T' || echo never) -> $LRD" ;;
  *) echo "usage: $0 start|watch|status|stop NAME ..." >&2; exit 2 ;;
esac
