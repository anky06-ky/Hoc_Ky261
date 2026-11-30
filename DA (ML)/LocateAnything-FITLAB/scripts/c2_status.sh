#!/usr/bin/env bash
# One-screen progress of scripts/run_c2_chain.sh: chain state, GPU, every run dir it created
# (training epochs / eval progress / exit code).
#   bash scripts/c2_status.sh
cd "$(dirname "$0")/.."
STATE_DIR=cache/c2/chain_state
echo "chain:  $(cat "$STATE_DIR/STATUS" 2>/dev/null || echo 'no STATUS yet')"
if pgrep -f "run_c2_chain.sh" > /dev/null; then echo "        process alive"; else echo "        process NOT running"; fi
echo "gpu:    $(nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader)"
for f in "$STATE_DIR"/*.run_dir; do
  [ -f "$f" ] || continue
  rd=$(cat "$f"); key=$(basename "$f" .run_dir); line=""
  if [ -f "$rd/status.json" ]; then
    line=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); \
print(f\"eval {d['done']}/{d['total']}, eta {d.get('eta_s') or 0:.0f} s\")" "$rd/status.json" 2>/dev/null)
  fi
  ep=$(ls "$rd"/train/seed*/epochs.jsonl 2>/dev/null | head -1)
  if [ -n "$ep" ]; then
    line=$(python3 -c "import json,sys; e=[json.loads(l) for l in open(sys.argv[1])][-1]; \
h=(e.get('heldout_metrics') or {}).get('compat_f1_miou'); \
print(f\"train epoch {e.get('epoch')}, heldout f1_miou {h}\")" "$ep" 2>/dev/null)
  fi
  printf "%-26s exit=%-4s %s\n" "$key" "$(cat "$rd/exit_code" 2>/dev/null || echo '-')" "$line"
done
