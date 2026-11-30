# Sourced by run_c2_chain.sh (run_hook) after v2 seed 1: C3 v2 extraction (train ~2.6 h, heldout
# ~0.5 h, ~10 GB) + head training (~0.5 h, ~3 GB), then v2 seed 2 continues. Resumable; a failure
# is logged by the chain and skipped. Marker so the after_v2_s2 hook can retry if this one failed.
# idempotent: a re-run chain (after a reset) must not redo extraction or retrain the head
if [ -f "$SHARED/cache/c3/v2_done" ]; then log "c3v2 already done"; return 0; fi
L=runs/$(hostname)/c3v2_chain_$(date +%m%d_%H%M).log
status "c3v2: extraction + head training (log $L)"
HEAD=v2 V1_HEAD=runs/coder-2474802010304/20261029-1540_c3_head/head.pt \
  bash scripts/run_c3_chain.sh > "$L" 2>&1 < /dev/null
rc=$?
log "c3v2 chain exit $rc (log $L)"
[ "$rc" = 0 ] && touch "$SHARED/cache/c3/v2_done"
