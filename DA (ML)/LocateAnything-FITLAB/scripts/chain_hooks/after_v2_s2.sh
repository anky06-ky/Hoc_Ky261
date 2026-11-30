# Retry C3 v2 after v2 seed 2 if the after_v2_s1 hook did not finish it (resumable).
if [ ! -f "$SHARED/cache/c3/v2_done" ]; then
  . scripts/chain_hooks/after_v2_s1.sh
fi

# C3b smoke + train s0 + held-out check (Phong 2026-11-05: before the diagnostic eval below).
# Own subshell: a failed C3b step (step -> fail -> exit) must not skip the diagnostic eval.
( . scripts/chain_hooks/c3b.sh ) || log "c3b hook failed (rc $?); continuing"

# Diagnostic full bal eval of C2 v2 seed 1, epoch 1 (Phong 2026-11-05). Seed 1 failed the COCO
# guard on 30 images (ep1 fast -1.3); this measures the real COCO/OCR effect on bal. NOT a
# selected adapter: report it as "failed the guard", never as a v2 seed result.
DIAG_TRD="$(cat "$V2_STATE/c2_v2_s1.run_dir" 2>/dev/null)"
DIAG_SRC="$CKPT_DIR/$(hostname)__$(basename "$DIAG_TRD")/seed1/epoch0001"
DIAG_AD=diag_ep1_adapter
if [ -z "$DIAG_TRD" ] || [ ! -f "$DIAG_SRC/adapter_model.safetensors" ]; then
  log "diag s1 ep1: no run dir or checkpoint ($DIAG_SRC); skipped"
else
  if [ ! -f "$DIAG_TRD/train/seed1/$DIAG_AD/adapter_model.safetensors" ]; then
    python -c "import sys; from la.train.loop import export_adapter_fp16 as e; e(sys.argv[1], sys.argv[2])" \
      "$DIAG_SRC" "$DIAG_TRD/train/seed1/$DIAG_AD" || { log "diag s1 ep1: export failed"; return 0; }
  fi
  diag_eval() {
    ADAPTER_SUB=$DIAG_AD eval_run eval_c2_v2_s1_ep1_diag c2_eval_bal_c2_v2_s1_ep1_diag \
      "$DIAG_TRD" 1 "${NEED_GB_EVAL:-9.5}"
  }
  step eval_c2_v2_s1_ep1_diag 0 diag_eval
fi
