#!/usr/bin/env bash
# Runs ON the Colab VM (uploaded by scripts/colab/job.sh). Idempotent: every step leaves a marker
# under /content/.la_setup and is skipped next time, so a reconnect only redoes what a fresh VM lacks.
#   bash /content/vm_setup.sh            (expects /content/upload/{code.tgz,pack.tgz,lock.txt})
# Layout: /content/la (code), /content/venv (py3.12, same lock as FITLAB), /content/models/LocateAnything-3B,
#         /content/pack (data pack from scripts/colab_pack.py), /content/runs, /content/ckpt
set -euo pipefail
M=/content/.la_setup; mkdir -p "$M" /content/runs /content/ckpt /content/models
log() { echo "[vm_setup $(date '+%F %T')] $*"; }
done_() { [ -f "$M/$1" ]; }
mark() { touch "$M/$1"; }

# 1. code (always refreshed: job.sh uploads the current tree)
rm -rf /content/la && mkdir -p /content/la && tar -xzf /content/upload/code.tgz -C /content/la
log "code: $(cat /content/la/.git_head 2>/dev/null || echo '?')"

# 2. python 3.12 venv with the FITLAB lock (torch 2.10.0+cu128 etc.)
if ! done_ venv; then
  command -v uv >/dev/null || pip install -q uv
  uv venv -q -p 3.12 /content/venv
  grep -vE '^(-e |#|$)' /content/upload/lock.txt > /tmp/lock.txt
  uv pip install -q -p /content/venv/bin/python --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu128 -r /tmp/lock.txt
  uv pip install -q -p /content/venv/bin/python huggingface_hub
  mark venv; log "venv ready"
fi
/content/venv/bin/python -c "import torch,transformers,peft;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0),'transformers',transformers.__version__,'peft',peft.__version__)"

# 3. weights straight from HuggingFace (public repo), sha256 checked by hf_hub
if ! done_ weights; then
  /content/venv/bin/python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("nvidia/LocateAnything-3B", local_dir="/content/models/LocateAnything-3B", max_workers=8)
EOF
  mark weights; log "weights ready: $(du -sh /content/models/LocateAnything-3B | cut -f1)"
fi

# 4. data pack
if ! done_ pack || [ /content/upload/pack.tgz -nt "$M/pack" ]; then
  rm -rf /content/pack && mkdir -p /content/pack && tar -xzf /content/upload/pack.tgz -C /content/pack
  mark pack; log "pack ready: $(cat /content/pack/manifest.json | head -c 300)"
fi
command -v tmux >/dev/null || (apt-get -qq update && apt-get -qq install -y tmux >/dev/null)
log "setup done"
