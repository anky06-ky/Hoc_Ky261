#!/usr/bin/env bash
# Print environment facts needed for every run log.
cd "$(dirname "$0")/.."
source env/fitlab.env
echo "host: $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
echo "python: $(python -V 2>&1) at $(which python)"
python - <<'PY'
import importlib
for m in ["numpy", "cv2", "PIL", "transformers", "decord", "lmdb", "torch", "torchvision", "peft"]:
    try:
        mod = importlib.import_module(m)
        print(f"{m}: {getattr(mod, '__version__', '?')}")
    except Exception as e:
        print(f"{m}: MISSING ({type(e).__name__})")
try:
    import torch
    print("cuda available:", torch.cuda.is_available(), "| arch list:", torch.cuda.get_arch_list())
    if torch.cuda.is_available():
        print("device:", torch.cuda.get_device_name(0), "cap:", torch.cuda.get_device_capability(0))
        x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
        print("fp16 matmul ok:", torch.isfinite(x @ x).all().item())
except ImportError:
    pass
PY
echo "model dir: $LA_MODEL_DIR $( [ -d "$LA_MODEL_DIR" ] && du -sh "$LA_MODEL_DIR" | cut -f1 || echo '(missing)')"
echo "data dir:  $DATA_DIR $( [ -d "$DATA_DIR" ] && echo ok || echo '(missing)')"
echo "wheels:    $(ls "$WHEEL_DIR" 2>/dev/null | wc -l) files"
