#!/usr/bin/env bash
# Create/update the project venv. Usage: bash env/setup_venv.sh [base|torch|post|offline312]
# offline312: machines with no internet and system Python 3.12; venv at
# $HOME/.local/share/la/venv312, everything from $WHEEL_DIR/py312.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "${1:-}" = offline312 ]; then
  V=$HOME/.local/share/la/venv312
  [ -x "$V/bin/python" ] || /usr/bin/python3.12 -m venv "$V"
  "$V/bin/pip" install --no-index --find-links "$(pwd)/wheels/py312" -r env/requirements-offline-py312.txt
  "$V/bin/pip" freeze > "env/requirements-lock-$(hostname).txt"
  exit 0
fi
source env/fitlab.env
PY311=$HOME/.local/share/uv/python/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11
[ -x .venv/bin/python ] || "$PY311" -m venv .venv
source .venv/bin/activate
stage=${1:-base}
case "$stage" in
  base)  pip install -r env/requirements-base.txt ;;
  torch) pip install --no-index --find-links "$WHEEL_DIR" -r env/requirements-torch.txt ;;
  post)  python -c "import torch" && pip install -r env/requirements-post-torch.txt ;;
  *) echo "unknown stage: $stage" >&2; exit 1 ;;
esac
pip freeze > env/requirements-lock.txt
