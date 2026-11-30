#!/usr/bin/env bash
# Snapshot of partial P1 dev scores (scripts/p1_partial.py) with the project environment loaded.
set -euo pipefail
cd "$(dirname "$0")/.."
source env/fitlab.env >/dev/null
exec nice "${LA_PY:-.venv312/bin/python}" scripts/p1_partial.py "$@"
