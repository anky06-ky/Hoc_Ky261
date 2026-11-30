#!/usr/bin/env python
"""CLI around la.runner.eval (SPEC §6.6).

  python scripts/eval.py --config configs/p1_mini.yaml --dry-run
  python scripts/eval.py --config configs/p1_mini.yaml --estimate
  python scripts/eval.py --config configs/p1_mini.yaml --run-dir runs/<host>/<dir>
  python scripts/eval.py --run-dir runs/<host>/<dir>            # resume

Normally launched through scripts/run_eval.sh (tmux, estimate first, exit_code file).
"""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from la.runner.eval import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
