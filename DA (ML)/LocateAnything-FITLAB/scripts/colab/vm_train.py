#!/usr/bin/env python
"""Runs ON the Colab VM: scripts/train.py with the splits read from the data pack.

la.data.splits.load_split needs the full official annotation files (~1 GB, FITLAB only); the
pack (scripts/colab_pack.py) holds the already resolved splits with image paths relative to the
pack, so load_split is replaced by a lookup in PACK/splits.pkl. Everything else is unchanged.
  /content/venv/bin/python scripts/colab/vm_train.py --pack /content/pack -- --run-dir RD [--smoke]
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    pack = os.path.abspath(a.pack)
    with open(os.path.join(pack, "splits.pkl"), "rb") as f:
        splits = pickle.load(f)

    def load_split(name, source, split, split_seed=0):
        rows = splits[(name, source, split, split_seed)]
        return [dataclasses.replace(s, image_path=os.path.join(pack, s.image_path), split=split) for s in rows]

    import la.data.splits as sp
    sp.load_split = load_split
    from la.train import loop
    if hasattr(loop, "load_split"):
        loop.load_split = load_split

    import train  # scripts/train.py
    rest = a.rest[1:] if a.rest[:1] == ["--"] else a.rest
    return train.main(rest)


if __name__ == "__main__":
    raise SystemExit(main())
