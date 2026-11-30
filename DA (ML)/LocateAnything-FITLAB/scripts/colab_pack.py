#!/usr/bin/env python
"""Pack the data one training config needs, to train it on a Colab VM (2026-11-05).

The official train/heldout/test splits are resolved here on FITLAB (they need the full
annotation files, ~1 GB), pickled with image paths rewritten relative to the pack, and only the
images the run reads (train pool + held-out loss/gen subsets) are copied. On the VM,
scripts/colab/vm_train.py makes la.data.splits.load_split read this pickle instead.

  python scripts/colab_pack.py --config RUN_DIR/config.yaml --out /var/tmp/coder/c3b_pack
  -> OUT/splits.pkl, OUT/images/<dataset>/<file>, OUT/pseudo/<pseudo file + .done>, OUT/manifest.json
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pickle
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from la.data.splits import load_split  # noqa: E402
from la.train import loop  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = loop.load_train_config(a.config)
    d = cfg.data
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    data = loop._load_data(cfg)  # same pool / held-out selection as the real run
    needed = {k for k in data.train_pool} | {k for k in data.heldout_loss} | {k for k in data.heldout_gen}

    splits: dict = {}
    copied = 0
    for name in d.datasets:
        for split in ("train", "heldout", "test"):
            rows = load_split(name, d.source, split, d.split_seed)
            new = []
            for s in rows:
                rel = f"images/{name}/{hashlib.sha1(s.sample_id.encode()).hexdigest()[:16]}" \
                      f"{os.path.splitext(s.image_path)[1].lower() or '.jpg'}"
                if (name, s.sample_id) in needed:
                    dst = out / rel
                    if not dst.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(s.image_path, dst)
                        copied += 1
                new.append(dataclasses.replace(s, image_path=rel))
            splits[(name, d.source, split, d.split_seed)] = new
    with open(out / "splits.pkl", "wb") as f:
        pickle.dump(splits, f)

    pseudo = getattr(getattr(cfg.train, "distill", None), "pseudo_path", None)
    if pseudo:
        (out / "pseudo").mkdir(exist_ok=True)
        for p in (pseudo, pseudo + ".done"):
            if os.path.exists(p):
                shutil.copyfile(p, out / "pseudo" / os.path.basename(p))

    man = {"config": os.path.abspath(a.config), "n_needed": len(needed), "n_copied": copied,
           "splits": {"/".join(map(str, k)): len(v) for k, v in splits.items()},
           "pseudo": os.path.basename(pseudo) if pseudo else None}
    json.dump(man, open(out / "manifest.json", "w"), indent=1)
    print(json.dumps(man, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
