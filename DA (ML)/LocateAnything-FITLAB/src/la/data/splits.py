"""P4 train / heldout / test splits (SPEC §7.3).

`rex_internal`: test = the committed `dev` subset; the other Rex rows are hashed with
`split_seed` into heldout (`heldout_frac`) and train. `official_train`: train and heldout
come from the official train pool (la.data.official), test = `dev`.

Split files: configs/splits/<name>_<source>_s<seed>.json (schema la.splits/1).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Literal, Mapping, Optional, Sequence

from la.schemas import DatasetSample
from la.data import registry
from la.data.rex import file_sha256, read_rex_jsonl
from la.data.subsets import read_subset_file

log = logging.getLogger("la.data")

SPLITS_SCHEMA = "la.splits/1"
Source = Literal["rex_internal", "official_train"]
SPLIT_NAMES = ("train", "heldout", "test")


def _split_rank(seed: int, sid: str) -> str:
    return hashlib.sha256(f"split:{seed}:{sid}".encode("utf-8")).hexdigest()


def image_content_hash(path: str) -> str:
    """sha1 of the file bytes; catches the same image under two names across splits."""
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def assert_disjoint(splits: Mapping[str, Sequence[str]], *,
                    also: Sequence[Sequence[str]] = (),
                    exempt: Sequence[str] = ()) -> None:
    """Raise ValueError if an id is in two splits, repeated in one, or in any of `also`.

    Splits named in `exempt` are still checked against each other but not against `also`.
    The P4 `test` split *is* the dev subset, so check dev/mini leakage with
    `assert_disjoint(splits, also=[dev, mini], exempt=("test",))`, or pass only
    train/heldout; without `exempt` that call always raises.
    """
    seen: dict[str, str] = {}
    for name, ids in splits.items():
        for i in ids:
            if i in seen:
                where = "twice in" if seen[i] == name else f"in both {seen[i]!r} and"
                raise ValueError(f"id {i!r} {where} {name!r}")
            seen[i] = name
    skip = set(exempt)
    for k, extra in enumerate(also):
        for i in extra:
            if i in seen and seen[i] not in skip:
                raise ValueError(f"id {i!r} of split {seen[i]!r} also in also[{k}]")


def drop_content_dups(samples: Sequence[DatasetSample]) -> list[DatasetSample]:
    """Keep the first sample (by sample_id) of each set with identical image bytes, so the
    hash partition cannot put two copies in train and heldout (DocLayNet repeats pages)."""
    seen: set[str] = set()
    out = []
    for s in sorted(samples, key=lambda s: s.sample_id):
        h = image_content_hash(s.image_path)
        if h not in seen:
            seen.add(h)
            out.append(s)
    return out


def assert_content_disjoint(paths: Mapping[str, Sequence[str]]) -> int:
    """Hash every file; raise if identical bytes occur in two different splits.
    Returns the number of files hashed."""
    owner: dict[str, tuple[str, str]] = {}
    n = 0
    for split, ps in paths.items():
        for p in ps:
            h = image_content_hash(p)
            n += 1
            if h in owner and owner[h][0] != split:
                raise ValueError(f"same image content in {owner[h][0]!r} ({owner[h][1]}) "
                                 f"and {split!r} ({p})")
            owner.setdefault(h, (split, p))
    return n


def splits_path(name: str, source: str, split_seed: int = 0) -> Path:
    return registry.configs_dir() / "splits" / f"{name}_{source}_s{split_seed}.json"


def _hash_partition(ids: Sequence[str], seed: int, heldout_frac: float,
                    max_train: Optional[int]) -> tuple[list[str], list[str]]:
    """(train, heldout), each in the input order."""
    if not 0.0 <= heldout_frac < 1.0:
        raise ValueError(f"heldout_frac must be in [0, 1): {heldout_frac}")
    ranked = sorted(ids, key=lambda i: _split_rank(seed, i))
    n_held = int(round(heldout_frac * len(ranked)))
    held = set(ranked[:n_held])
    train_ranked = ranked[n_held:]
    if max_train is not None:
        train_ranked = train_ranked[:max_train]
    train = set(train_ranked)
    return [i for i in ids if i in train], [i for i in ids if i in held]


def _rel(p: str | Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(registry.project_root().resolve()))
    except ValueError:
        return str(p)


def make_splits(name: str, source: Source, split_seed: int = 0, heldout_frac: float = 0.15,
                max_train: int | None = None, *, write: bool = True,
                check_content: Optional[bool] = None,
                official_pool: Optional[Sequence[DatasetSample]] = None,
                overwrite: bool = False) -> dict[str, list[str]]:
    """Build {"train","heldout","test"} id lists and (by default) write the split file.

    check_content: None = hash image bytes only if every image file exists; True = require
    it; False = skip. `official_pool` overrides la.data.official.load_official (tests).
    The file name encodes only (name, source, seed): an existing file built with another
    heldout_frac / max_train is not replaced unless `overwrite=True` (for a capped view
    without touching the committed split, pass `write=False`).
    """
    out_path = splits_path(name, source, split_seed)
    if write and not overwrite and out_path.exists():
        old = read_splits_file(name, source, split_seed)
        if (old.get("heldout_frac"), old.get("max_train")) != (heldout_frac, max_train):
            raise FileExistsError(
                f"{out_path} was built with heldout_frac={old.get('heldout_frac')}, "
                f"max_train={old.get('max_train')}; refusing to replace it with "
                f"heldout_frac={heldout_frac}, max_train={max_train} (pass overwrite=True, "
                f"or write=False for an in-memory view)")
    info = registry.get_info(name)
    rows = read_rex_jsonl(info.jsonl)
    rex_ids = [r["image_path"] for r in rows]
    dev_file = registry.subset_file(name, "dev")
    dev_ids, _ = read_subset_file(dev_file)
    mini_ids: list[str] = []
    try:
        mini_ids = read_subset_file(registry.subset_file(name, "mini"))[0]
    except FileNotFoundError:
        pass
    if not set(dev_ids) <= set(rex_ids):
        raise ValueError(f"{name}: dev subset has ids missing from {info.jsonl}")

    inputs: dict[str, object] = {"jsonl": os.path.relpath(info.jsonl, registry.data_dir()),
                                 "jsonl_sha256": file_sha256(info.jsonl),
                                 "dev_subset_file": _rel(dev_file),
                                 "dev_subset_sha256": file_sha256(str(dev_file))}
    pool_paths: dict[str, str] = {}
    if source == "rex_internal":
        dev_set = set(dev_ids)
        rest = [i for i in rex_ids if i not in dev_set]
        train, held = _hash_partition(rest, split_seed, heldout_frac, max_train)
        id_source = {"train": "rex", "heldout": "rex", "test": "rex"}
        dropped = 0
    elif source == "official_train":
        from la.data import official
        pool = list(official_pool) if official_pool is not None else official.load_official(name)
        leak = official.eval_overlap_keys(name, rex_ids)
        kept = [s for s in pool if official.official_key(s.sample_id) not in leak]
        dropped = len(pool) - len(kept)
        if dropped:
            log.warning("%s: dropped %d official train images that are in the Rex eval set",
                        name, dropped)
        if check_content is not False and all(os.path.exists(s.image_path) for s in kept):
            n_kept = len(kept)
            kept = drop_content_dups(kept)
            inputs["dropped_content_dups"] = n_kept - len(kept)
            if n_kept != len(kept):
                log.warning("%s: dropped %d official train images with the bytes of another one",
                            name, n_kept - len(kept))
        pool_paths = {s.sample_id: s.image_path for s in kept}
        train, held = _hash_partition([s.sample_id for s in kept], split_seed, heldout_frac,
                                      max_train)
        id_source = {"train": "official", "heldout": "official", "test": "rex"}
        inputs["official_pool_size"] = len(pool)
    else:
        raise ValueError(f"unknown source {source!r}")

    splits = {"train": train, "heldout": held, "test": list(dev_ids)}
    assert_disjoint(splits)
    assert_disjoint({"train": train, "heldout": held}, also=[dev_ids, mini_ids])

    def path_of(i: str) -> str:
        return pool_paths.get(i) or os.path.join(info.root, i)

    all_paths = {k: [path_of(i) for i in v] for k, v in splits.items()}
    present = all(os.path.exists(p) for ps in all_paths.values() for p in ps)
    if check_content is None:
        check_content = present
    if check_content:
        if not present:
            raise FileNotFoundError(f"{name}: content check needs every image on disk")
        assert_content_disjoint(all_paths)

    if write:
        doc = {"schema": SPLITS_SCHEMA, "dataset": name, "source": source,
               "split_seed": split_seed, "heldout_frac": heldout_frac, "max_train": max_train,
               "inputs": inputs, "id_source": id_source, "dropped_eval_overlap": dropped,
               "content_checked": bool(check_content),
               "counts": {k: len(v) for k, v in splits.items()}, "splits": splits}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, out_path)
    return splits


def read_splits_file(name: str, source: str, split_seed: int = 0) -> dict:
    p = splits_path(name, source, split_seed)
    with open(p, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    if doc.get("schema") != SPLITS_SCHEMA:
        raise ValueError(f"{p}: schema {doc.get('schema')!r} != {SPLITS_SCHEMA!r}")
    return doc


class StaleSplitError(ValueError):
    """The committed split file no longer matches the current JSONL or dev/mini subsets."""


def validate_splits_doc(name: str, doc: dict) -> None:
    """Check a split doc against the current inputs; raise StaleSplitError on a mismatch.

    Compares the recorded sha256 of the Rex JSONL and of the dev subset file with the
    current files, then re-checks that test == current dev and that train/heldout are
    disjoint from the current dev and mini subsets.
    """
    p = splits_path(name, doc.get("source", "?"), doc.get("split_seed", 0))
    inputs = doc.get("inputs") or {}
    info = registry.get_info(name)
    cur_jsonl = file_sha256(info.jsonl)
    dev_file = registry.subset_file(name, "dev")
    cur_dev = file_sha256(str(dev_file))
    problems = []
    if inputs.get("jsonl_sha256") != cur_jsonl:
        problems.append(f"JSONL sha256 {inputs.get('jsonl_sha256')} != current {cur_jsonl}")
    if inputs.get("dev_subset_sha256") != cur_dev:
        problems.append(f"dev subset sha256 {inputs.get('dev_subset_sha256')} != current "
                        f"{dev_file.name} {cur_dev}")
    dev_ids = read_subset_file(dev_file)[0]
    mini_ids: list[str] = []
    try:
        mini_ids = read_subset_file(registry.subset_file(name, "mini"))[0]
    except FileNotFoundError:
        pass
    sp = doc["splits"]
    if list(sp["test"]) != list(dev_ids):
        problems.append("test split != current dev subset")
    try:
        assert_disjoint(sp, also=[dev_ids, mini_ids], exempt=("test",))
    except ValueError as e:
        problems.append(str(e))
    if problems:
        raise StaleSplitError(f"{p} is stale ({'; '.join(problems)}); rebuild it with "
                              f"scripts/build_subsets.py --skip-subsets --splits "
                              f"{doc.get('source')} --overwrite-splits")


def split_ids(name: str, source: str, split: str, split_seed: int = 0
              ) -> tuple[list[str], str]:
    """(ids, id_source) from the committed split file, after validate_splits_doc. For
    rex_internal with no file yet, the split is recomputed in memory (same deterministic
    rule) with a warning."""
    if split not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {SPLIT_NAMES}: {split!r}")
    if splits_path(name, source, split_seed).exists():
        doc = read_splits_file(name, source, split_seed)
        validate_splits_doc(name, doc)
        return list(doc["splits"][split]), doc["id_source"][split]
    if source != "rex_internal":
        raise FileNotFoundError(f"{splits_path(name, source, split_seed)} missing; build it "
                                f"with scripts/build_subsets.py --splits {source}")
    log.warning("%s: no split file, recomputing rex_internal s%d in memory", name, split_seed)
    sp = make_splits(name, "rex_internal", split_seed, write=False, check_content=False)
    return sp[split], "rex"


def verify_splits_file(name: str, source: str = "rex_internal", split_seed: int = 0, *,
                       check_content: bool = True) -> dict[str, int]:
    """Full check of a committed split file: inputs current (validate_splits_doc), ids equal
    to a fresh make_splits with the recorded parameters (rex_internal only; the official
    pool may be absent), and, if `check_content`, image bytes disjoint across the committed
    splits. Returns the committed counts."""
    doc = read_splits_file(name, source, split_seed)
    validate_splits_doc(name, doc)
    sp = {k: list(v) for k, v in doc["splits"].items()}
    if source == "rex_internal":
        fresh = make_splits(name, source, split_seed, doc["heldout_frac"], doc["max_train"],
                            write=False, check_content=False)
        if fresh != sp:
            raise StaleSplitError(f"{splits_path(name, source, split_seed)} differs from the "
                                  f"split rule recomputed on the current inputs")
    if check_content:
        root = registry.get_info(name).root
        pool_paths: dict[str, str] = {}
        if any(v != "rex" for v in doc["id_source"].values()):
            from la.data import official
            pool_paths = {s.sample_id: s.image_path for s in official.load_official(name)}
        paths = {k: [pool_paths.get(i) or os.path.join(root, i) for i in v]
                 for k, v in sp.items()}
        missing = [p for ps in paths.values() for p in ps if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"{name}: content check needs every image on disk; "
                                    f"{len(missing)} missing, e.g. {missing[:3]}")
        assert_content_disjoint(paths)
    return {k: len(v) for k, v in sp.items()}


def load_split(name: str, source: str, split: str, split_seed: int = 0
               ) -> list[DatasetSample]:
    """Samples of one split, in split-file order, with DatasetSample.split = `split`."""
    import dataclasses
    ids, id_source = split_ids(name, source, split, split_seed)
    if id_source == "rex":
        rows = {r["image_path"]: r for r in read_rex_jsonl(registry.get_info(name).jsonl)}
        return registry.samples_for_rows(name, [rows[i] for i in ids], split=split)
    from la.data import official
    pool = {s.sample_id: s for s in official.load_official(name)}
    missing = [i for i in ids if i not in pool]
    if missing:
        raise KeyError(f"{name}/{source}/{split}: {len(missing)} ids missing from the "
                       f"official pool, e.g. {missing[:3]}")
    return [dataclasses.replace(pool[i], split=split) for i in ids]
