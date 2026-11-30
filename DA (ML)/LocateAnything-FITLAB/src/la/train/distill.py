"""C2: self-distillation from the model's own AR (slow) mode into its parallel (MTP) stream.

Two pieces, both opt-in through `train.distill` (default: off, P4 behaviour unchanged):

1. Sequence-level KD (main variant). `scripts/c2_pseudolabel.py` decodes training images
   with the stock decoder in `slow` mode (labels are never read) and stores the answer ids
   in a jsonl (`la.c2_pseudo/1`). Training then builds the usual NTP + MTP layout
   (`la.train.targets.build_sequence`) on the pseudo-label answer instead of the GT answer,
   so `L_ntp + w * L_mtp` is cross-entropy on AR samples, i.e. sequence-level distillation
   of the AR stream into the MTP stream (Kim & Rush, 2016). A fraction of samples can keep
   GT targets (`mix_gt_frac`) and some datasets (COCO replay) always use GT.
   The pseudo answer keeps the model's own emission order; `train.box_order` only applies
   to GT targets.

2. Token-level conditional KL (ablation, `kl_weight > 0`): in the same forward, every MTP
   row that predicts answer token t is paired with the x0 (NTP) row that predicts the same
   token, and KL(stopgrad(p_NTP) || p_MTP) is added. See `kl_ntp_to_mtp` for why this
   variant may encourage "Frankenboxes".

The GT control (`source: gt` + `restrict_to_pseudo`) trains GT targets on exactly the images
the pseudo arm trains on, so C2's effect is "pseudo arm minus control", not in-domain LoRA.
Training refuses a pseudo-label file that is incomplete (no matching `<path>.done` marker from
the labelling script), covers too few training images, or changed since the run started.

torch is imported lazily: the config, the pseudo-label store and the pairing logic load and
are tested without it.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence

from la import tokens as T
from la.train.targets import IGNORE, split_units

PSEUDO_SCHEMA = "la.c2_pseudo/1"
DONE_SCHEMA = "la.c2_pseudo_done/1"            # <pseudo_path>.done, see write_done_marker
UNIT_KINDS = ("ref", "box", "point", "none", "end")
ERROR_REASONS = ("error", "error_oom")         # invalid_reason of a failed generation (an attempt)
MAX_ATTEMPTS = 2                               # failed attempts before a generation counts as done
RUN_PSEUDO_FILE = os.path.join("train", "distill_pseudo.json")   # pins the file of a run


# --- config -----------------------------------------------------------------------------------

@dataclass
class DistillCfg:
    """`train.distill` of a training config. The defaults reproduce plain P4 training."""
    source: Literal["gt", "pseudo", "mix"] = "gt"
    pseudo_path: Optional[str] = None           # jsonl written by scripts/c2_pseudolabel.py
    mix_gt_frac: float = 0.0                    # source=mix: P(GT target) per sample and epoch
    gt_datasets: tuple[str, ...] = ("COCO",)    # always GT targets (replay against forgetting)
    pick: Literal["random", "greedy", "first"] = "random"   # which pseudo answer when several
    missing: Literal["drop", "gt"] = "drop"     # sample without a valid pseudo label (for `pick`)
    restrict_to_pseudo: bool = False            # drop samples outside gt_datasets without a valid
                                                # pseudo label, whatever the target (GT control)
    allow_partial: bool = False                 # train without a matching <pseudo_path>.done
    min_coverage: float = 0.95                  # train keys outside gt_datasets with a valid label
    kl_weight: float = 0.0                      # > 0 adds the token-level KL ablation term
    kl_tau: float = 1.0
    kl_kinds: tuple[str, ...] = ("box", "ref")  # block kinds whose rows get the KL term
    kl_chunk: int = 256
    kl_coords_only: bool = False                # C3b ablation: KL only on rows whose target is a coordinate


def distill_enabled(d: DistillCfg) -> bool:
    """True when training differs from plain P4 (pseudo targets, KL term, C2 image set)."""
    return d.source != "gt" or d.kl_weight > 0 or d.restrict_to_pseudo


def uses_pseudo_file(d: DistillCfg) -> bool:
    return d.source != "gt" or d.restrict_to_pseudo


def validate_distill(d: DistillCfg) -> None:
    if d.source in ("pseudo", "mix") and not d.pseudo_path:
        raise ValueError(f"train.distill.source={d.source} needs train.distill.pseudo_path")
    if d.restrict_to_pseudo and not d.pseudo_path:
        raise ValueError("train.distill.restrict_to_pseudo needs train.distill.pseudo_path")
    if d.restrict_to_pseudo and d.missing == "gt":
        raise ValueError("train.distill: restrict_to_pseudo drops samples without a pseudo label, "
                         "so missing: gt would never apply")
    if not 0.0 <= d.min_coverage <= 1.0:
        raise ValueError("train.distill.min_coverage must be in [0, 1]")
    if not 0.0 <= d.mix_gt_frac <= 1.0:
        raise ValueError("train.distill.mix_gt_frac must be in [0, 1]")
    if d.source != "mix" and d.mix_gt_frac != 0.0:
        raise ValueError("train.distill.mix_gt_frac is only used with source: mix")
    if d.kl_weight < 0 or not d.kl_tau > 0 or d.kl_chunk < 1:
        raise ValueError("train.distill: kl_weight >= 0, kl_tau > 0, kl_chunk >= 1")
    bad = [k for k in d.kl_kinds if k not in UNIT_KINDS]
    if bad:
        raise ValueError(f"train.distill.kl_kinds: unknown kinds {bad} (allowed {UNIT_KINDS})")
    if d.kl_weight > 0 and not d.kl_kinds:
        raise ValueError("train.distill.kl_kinds must not be empty when kl_weight > 0")


# --- pseudo-label records -------------------------------------------------------------------------

def clean_answer_ids(ids: Sequence[int]) -> tuple[Optional[list[int]], Optional[str]]:
    """Generated ids -> training answer ids, or (None, reason).

    Cuts after the first <|im_end|> (inclusive). Invalid: no <|im_end|> (hit max_new_tokens),
    an empty answer, block-only tokens (<null>, <text_mask>) or a malformed <box>.
    """
    ids = [int(t) for t in ids]
    if T.IM_END not in ids:
        return None, "no_im_end"
    ids = ids[:ids.index(T.IM_END) + 1]
    if len(ids) < 2:
        return None, "empty"
    if any(t in (T.NULL, T.TEXT_MASK, T.IMG_CONTEXT) for t in ids):
        return None, "block_token"
    try:
        split_units(ids)
    except ValueError:
        return None, "malformed"
    return ids, None


def make_record(dataset: str, sample_id: str, tag: str, new_token_ids: Sequence[int], text: str,
                **meta: Any) -> dict:
    """One jsonl row. `tag` is "greedy" or "s<seed>"; `meta` holds decode settings and timing."""
    ids, reason = clean_answer_ids(new_token_ids)
    return {"schema": PSEUDO_SCHEMA, "dataset": dataset, "sample_id": sample_id, "tag": tag,
            "valid": ids is not None, "invalid_reason": reason,
            "answer_ids": ids if ids is not None else [int(t) for t in new_token_ids],
            "answer_text": text, "n_tokens": len(new_token_ids), **meta}


def make_error_record(dataset: str, sample_id: str, tag: str, reason: str, error: str, attempt: int,
                      **meta: Any) -> dict:
    """A failed generation ("error" or "error_oom"). It is kept as an attempt, so a sample that
    fails every time (unreadable image, an OOM that comes back) stops being retried after
    MAX_ATTEMPTS and the labelling run can finish (see generation_state)."""
    if reason not in ERROR_REASONS:
        raise ValueError(f"reason {reason!r} not in {ERROR_REASONS}")
    return {"schema": PSEUDO_SCHEMA, "dataset": dataset, "sample_id": sample_id, "tag": tag,
            "valid": False, "invalid_reason": reason, "attempt": int(attempt), "error": error[:500],
            "answer_ids": [], "answer_text": "", "n_tokens": 0, **meta}


def append_record(path: str, rec: Mapping[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _load_rows(path: str) -> tuple[list[dict], str]:
    """(rows, sha256 of the bytes they were parsed from): one read, so both describe one state."""
    with open(path, "rb") as f:
        data = f.read()
    out: list[dict] = []
    for raw in data.split(b"\n"):                   # not splitlines(): answer text may hold U+2028
        line = raw.decode("utf-8", errors="replace")
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and row.get("schema") == PSEUDO_SCHEMA:
            out.append(row)
    return out, hashlib.sha256(data).hexdigest()


def read_records(path: str) -> list[dict]:
    """All rows; a torn (unparsable) line, e.g. from a crash mid-write, is skipped."""
    if not os.path.exists(path):
        return []
    return _load_rows(path)[0]


def repair_jsonl(path: str) -> int:
    """Drop a torn last line in place before appending (resume). Returns lines dropped."""
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    keep, dropped = [], 0
    for line in lines:
        try:
            json.loads(line)
            keep.append(line if line.endswith("\n") else line + "\n")
        except json.JSONDecodeError:
            dropped += 1 if line.strip() else 0
    if dropped or (lines and not lines[-1].endswith("\n")):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(keep)
        os.replace(tmp, path)
    return dropped


def generation_state(rows: Iterable[Mapping[str, Any]], max_attempts: int = MAX_ATTEMPTS
                     ) -> tuple[set[tuple[str, str, str]], Counter]:
    """(done, failures) over (dataset, sample_id, tag).

    Done: a result row (valid or not: a retry would repeat it), or `max_attempts` failed
    attempts (error rows), after which the generation counts as invalid. failures[key] is
    the number of error rows, so the next attempt is number failures[key] + 1.
    """
    results: set[tuple[str, str, str]] = set()
    fails: Counter = Counter()
    for r in rows:
        key = (r["dataset"], r["sample_id"], r["tag"])
        if r.get("invalid_reason") in ERROR_REASONS:
            fails[key] += 1
        else:
            results.add(key)
    return results | {k for k, n in fails.items() if n >= max_attempts}, fails


def done_keys(path: str, max_attempts: int = MAX_ATTEMPTS) -> set[tuple[str, str, str]]:
    """(dataset, sample_id, tag) that need no more generation (see generation_state)."""
    return generation_state(read_records(path), max_attempts)[0]


# --- completion marker ----------------------------------------------------------------------------

def done_marker_path(path: str) -> str:
    return path + ".done"


def clear_done_marker(path: str) -> bool:
    """Remove <path>.done before the file changes (a labelling run with work left)."""
    try:
        os.remove(done_marker_path(path))
        return True
    except FileNotFoundError:
        return False


def write_done_marker(path: str, max_attempts: int = MAX_ATTEMPTS, **info: Any) -> dict:
    """Write <path>.done for the file as it is now: row count, valid rows, images with a valid
    label, generations given up after `max_attempts` failures, sha256, plus `info` (args).

    scripts/c2_pseudolabel.py writes it only when nothing is left to do; training requires it
    to match the file (check_done_marker), so a stopped or still-running labelling job is
    never trained on by accident.
    """
    rows, sha = _load_rows(path)
    _, fails = generation_state(rows, max_attempts)
    results = {(r["dataset"], r["sample_id"], r["tag"]) for r in rows
               if r.get("invalid_reason") not in ERROR_REASONS}
    gave_up = sorted(k for k, n in fails.items() if n >= max_attempts and k not in results)
    marker = {"schema": DONE_SCHEMA, "path": path, "sha256": sha, "rows": len(rows),
              "valid": sum(1 for r in rows if r.get("valid")), "images_valid": len(PseudoStore(rows)),
              "gave_up": len(gave_up), "gave_up_keys": ["/".join(k) for k in gave_up[:100]],
              "max_attempts": max_attempts, **info}
    tmp = done_marker_path(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(marker, f, indent=1, ensure_ascii=False, default=str)
    os.replace(tmp, done_marker_path(path))
    return marker


def check_done_marker(path: str, sha256: str, rows: int) -> Optional[str]:
    """None if <path>.done describes this file content (sha256, row count), else why not."""
    mp = done_marker_path(path)
    if not os.path.exists(mp):
        return f"no completion marker {mp}: scripts/c2_pseudolabel.py has not finished"
    try:
        with open(mp, encoding="utf-8") as f:
            m = json.load(f)
    except (OSError, ValueError) as e:
        return f"unreadable completion marker {mp}: {e}"
    if not isinstance(m, dict) or m.get("schema") != DONE_SCHEMA:
        return f"{mp} is not a {DONE_SCHEMA} marker"
    if m.get("sha256") != sha256 or m.get("rows") != rows:
        return (f"{path} changed after its completion marker was written (marker: {m.get('rows')} "
                f"rows, sha256 {str(m.get('sha256'))[:12]}; file: {rows} rows, sha256 {sha256[:12]})")
    return None


class PseudoStore:
    """Valid pseudo answers by (dataset, sample_id)."""

    def __init__(self, records: Iterable[Mapping[str, Any]]) -> None:
        self.by_key: dict[tuple[str, str], list[dict]] = {}
        self.stats: Counter = Counter()
        self.path: Optional[str] = None
        self.sha256: Optional[str] = None            # of the file `load` parsed
        for r in records:
            self.stats["rows"] += 1
            if not r.get("valid"):
                self.stats[f"invalid_{r.get('invalid_reason')}"] += 1
                continue
            ids, reason = clean_answer_ids(r["answer_ids"])     # re-check: file may be edited
            if ids is None:
                self.stats[f"invalid_{reason}"] += 1
                continue
            self.stats["valid"] += 1
            self.by_key.setdefault((r["dataset"], r["sample_id"]), []).append({**r, "answer_ids": ids})
        for v in self.by_key.values():
            v.sort(key=lambda r: (r["tag"] != "greedy", r["tag"]))     # greedy first, then s0, s1..

    @classmethod
    def load(cls, path: str) -> "PseudoStore":
        if not os.path.exists(path):
            raise FileNotFoundError(f"pseudo-label file {path} not found; run scripts/c2_pseudolabel.py")
        rows, sha = _load_rows(path)
        store = cls(rows)
        store.path, store.sha256 = path, sha
        return store

    def __contains__(self, key: tuple[str, str]) -> bool:
        return key in self.by_key

    def __len__(self) -> int:
        return len(self.by_key)

    def has(self, key: tuple[str, str], pick: str) -> bool:
        """Whether `choose(key, pick)` finds an answer (pick greedy needs the greedy one)."""
        recs = self.by_key.get(key)
        return bool(recs) and (pick != "greedy" or any(r["tag"] == "greedy" for r in recs))

    def choose(self, key: tuple[str, str], pick: str, rng: random.Random) -> Optional[dict]:
        recs = self.by_key.get(key)
        if not recs:
            return None
        if pick == "first":
            return recs[0]
        if pick == "greedy":
            g = [r for r in recs if r["tag"] == "greedy"]
            return g[0] if g else None
        return recs[rng.randrange(len(recs))]


def choose_target(d: DistillCfg, dataset: str, has_pseudo: bool, rng: random.Random) -> Optional[str]:
    """"gt", "pseudo" or None (drop) for one sample in one epoch. Draws from `rng` only for mix.

    `has_pseudo`: the store has an answer for `d.pick` (PseudoStore.has), not just any answer.
    """
    if dataset in d.gt_datasets:
        return "gt"
    if d.restrict_to_pseudo and not has_pseudo:
        return None
    if d.source == "gt":
        return "gt"
    want = "pseudo"
    if d.source == "mix" and rng.random() < d.mix_gt_frac:
        want = "gt"
    if want == "pseudo" and not has_pseudo:
        return "gt" if d.missing == "gt" else None
    return want


class DistillItemBuilder:
    """Wraps an ItemBuilder: GT targets go through it, pseudo targets reuse its settings.

    `counts` holds one entry per build call: gt, pseudo or dropped_no_pseudo (length drops
    are not counted here; the training loop counts every None as n_dropped_long).
    """

    def __init__(self, base: Any, d: DistillCfg, store: PseudoStore) -> None:
        self.base, self.d, self.store = base, d, store
        self.counts: Counter = Counter()

    def __getattr__(self, name: str) -> Any:            # max_seq_len, end_style, ...
        if name in ("base", "d", "store", "counts"):
            raise AttributeError(name)
        return getattr(self.base, name)

    def build(self, sample: Any, policy: str, rng: random.Random) -> Any:
        key = (sample.dataset, sample.sample_id)
        sub = random.Random(rng.getrandbits(64))         # decision RNG, independent of the rest
        which = choose_target(self.d, sample.dataset, self.store.has(key, self.d.pick), sub)
        rec = self.store.choose(key, self.d.pick, sub) if which == "pseudo" else None
        if which == "pseudo" and rec is None:            # no answer after all: follow `missing`
            which = "gt" if self.d.missing == "gt" else None
        self.counts[which or "dropped_no_pseudo"] += 1
        if which is None:
            return None
        if which == "gt":
            return self.base.build(sample, policy, rng)
        return self.build_from_answer(sample, rec["answer_ids"], rec.get("answer_text", ""), rng)

    def take_counts(self) -> dict:
        """Counts since the previous call (the training loop logs them per epoch)."""
        out = dict(sorted(self.counts.items()))
        self.counts.clear()
        return out

    def build_from_answer(self, sample: Any, answer_ids: Sequence[int], text: str,
                          rng: random.Random) -> Any:
        """Same as ItemBuilder.build, with given answer ids instead of the GT answer."""
        from la.data.images import load_image
        from la.model import prepare
        from la.prompts import build_prompt
        from la.train.dataset import BuiltItem
        from la.train.targets import build_sequence
        b = self.base
        ans = list(answer_ids)
        units = split_units(ans)
        image = load_image(sample)
        prompt = build_prompt(sample.task, sample.categories, style=b.prompt_style)
        prep = prepare(b.handle, image, prompt, short_side=b.short_side.get(sample.dataset))
        seq = build_sequence(prep.input_ids[0].tolist(), ans, units, b.max_blocks, rng,
                             end_style=b.end_style)
        if len(seq.input_ids) > b.max_seq_len:
            return None
        return BuiltItem(sample=sample, seq=seq, answer_text=text, prepared=prep)


def pseudo_coverage(d: DistillCfg, store: PseudoStore, train_pool: Iterable[tuple[str, str]]) -> dict:
    """Share of the training keys outside `gt_datasets` that have an answer for `d.pick`.

    Missing ones are dropped (or get GT), while gt_datasets (COCO replay) always train, so low
    coverage silently shifts the trained mix; wrap_builder refuses below `min_coverage`.
    """
    n: Counter = Counter()
    hit: Counter = Counter()
    for ds, sid in train_pool:
        if ds in d.gt_datasets:
            continue
        n[ds] += 1
        hit[ds] += int(store.has((ds, sid), d.pick))
    tot, cov = sum(n.values()), sum(hit.values())
    return {"coverage": cov / tot if tot else 1.0, "n_keys": tot, "n_covered": cov,
            "by_dataset": {ds: {"n": n[ds], "covered": hit[ds], "coverage": round(hit[ds] / n[ds], 4)}
                           for ds in sorted(n)}}


def record_pseudo_provenance(run_dir: str, prov: Mapping[str, Any]) -> None:
    """Pin the pseudo-label file of a run (sha256, row count, coverage).

    The first call writes run_dir/train/distill_pseudo.json; a later seed or a resume that
    finds another file raises, because it would train on other labels. meta.json gets the
    same record on every call (write_meta rebuilds meta.json on resume).
    """
    from la.runner.rundir import read_json, update_meta, write_json_atomic
    p = os.path.join(run_dir, RUN_PSEUDO_FILE)
    if os.path.exists(p):
        old = read_json(p)
        if old.get("sha256") != prov["sha256"]:
            raise ValueError(f"pseudo-label file changed since this run started: {p} pins "
                             f"sha256 {str(old.get('sha256'))[:12]} ({old.get('rows')} rows), "
                             f"{prov['path']} now has {prov['sha256'][:12]} ({prov['rows']} rows); "
                             f"start a new run")
    else:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        write_json_atomic(p, dict(prov))
    update_meta(run_dir, distill_pseudo=dict(prov))


def wrap_builder(d: DistillCfg, base: Any, log: Any = None,
                 train_pool: Optional[Sequence[tuple[str, str]]] = None,
                 run_dir: Optional[str] = None) -> Any:
    """The training-set builder: `base` itself unless the config uses the pseudo-label file.

    Then it refuses to train when the file has no matching <pseudo_path>.done marker (unless
    allow_partial), when less than `min_coverage` of the `train_pool` keys outside
    gt_datasets have a label (coverage is logged per dataset), or, with `run_dir`, when the
    file differs from the one an earlier seed or a resumed run used (record_pseudo_provenance).
    """
    if not uses_pseudo_file(d):
        return base
    say = log if log is not None else (lambda msg: None)
    path = os.path.expandvars(d.pseudo_path or "")
    store = PseudoStore.load(path)
    rows = store.stats["rows"]
    problem = check_done_marker(path, store.sha256 or "", rows)
    prov: dict[str, Any] = {"path": path, "sha256": store.sha256, "rows": rows,
                            "valid_rows": store.stats["valid"], "images_valid": len(store),
                            "marker": problem or "ok", "allow_partial": d.allow_partial,
                            "pick": d.pick, "min_coverage": d.min_coverage, "stats": dict(store.stats)}
    say(f"distill: {path}: {rows} rows, {len(store)} images with valid labels ({dict(store.stats)}), "
        f"sha256 {str(store.sha256)[:12]}, marker {prov['marker']}; source {d.source}, "
        f"restrict_to_pseudo {d.restrict_to_pseudo}, mix_gt_frac {d.mix_gt_frac}, "
        f"gt_datasets {list(d.gt_datasets)}")
    cov = pseudo_coverage(d, store, train_pool) if train_pool is not None else None
    if cov is not None:
        prov.update(coverage=round(cov["coverage"], 4), n_keys=cov["n_keys"], n_covered=cov["n_covered"],
                    coverage_by_dataset=cov["by_dataset"])
        per_ds = ", ".join(f"{ds} {v['coverage']:.3f} ({v['covered']}/{v['n']})"
                           for ds, v in cov["by_dataset"].items())
        say(f"distill: pseudo-label coverage {cov['coverage']:.3f} ({cov['n_covered']}/{cov['n_keys']} "
            f"train keys outside {list(d.gt_datasets)}, pick {d.pick}): {per_ds}")
    else:
        say("distill: coverage not checked (no train pool given)")
    if len(store) == 0:
        raise ValueError(f"no valid pseudo labels in {d.pseudo_path}")
    if problem and not d.allow_partial:
        raise ValueError(f"{problem}. Run it to the end (it writes the marker when nothing is left "
                         f"to do) or set train.distill.allow_partial: true")
    if cov is not None and cov["coverage"] < d.min_coverage:
        raise ValueError(f"pseudo-label coverage {cov['coverage']:.3f} < train.distill.min_coverage "
                         f"{d.min_coverage} ({cov['n_covered']}/{cov['n_keys']} train keys outside "
                         f"{list(d.gt_datasets)} have a valid {d.pick} label in {path})")
    if run_dir is not None:
        record_pseudo_provenance(run_dir, prov)
    return DistillItemBuilder(base, d, store)


# --- token-level KL (ablation) ----------------------------------------------------------------

def ntp_mtp_pairs(position_ids: Sequence[int], targets: Sequence[int], x0_len: int,
                  block_starts: Sequence[int], block_kinds: Sequence[str],
                  kinds: Iterable[str], block_size: int = T.BLOCK_SIZE) -> tuple[list[int], list[int]]:
    """(x0_rows, mtp_rows): rows of the two streams that predict the same answer token.

    Block b starts at sequence index s with anchor position a = position_ids[s]; its row
    s + j predicts x0[a + 1 + j], and so does the x0 row a + j (NTP targets are x0[i + 1]).
    <null> padding rows (past the unit end, or an all-<null> end block) have no NTP partner
    and are skipped. Only blocks whose kind is in `kinds` contribute.
    """
    kinds = set(kinds)
    x0_rows: list[int] = []
    mtp_rows: list[int] = []
    for s, kind in zip(block_starts, block_kinds):
        if kind not in kinds:
            continue
        a = int(position_ids[s])
        for j in range(block_size):
            r = s + j
            t = int(targets[r])
            if t in (T.NULL, IGNORE):
                continue
            x = a + j
            if not 0 <= x <= x0_len - 2 or int(targets[x]) != t:
                raise ValueError(f"block at {s} row {j}: x0 row {x} does not predict token {t}")
            x0_rows.append(x)
            mtp_rows.append(r)
    return x0_rows, mtp_rows


def _chunk_kl(h_s: Any, h_t: Any, weight: Any, tau: float) -> Any:
    import torch
    import torch.nn.functional as F
    with torch.no_grad():                                   # teacher: NTP stream, stop-grad
        lt = F.log_softmax(F.linear(h_t.to(weight.dtype), weight).float() / tau, dim=-1)
    ls = F.log_softmax(F.linear(h_s.to(weight.dtype), weight).float() / tau, dim=-1)
    return (lt.exp() * (lt - ls)).sum(-1) * (tau * tau)


def kl_ntp_to_mtp(hidden: Any, lm_head_weight: Any, x0_rows: Any, mtp_rows: Any,
                  chunk: int = 256, tau: float = 1.0, use_checkpoint: bool = True) -> Any:
    """Per-pair KL(stopgrad(p_NTP) || p_MTP), fp32, shape [N], computed `chunk` pairs at a time.

    hidden: [L, D] final hidden states of one sequence; lm_head_weight: [V, D] (frozen);
    x0_rows / mtp_rows: index tensors or lists of equal length (see `ntp_mtp_pairs`). The
    teacher side is detached and both logit sets are recomputed in backward (checkpoint),
    so at most one [chunk, V] fp32 block per stream is alive at a time. Gradients flow only
    into the MTP rows of `hidden`. Multiplied by tau**2 as in Hinton et al.

    Caveat, why this is only an ablation: the NTP row for token a+1+j is conditioned on the
    TRUE prefix x0[..a+j], while the MTP row j of the block sees only x0[..a] and must
    predict a+1+j without the in-block tokens before it. Matching per-slot conditionals
    p_NTP(x_k | x_<k) with an MTP head that is then sampled independently per slot teaches
    it the conditional of each coordinate given the right earlier coordinates; when the
    true marginal over objects is multi-modal (several plausible next boxes), each slot can
    pick a different mode and the decoded block mixes coordinates of different objects
    (a "Frankenbox"). Sequence-level KD on whole AR samples (the main C2 variant) does not
    have this problem as strongly because every target block is one coherent object.
    """
    import torch
    from torch.utils.checkpoint import checkpoint
    xr = torch.as_tensor(x0_rows, dtype=torch.long, device=hidden.device)
    mr = torch.as_tensor(mtp_rows, dtype=torch.long, device=hidden.device)
    if xr.shape != mr.shape:
        raise ValueError("x0_rows and mtp_rows must have the same length")
    if mr.numel() == 0:
        return hidden.new_zeros(0, dtype=torch.float32)
    w = lm_head_weight.detach()
    h_t_all = hidden.detach()[xr]
    h_s_all = hidden[mr]
    outs = []
    for s in range(0, mr.numel(), chunk):
        h_s, h_t = h_s_all[s:s + chunk], h_t_all[s:s + chunk]
        if use_checkpoint and torch.is_grad_enabled() and h_s.requires_grad:
            outs.append(checkpoint(_chunk_kl, h_s, h_t, w, tau, use_reentrant=False))
        else:
            outs.append(_chunk_kl(h_s, h_t, w, tau))
    return torch.cat(outs)


@dataclass
class _KlInfo:
    kl: float = math.nan
    n_kl: int = 0


def distill_step_forward(handle: Any, peft_lm: Any, batch: dict, ce_chunk: int = 512,
                         mtp_weight: float = 1.0, kl_weight: float = 0.0, kl_tau: float = 1.0,
                         kl_kinds: Sequence[str] = ("box", "ref"), kl_chunk: int = 256,
                         kl_coords_only: bool = False) -> Any:
    """`la.train.forward.train_step_forward` + `kl_weight * mean KL(p_NTP || p_MTP)`.

    Returns a LossOut with two extra attributes: `kl` (float, nan without pairs) and `n_kl`.
    kl_coords_only keeps only the pairs whose target token is a coordinate (the C3b
    "plain distillation" ablation: coordinate-only, high-weight KL(NTP || MTP)).
    The LM forward is the same as train_step_forward's (kept in sync by hand).
    """
    from la.train.forward import chunked_ce, reduce_losses, vision_embeds
    lm = peft_lm.base_model.model
    if not lm.model.training:
        raise RuntimeError("language model must be in train mode (training mask path)")
    ids = batch["input_ids"]
    vit = batch.get("vit_embeds")
    if vit is None:
        vit = vision_embeds(handle, batch["pixel_values"], batch["image_grid_hws"])
    emb = lm.model.embed_tokens(ids)
    sel = ids == T.IMG_CONTEXT
    if int(sel.sum()) != vit.shape[0]:
        raise ValueError(f"{int(sel.sum())} <IMG_CONTEXT> tokens but {vit.shape[0]} visual embeddings")
    emb = emb.masked_scatter(sel.unsqueeze(-1), vit.to(emb.dtype))
    out = lm.model(inputs_embeds=emb, position_ids=batch["position_ids"], use_cache=False,
                   return_dict=True)
    h = out.last_hidden_state[0]
    tgt = batch["targets"][0]
    rows = (tgt != IGNORE).nonzero().squeeze(1)
    row_loss = chunked_ce(h[rows], lm.lm_head.weight, tgt[rows], chunk=ce_chunk)
    res = reduce_losses(row_loss, rows, int(batch["x0_len"]), mtp_weight=mtp_weight,
                        block_starts=batch.get("block_starts"), block_kinds=batch.get("block_kinds"))
    info = _KlInfo()
    if kl_weight > 0:
        xr, mr = ntp_mtp_pairs(batch["position_ids"][0].tolist(), tgt.tolist(), int(batch["x0_len"]),
                               batch.get("block_starts") or [], batch.get("block_kinds") or [], kl_kinds)
        if kl_coords_only:
            tl = tgt.tolist()
            keep = [i for i, r in enumerate(mr) if T.is_coord(int(tl[r]))]
            xr, mr = [xr[i] for i in keep], [mr[i] for i in keep]
        if mr:
            kl = kl_ntp_to_mtp(h, lm.lm_head.weight, xr, mr, chunk=kl_chunk, tau=kl_tau).mean()
            res.loss = res.loss + kl_weight * kl
            info = _KlInfo(float(kl.detach()), len(mr))
    res.kl, res.n_kl = info.kl, info.n_kl                   # type: ignore[attr-defined]
    return res


def counts_line(builder: Any) -> Optional[str]:
    c = getattr(builder, "counts", None)
    if not isinstance(c, Counter) or not c:
        return None
    return " ".join(f"{k}={v}" for k, v in sorted(c.items()))


__all__ = ["DistillCfg", "DistillItemBuilder", "PseudoStore", "PSEUDO_SCHEMA", "DONE_SCHEMA",
           "ERROR_REASONS", "MAX_ATTEMPTS", "append_record", "check_done_marker", "choose_target",
           "clean_answer_ids", "clear_done_marker", "distill_enabled", "distill_step_forward",
           "done_keys", "done_marker_path", "generation_state", "kl_ntp_to_mtp", "make_error_record",
           "make_record", "ntp_mtp_pairs", "pseudo_coverage", "read_records",
           "record_pseudo_provenance", "repair_jsonl", "uses_pseudo_file", "validate_distill",
           "wrap_builder", "write_done_marker", "counts_line"]
