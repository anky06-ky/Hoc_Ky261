#!/usr/bin/env python
"""Extract teacher-forced box-block hidden states for the C3 coordinate head (GPU, frozen model).

    python scripts/c3_extract.py --datasets SROIE HierText DocLayNet COCO --per-dataset 1500 \
        --split train --out "$SHARED/cache/c3/train_v1"
    python scripts/c3_extract.py <same args> --resume        # continue after a crash or kill
    python scripts/c3_extract.py --split heldout --per-dataset 200 --ntp-window 8 --out ...
                                                             # + NTP vs MTP coordinate logits
    python scripts/c3_extract.py <train args> --visual-states --out "$SHARED/cache/c3/train_v2"
                                                             # + image-token states (C3 v2 head)

For each official train sample (eval images dropped by file stem / page hash), builds the
NTP + MTP training sequence with EVERY block kept, runs the frozen backbone once under the
training mask, and stores for each box block the final-norm hidden states of the four
coordinate rows. Train vs heldout is a hash of (--split-seed, sample_id) and never depends
on --seed, so a train and a heldout extraction are disjoint whatever --seed each one uses.
Shards: <out>/shard_XXXXX.pt with
  h [N, 4, D] fp16 · bins [N, 4] int16 · cont [N, 4] fp32 (unrounded, bin units) ·
  k [N] int32 (emission index) · group [N] int32 (index of the <ref> unit before the box) ·
  sample [N] int32 (index into `samples`) · stock_correct (stock argmax slot hits) ·
  samples [{dataset, sample_id, cont, group: per box of the sample, in emission order}]
  With --ntp-window R > 0, also (la.heads.streams.STREAM_KEYS), for s in mtp / ntp:
  s_argmax [N, 4] int16 · s_win [N, 4, 2R+1] fp16 (coordinate log-probs centred on the MTP
  argmax) · s_gt_lp [N, 4] fp32 · s_coord_mass [N, 4] fp16. The NTP rows are the x0 rows that
  predict the box's coordinates (BoxBlock.ntp_row), from the same forward. Readers that do
  not know these keys ignore them.
  With --visual-states, also <out>/vis_XXXXX.pt next to each shard (la.heads.visual): the
  final-norm hidden states of the image tokens of each of the shard's samples, fp16, row-major
  over the merged token grid (optionally --vis-pool P x P averaged), with offsets, grids and
  the sample keys; the shard's meta.json entry gains vis_file / n_vis_tokens. The vis file is
  written before its shard, so a shard on disk always has its vis file. Off by default: the
  shards and the existing readers are unchanged.
and <out>/meta.json (format la.heads.features.SHARD_FORMAT): args, counts, the shard list,
provenance (git commit + dirty flag, host, dtype, patches) and peak VRAM. It is written at
start, after every shard ("complete": false) and at the end ("complete": true).
A non-empty --out is refused unless --overwrite (delete the old shards and meta.json first)
or --resume (keep the complete shards, skip their samples, continue the numbering; the
content args must match). A CUDA OOM on one sample frees the cache, waits 30 s and retries
once, then skips the sample (counts[dataset]["oom"]).
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import random
import re
import socket
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

EVAL_DIRS = {"SROIE": "sroie", "HierText": "hiertext", "DocLayNet": "doclaynet", "COCO": "coco"}
SHARD_RE = re.compile(r"^shard_(\d{5})\.pt$")
VIS_RE = re.compile(r"^vis_(\d{5})\.pt$")
# Args that decide what the shards hold: --resume refuses to continue under other values.
CONTENT_ARGS = ("datasets", "per_dataset", "split", "heldout_frac", "split_seed", "seed", "order",
                "max_seq_len", "ntp_window", "visual_states", "vis_pool")
# Value of a content arg in a meta.json written before the arg existed.
CONTENT_DEFAULTS = {"ntp_window": 0, "visual_states": False, "vis_pool": 1}
OOM_WAIT_S = 30.0


def eval_stems(data_dir: str, name: str) -> set[str]:
    """File stems of every eval image of `name` (Rex names DocLayNet pages by their sha256),
    plus the official keys of known pixel duplicates of eval images."""
    from la.data.official import pixel_dup_keys
    root = os.path.join(data_dir, name, EVAL_DIRS[name])
    out: set[str] = set()
    for _, _, files in os.walk(root):
        out.update(os.path.splitext(f)[0] for f in files)
    return out | pixel_dup_keys(name)


def split_file_ids(name: str) -> Optional[set[str]]:
    """train + heldout ids of the committed official_train split file (eval leaks and
    byte-identical copies already dropped), or None when the file is missing. Restricting
    the pool to them keeps duplicate DocLayNet pages out of both sides of our own split."""
    from la.data.splits import read_splits_file
    try:
        doc = read_splits_file(name, "official_train", 0)
    except FileNotFoundError:
        print(f"WARNING: no official_train split file for {name}; duplicate images are not "
              f"dropped (scripts/build_subsets.py --splits official_train)", file=sys.stderr)
        return None
    return set(doc["splits"]["train"]) | set(doc["splits"]["heldout"])


def in_heldout(sample_id: str, split_seed: int, frac: float) -> bool:
    """Fixed hash split keyed by --split-seed only, so --seed can vary per extraction."""
    h = hashlib.sha256(f"c3:{split_seed}:{sample_id}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64 < frac


def shard_name(index: int) -> str:
    return f"shard_{index:05d}.pt"


def _is_temp(name: str) -> bool:
    return name.endswith(".pt.tmp") or name.startswith(".meta.json.tmp")


def prepare_out(out: str, overwrite: bool, resume: bool) -> None:
    """Refuse a non-empty --out unless --overwrite (our shards and meta.json are deleted) or
    --resume (they are kept). Half-written temp files go in both cases."""
    if overwrite and resume:
        raise SystemExit("--overwrite and --resume exclude each other")
    os.makedirs(out, exist_ok=True)
    names = os.listdir(out)
    if names and not (overwrite or resume):
        raise SystemExit(f"{out} is not empty; pass --resume to continue that extraction or "
                         f"--overwrite to replace it")
    for n in names:
        if _is_temp(n) or (overwrite and (SHARD_RE.match(n) or VIS_RE.match(n) or n == "meta.json")):
            os.remove(os.path.join(out, n))


def write_shard(out: str, index: int, shard: dict) -> dict:
    """Atomic write (tmp + rename) of shard_{index:05d}.pt; returns its meta.json entry."""
    import torch
    name = shard_name(index)
    tmp = os.path.join(out, name + ".tmp")
    torch.save(shard, tmp)
    os.replace(tmp, os.path.join(out, name))
    return {"file": name, "n_records": int(shard["k"].shape[0]), "n_samples": len(shard["samples"])}


@dataclass
class ResumeState:
    """What an earlier run of the same extraction already wrote to --out."""
    meta: Optional[dict] = None                              # its meta.json
    shards: list[dict] = field(default_factory=list)         # meta entries of its shards
    done: set[tuple[str, str]] = field(default_factory=set)  # (dataset, sample_id) stored
    used: dict[str, int] = field(default_factory=dict)       # samples per dataset
    boxes: dict[str, int] = field(default_factory=dict)      # box records per dataset
    n_records: int = 0
    correct: int = 0


def read_resume_state(out: str, args: dict) -> ResumeState:
    """The shards in `out` (every shard_*.pt is complete: written via tmp + rename) and the
    samples they hold. Requires the earlier meta.json, its format and the same CONTENT_ARGS.
    Shards are memory-mapped: only `samples`, `k` and the hit count are read, not h."""
    import torch
    from la.heads.features import SHARD_FORMAT
    st = ResumeState()
    meta_p = os.path.join(out, "meta.json")
    names = sorted(n for n in os.listdir(out) if SHARD_RE.match(n))
    if not os.path.exists(meta_p):
        if names:
            raise SystemExit(f"{out} has {len(names)} shards but no meta.json, so they cannot be "
                             f"checked against these args; use --overwrite")
        return st
    with open(meta_p, encoding="utf-8") as f:
        old = json.load(f)
    if old.get("format") != SHARD_FORMAT:
        raise SystemExit(f"{meta_p}: format {old.get('format')!r} != {SHARD_FORMAT!r}; use --overwrite")
    old_args = old.get("args") or {}
    def get(a: dict, k: str) -> Any:
        return a.get(k, CONTENT_DEFAULTS.get(k))
    diff = {k: (get(old_args, k), get(args, k)) for k in CONTENT_ARGS if get(old_args, k) != get(args, k)}
    if diff:
        raise SystemExit(f"--resume with other args than {meta_p} (old, new): {diff}")
    nums = [int(SHARD_RE.match(n).group(1)) for n in names]  # type: ignore[union-attr]
    if nums != list(range(len(names))):
        raise SystemExit(f"{out}: shard numbers are not 0..{len(names) - 1}: {names}")
    if len(names) < int(old.get("n_shards") or 0):
        raise SystemExit(f"{out}: meta.json lists {old['n_shards']} shards, {len(names)} on disk")
    st.meta = old
    with_vis = bool(get(args, "visual_states"))
    for n in names:
        sh = torch.load(os.path.join(out, n), map_location="cpu", mmap=True)
        rec = int(sh["k"].shape[0])
        entry = {"file": n, "n_records": rec, "n_samples": len(sh["samples"])}
        if with_vis:
            from la.heads.visual import check_vis, vis_name
            vn = vis_name(int(SHARD_RE.match(n).group(1)))  # type: ignore[union-attr]
            vp = os.path.join(out, vn)
            if not os.path.exists(vp):
                raise SystemExit(f"{out}: {n} has no {vn}; use --overwrite")
            vis = torch.load(vp, map_location="cpu", mmap=True)
            check_vis(vis, sh["samples"], vp)
            entry.update({"vis_file": vn, "n_vis_tokens": int(vis["vis"].shape[0])})
        st.shards.append(entry)
        st.n_records += rec
        st.correct += int(sh["stock_correct"])
        for smp in sh["samples"]:
            key = (smp["dataset"], smp["sample_id"])
            if key in st.done:
                raise SystemExit(f"{out}: {key} is in two shards")
            st.done.add(key)
            st.used[key[0]] = st.used.get(key[0], 0) + 1
            st.boxes[key[0]] = st.boxes.get(key[0], 0) + len(smp["cont"])
    return st


def run_with_oom_retry(fn: Callable[[], Any], is_oom: Callable[[BaseException], bool],
                       cleanup: Callable[[], None], wait_s: float = OOM_WAIT_S, what: str = "",
                       sleep: Callable[[float], None] = time.sleep) -> Optional[Any]:
    """fn(); after a CUDA OOM: cleanup() (empty_cache), wait `wait_s` (other GPU tenants may
    shrink) and retry once. None when the retry runs out of memory too; any other error
    propagates. fn must not return None."""
    for attempt in range(2):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - only OOM is handled
            if not is_oom(exc):
                raise
        # Outside the except block: the failed attempt's frames and tensors are released.
        cleanup()
        if attempt == 0:
            print(f"[c3_extract] CUDA OOM on {what}; retry in {wait_s:.0f} s", flush=True)
            sleep(wait_s)
    print(f"[c3_extract] CUDA OOM again on {what}; skipped", flush=True)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", default=["SROIE", "HierText", "DocLayNet", "COCO"])
    ap.add_argument("--per-dataset", type=int, default=1500, help="max samples per dataset")
    ap.add_argument("--split", choices=["train", "heldout"], default="train")
    ap.add_argument("--heldout-frac", type=float, default=0.1)
    ap.add_argument("--split-seed", type=int, default=0,
                    help="hash key of the train/heldout split; use the same value for both splits")
    ap.add_argument("--seed", type=int, default=0, help="sample order and per-sample rng (not the split)")
    ap.add_argument("--order", default="original", help="box order policy (la.train.order)")
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--shard-size", type=int, default=20000, help="box records per shard")
    ap.add_argument("--ntp-window", type=int, default=0,
                    help="R > 0: also store NTP and MTP coordinate argmax, GT log-prob and a 2R+1 "
                         "log-prob window around the MTP argmax (la.heads.streams); 0 = off")
    ap.add_argument("--visual-states", action="store_true",
                    help="also store the image tokens' final-norm hidden states per sample in "
                         "vis_XXXXX.pt next to each shard (la.heads.visual; C3 v2 head)")
    ap.add_argument("--vis-pool", type=int, default=1,
                    help="with --visual-states: average-pool P x P merged tokens (1 = keep all)")
    ap.add_argument("--max-consec-oom", type=int, default=5,
                    help="after this many consecutive OOM-skipped samples, save and exit 3 "
                         "(retryable; --resume re-tries the skipped samples)")
    ap.add_argument("--out", required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true",
                      help="continue the interrupted extraction in --out (same content args)")
    mode.add_argument("--overwrite", action="store_true",
                      help="delete the shards and meta.json already in --out")
    args = ap.parse_args()
    if args.ntp_window < 0:
        ap.error("--ntp-window must be >= 0")
    if args.vis_pool < 1 or (args.vis_pool != 1 and not args.visual_states):
        ap.error("--vis-pool must be >= 1 and needs --visual-states")

    prepare_out(args.out, args.overwrite, args.resume)
    st = read_resume_state(args.out, vars(args)) if args.resume else ResumeState()
    if st.meta is not None and st.meta.get("complete"):
        print(f"[c3_extract] {args.out} is already complete ({st.n_records} boxes); nothing to do")
        return 0

    import torch
    from la.data.official import load_official, official_key
    from la.data.registry import data_dir
    from la.heads.features import SHARD_FORMAT, sample_boxes
    from la.heads.streams import STREAM_KEYS, stream_records
    from la.heads.visual import gather_visual, pack_vis, write_vis
    from la.model import load_model
    from la.runner import gpu
    from la.runner.rundir import git_info, now_iso, software_info, write_json_atomic
    from la.train.dataset import ItemBuilder, stable_seed
    from la.train.forward import vision_embeds
    from la.train.mask import install_training_mask
    from la.turing import TuringPatches
    from la import tokens as T

    patches = TuringPatches(vit_sdpa=True, slice_lm_head=False, share_rope=True)
    prov = {"hostname": socket.gethostname(), **git_info(), "software": software_info()}
    t0 = time.time()
    if st.meta is None:
        meta: dict[str, Any] = {"format": SHARD_FORMAT, "complete": False, "args": vars(args),
                                "started": now_iso(), **prov, "dtype": "float16",
                                "patches": patches.to_json(), "hidden_size": None, "resumes": [],
                                "ntp_window": args.ntp_window}
        if args.visual_states:
            meta.update({"visual_states": True, "vis_pool": args.vis_pool})
    else:
        # The first run's args and provenance stay on top; each resume is appended.
        meta = dict(st.meta)
        meta["resumes"] = list(meta.get("resumes") or []) + [{"time": now_iso(), "args": vars(args), **prov}]
        if any(meta.get(k) != prov[k] for k in ("hostname", "git_commit", "git_dirty")):
            meta["provenance_mixed"] = True
            print(f"WARNING: resuming {args.out} from another host or code version; the shards mix "
                  f"them (meta.json 'resumes')", file=sys.stderr)
    prev_s = float(meta.get("seconds") or 0.0)
    peak = {k: float(meta.get(k) or 0.0) for k in ("max_memory_allocated_mb", "max_memory_reserved_mb")}
    counts = {name: {"pool": None, "used": st.used.get(name, 0), "resumed": st.used.get(name, 0),
                     "dropped_long": 0, "no_box": 0, "nonfinite": 0, "oom": 0,
                     "boxes": st.boxes.get(name, 0)} for name in args.datasets}
    shards: list[dict] = list(st.shards)
    n_shard, n_rec, correct = len(shards), st.n_records, st.correct
    n_vis_tok = sum(int(s.get("n_vis_tokens", 0)) for s in shards)
    meta_path = os.path.join(args.out, "meta.json")

    def save_meta(complete: bool) -> None:
        if torch.cuda.is_available():
            peak["max_memory_allocated_mb"] = max(peak["max_memory_allocated_mb"],
                                                  round(torch.cuda.max_memory_allocated() / 2**20, 1))
            peak["max_memory_reserved_mb"] = max(peak["max_memory_reserved_mb"],
                                                 round(torch.cuda.max_memory_reserved() / 2**20, 1))
        meta.update({"complete": complete, "counts": counts, "n_records": n_rec, "n_shards": n_shard,
                     "shards": shards, "stock_slot_acc": correct / max(1, 4 * n_rec),
                     "seconds": round(prev_s + time.time() - t0, 1), "updated": now_iso(), **peak})
        if args.visual_states:
            meta["n_vis_tokens"] = n_vis_tok
        write_json_atomic(meta_path, meta)

    save_meta(complete=False)                    # claims --out before the slow model load
    handle = load_model(os.environ["LA_MODEL_DIR"], "float16", patches=patches)
    install_training_mask(handle)
    handle.model.eval()
    lm = handle.model.language_model
    if float(getattr(lm.config, "attention_dropout", 0.0)) != 0.0:
        raise RuntimeError("attention_dropout must be 0: lm runs in train mode for the mask path")
    lm.train()                                   # training mask path; no dropout in this model
    builder = ItemBuilder(handle, short_side={"COCO": 840}, max_seq_len=args.max_seq_len, max_blocks=-1)
    w_coord = lm.lm_head.weight[T.COORD_START:T.COORD_END + 1]
    meta["hidden_size"] = int(w_coord.shape[1])

    buf: dict[str, list] = {"h": [], "bins": [], "cont": [], "k": [], "group": [], "sample": []}
    if args.ntp_window > 0:
        buf.update({k: [] for k in STREAM_KEYS})
    samples_meta: list[dict] = []
    vis_buf: list[dict] = []                     # --visual-states: one gather_visual() per sample
    buf_correct = 0

    def flush() -> None:
        nonlocal n_shard, buf_correct
        if not buf["h"]:
            return
        shard: dict[str, Any] = {k: torch.cat(v) for k, v in buf.items()}
        shard["samples"] = list(samples_meta)
        shard["stock_correct"] = buf_correct
        vis_entry: dict = {}
        if args.visual_states:                   # vis file first: a shard on disk has its vis file
            keys = [(m["dataset"], m["sample_id"]) for m in samples_meta]
            vis_entry = write_vis(args.out, n_shard, pack_vis(vis_buf, keys, args.vis_pool))
        shards.append({**write_shard(args.out, n_shard, shard), **vis_entry})
        n_shard += 1
        for v in buf.values():
            v.clear()
        samples_meta.clear()
        vis_buf.clear()
        buf_correct = 0
        save_meta(complete=False)

    def forward(item, sb) -> tuple[Any, Any, int, dict, Optional[dict]]:
        """h [n, 4, D] fp16 and bins [n, 4] int16 on the CPU, the stock slot hits, (with
        --ntp-window) the NTP/MTP stream records and (with --visual-states) the image-token
        states. Every GPU tensor of the forward is local, so an OOM releases them when the
        frame goes."""
        dev = item.prepared.pixel_values.device
        with torch.no_grad():
            vit = vision_embeds(handle, item.prepared.pixel_values, item.prepared.image_grid_hws)
            ids = torch.tensor([item.seq.input_ids], dtype=torch.long, device=dev)
            pos = torch.tensor([item.seq.position_ids], dtype=torch.long, device=dev)
            emb = lm.model.embed_tokens(ids)
            emb = emb.masked_scatter((ids == T.IMG_CONTEXT).unsqueeze(-1), vit.to(emb.dtype))
            hid = lm.model(inputs_embeds=emb, position_ids=pos, use_cache=False,
                           return_dict=True).last_hidden_state[0]
            rows = torch.tensor([b.row for b in sb.blocks], device=dev)
            h = hid[rows.unsqueeze(1) + torch.arange(4, device=dev)]          # [n, 4, D]
            bins = torch.tensor([b.bins for b in sb.blocks], device=dev)
            hit = int(((h @ w_coord.t()).argmax(-1) == bins).sum())
            extra: dict = {}
            if args.ntp_window > 0:
                ntp_rows = torch.tensor([b.ntp_row for b in sb.blocks], device=dev)
                if bool((ntp_rows + 3 >= item.seq.x0_len).any()):
                    raise RuntimeError("NTP row outside x0")
                extra = stream_records(hid, w_coord, rows, ntp_rows, bins, args.ntp_window,
                                       w_full=lm.lm_head.weight)
            vis = None
            if args.visual_states:
                vis = gather_visual(hid, ids[0], T.IMG_CONTEXT, item.prepared.image_grid_hws,
                                    args.vis_pool)
        return h.to(torch.float16).cpu(), bins.to(torch.int16).cpu(), hit, extra, vis

    def extract(name: str, s) -> tuple[str, Any]:
        """("ok", (sb, h, bins, hit)) or (reason, None); rebuilt from scratch on a retry."""
        rng = random.Random(stable_seed("c3", args.seed, name, s.sample_id))
        item = builder.build(s, args.order, rng)
        if item is None:
            return "dropped_long", None
        ans = item.seq.input_ids[len(item.prepared.input_ids[0]):item.seq.x0_len]
        sb = sample_boxes(s, item.seq, ans)
        if not sb.blocks:
            return "no_box", None
        h, bins, hit, extra, vis = forward(item, sb)
        if not bool(torch.isfinite(h).all()):   # fp16 overflow: would poison the head's loss
            return "nonfinite", None
        if vis is not None and not bool(torch.isfinite(vis["vis"]).all()):
            return "nonfinite", None
        return "ok", (sb, h, bins, hit, extra, vis)

    consec_oom = 0
    for name in args.datasets:
        leaks = eval_stems(data_dir(), name)
        allowed = split_file_ids(name)
        pool = [s for s in load_official(name)
                if official_key(s.sample_id) not in leaks
                and (allowed is None or s.sample_id in allowed)
                and in_heldout(s.sample_id, args.split_seed, args.heldout_frac) == (args.split == "heldout")]
        pool.sort(key=lambda s: hashlib.sha256(f"{args.seed}:{s.sample_id}".encode()).hexdigest())
        c = counts[name]
        c["pool"] = len(pool)
        for s in pool:
            if c["used"] >= args.per_dataset:
                break
            if (name, s.sample_id) in st.done:
                continue
            res = run_with_oom_retry(functools.partial(extract, name, s), gpu.is_oom, gpu.empty_cache,
                                     what=f"{name}/{s.sample_id}")
            if res is None:
                c["oom"] += 1
                consec_oom += 1
                if consec_oom >= args.max_consec_oom:
                    # the GPU is contended: stop instead of skipping (and losing) samples one by
                    # one; exit 3 = retryable, --resume re-tries the skipped ones
                    flush()
                    save_meta(complete=False)
                    print(f"[c3_extract] {consec_oom} consecutive OOMs at {name}; exit 3 (resume later)",
                          flush=True)
                    return 3
                continue
            consec_oom = 0
            status, payload = res
            if status != "ok":
                c[status] += 1
                continue
            sb, h, bins, hit, extra, vis = payload
            si = len(samples_meta)
            samples_meta.append({"dataset": name, "sample_id": s.sample_id, "cont": sb.cont,
                                 "group": sb.groups})
            n = len(sb.blocks)
            buf["h"].append(h)
            buf["bins"].append(bins)
            buf["cont"].append(torch.tensor(sb.cont, dtype=torch.float32))
            buf["k"].append(torch.tensor([b.k for b in sb.blocks], dtype=torch.int32))
            buf["group"].append(torch.tensor(sb.groups, dtype=torch.int32))
            buf["sample"].append(torch.full((n,), si, dtype=torch.int32))
            for key, v in extra.items():
                buf[key].append(v)
            if vis is not None:
                vis_buf.append(vis)
                n_vis_tok += int(vis["vis"].shape[0])
            buf_correct += hit
            correct += hit
            c["used"] += 1
            c["boxes"] += n
            n_rec += n
            if sum(len(x) for x in buf["k"]) >= args.shard_size:
                flush()
            if c["used"] % 100 == 0:
                print(f"[c3_extract {time.strftime('%H:%M:%S')}] {name} {c['used']}/{min(len(pool), args.per_dataset)} "
                      f"samples, {n_rec} boxes, stock slot acc {correct / max(1, 4 * n_rec):.3f}", flush=True)
        print(f"[c3_extract] {name}: {c}", flush=True)
    flush()
    save_meta(complete=True)
    print(json.dumps({k: v for k, v in meta.items() if k != "shards"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
