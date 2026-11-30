"""The eval runner (SPEC §6.6): preds.jsonl with resume, scoring, metrics.json, CLI.

`evaluate()` is the in-process API (owner F calls it during held-out evaluation). It takes
an already loaded ModelHandle; the model stack (A), metrics (B), data (C) and decoders (E)
are imported lazily, so this module imports without torch. The `_...` keyword arguments of
`evaluate` exist only for tests (fake handle, fake decoder, no torch).
"""
from __future__ import annotations

import argparse
import functools
import gc
import json
import math
import os
import signal
import sys
import threading
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from la.config import (EvalConfig, RunSpec, VariantCfg, default_iou_thrs, dump_yaml,
                       expand_runs, load_config, resolved_dict, variants_by_name)
from la.runner import gpu
from la.runner.rundir import (PROJECT_ROOT, create_run_dir, file_sha256, read_json,
                              run_id_of, update_meta, write_json_atomic, write_meta,
                              write_status, now_iso)
from la.runner.seeding import derive_seed
from la.schemas import (METRICS_SCHEMA, PRED_SCHEMA, DatasetSample, PredRecord, Timing,
                        append_pred, dump_jsonl_line, read_preds)

MAX_CONSECUTIVE_ERRORS = 5
MAX_CONSECUTIVE_NO_VRAM = 2       # samples in a row that timed out waiting for VRAM
NO_VRAM = "NO_VRAM"
STATUS_EVERY_S = 30.0
EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_ABORTED, EXIT_INTERRUPTED = 0, 1, 2, 3, 130

_STOP = threading.Event()


class EvalInterrupted(Exception):
    """SIGTERM/SIGINT received; the current line was finished and written."""


class EvalAborted(Exception):
    """Too many consecutive non-OOM errors, or the GPU stayed full for too long."""


def request_stop(*_: Any) -> None:
    _STOP.set()


def _key(sample: DatasetSample, run: RunSpec, adapter: Optional[str]) -> tuple:
    """Same tuple as PredRecord.key()."""
    return (sample.dataset, sample.sample_id, run.mode, run.variant, run.seed, run.greedy,
            run.pass_idx, adapter)


def _error_text(exc: BaseException, limit: int = 2000) -> str:
    """First line "Type: message", then the tail of the traceback, at most `limit` chars."""
    head = f"{type(exc).__name__}: {exc}".strip()[:limit]
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    room = limit - len(head) - 1
    return head if room <= 0 else head + "\n" + tb[-room:]


def repair_jsonl(path: Path) -> int:
    """Cut a truncated last line (crash mid-write) so later appends stay valid JSONL.

    Returns the number of bytes removed. The removed fragment is kept in <path>.partial.
    """
    if not path.exists():
        return 0
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return 0
    cut = data.rfind(b"\n") + 1
    frag = data[cut:]
    try:
        json.loads(frag.decode("utf-8"))
        with open(path, "ab") as fh:   # complete record without the newline: keep it
            fh.write(b"\n")
        return 0
    except (ValueError, UnicodeDecodeError):
        pass
    with open(path.with_name(path.name + ".partial"), "ab") as fh:
        fh.write(frag + b"\n")
    with open(path, "r+b") as fh:
        fh.truncate(cut)
    return len(frag)


def _retryable(error: Optional[str], retry_errors: bool) -> bool:
    """NO_VRAM lines are always rerun on resume (they never reached the model); other
    errored lines only with retry_errors."""
    return bool(error) and (retry_errors or error == NO_VRAM)


def _load_done(path: Path, resume: bool, retry_errors: bool) -> set[tuple]:
    if not path.exists():
        return set()
    if not resume:
        raise FileExistsError(f"{path} exists and resume=False; use a fresh run dir")
    repair_jsonl(path)
    recs = read_preds(str(path))
    if any(_retryable(r.error, retry_errors) for r in recs):
        keep = [r for r in recs if not _retryable(r.error, retry_errors)]
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            for r in keep:
                fh.write(dump_jsonl_line(r) + "\n")
        tmp.replace(path)
        recs = keep
    return {r.key() for r in recs}


# --- default (real) dependencies, imported lazily -----------------------------------------

def _default_prompt(sample: DatasetSample, style: str) -> str:
    from la.prompts import build_prompt
    return build_prompt(sample.task, sample.categories, style=style)


def _default_load_image(sample: DatasetSample, in_token_limit: Optional[int] = None):
    from la.data.images import IN_TOKEN_LIMIT, load_image
    img = load_image(sample, in_token_limit=in_token_limit or IN_TOKEN_LIMIT)
    if tuple(img.size) != (sample.width, sample.height):
        sample.meta["clipped"] = True
    return img


def _default_prepare(handle, image, prompt: str, short_side: Optional[int]):
    from la.model import prepare
    return prepare(handle, image, prompt, short_side=short_side)


def _default_parse(text: str, width: int, height: int):
    from la.parse import parse_answer
    return parse_answer(text, width, height)


def _default_build_decoder(variant: VariantCfg, handle):
    try:
        from la.decoding import build_decoder
    except ImportError:
        if variant.loop == "stock" and variant.penalty is None and variant.verify is None:
            from la.model import StockDecoder
            return StockDecoder()
        raise
    return build_decoder(variant, handle)


def score_run_dir(run_dir: str, samples: Sequence[DatasetSample],
                  thrs: Sequence[float] | None = None,
                  _score_fn: Callable | None = None) -> dict:
    """Score preds.jsonl of a run dir against `samples` and write metrics.json."""
    thrs = list(thrs) if thrs is not None else list(default_iou_thrs())
    smap = {(s.dataset, s.sample_id): s for s in samples}
    path = Path(run_dir) / "preds.jsonl"
    records = [r for r in read_preds(str(path)) if (r.dataset, r.sample_id) in smap] \
        if path.exists() else []
    if _score_fn is None:
        from la.metrics.score import build_metrics   # same function as scripts/score.py
        metrics = build_metrics(run_id_of(run_dir), smap, records, thrs)
    else:
        groups, summary = _score_fn(smap, records, thrs)
        metrics = {"schema": METRICS_SCHEMA, "run_id": run_id_of(run_dir), "iou_thrs": thrs,
                   "groups": groups, "summary": summary}
    write_json_atomic(Path(run_dir) / "metrics.json", metrics)
    return metrics


# --- the runner ---------------------------------------------------------------------------

class _Runner:
    def __init__(self, handle, run_dir: str, adapter: Optional[str], prompt_style: str,
                 short_side: Mapping[str, int], min_free_vram_gb: float,
                 wait_free_vram_max_min: float, save_history: bool,
                 progress_cb: Optional[Callable[[int, int], None]],
                 hooks: dict[str, Callable]) -> None:
        self.handle = handle
        self.run_dir = Path(run_dir)
        self.preds = self.run_dir / "preds.jsonl"
        self.run_id = run_id_of(run_dir)
        self.adapter = adapter
        self.prompt_style = prompt_style
        self.short_side = dict(short_side)
        self.min_free_vram_gb = min_free_vram_gb
        self.wait_max_min = wait_free_vram_max_min
        self.save_history = save_history
        self.progress_cb = progress_cb
        self.h = hooks
        self.on_gpu = str(getattr(handle, "device", "cuda")).startswith("cuda")
        self.done: set[tuple] = set()
        self.total = 0
        self.n_done = 0
        self.n_new = 0
        self.consecutive_errors = 0
        self.consecutive_no_vram = 0
        self.history_checked = False
        self.t_start = time.monotonic()
        self.t_status = 0.0

    # status / progress
    def _status(self, current: Optional[dict], force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.t_status < STATUS_EVERY_S:
            return
        self.t_status = now
        eta = None
        if self.n_new > 0:
            eta = (now - self.t_start) / self.n_new * (self.total - self.n_done)
        write_status(str(self.run_dir), self.n_done, self.total, eta, current)

    def _written(self, rec: PredRecord) -> None:
        append_pred(str(self.preds), rec)
        self.done.add(rec.key())
        self.n_done += 1
        self.n_new += 1
        if self.progress_cb is not None:
            self.progress_cb(self.n_done, self.total)

    def _error_record(self, sample: DatasetSample, run: RunSpec, error: str, prompt: str = "",
                      inputs: Any = None) -> PredRecord:
        return PredRecord(
            schema=PRED_SCHEMA, run_id=self.run_id, dataset=sample.dataset,
            sample_id=sample.sample_id, mode=run.mode, variant=run.variant, seed=run.seed,
            greedy=run.greedy, pass_idx=run.pass_idx, rng_seed=self._rng(sample, run),
            image_wh=(sample.width, sample.height),
            model_input_wh=tuple(getattr(inputs, "model_input_wh", (0, 0))),
            n_visual_tokens=int(getattr(inputs, "n_visual_tokens", 0)),
            prompt_len=int(getattr(inputs, "prompt_len", 0)), prompt=prompt, raw_answer="",
            terminated="error", items=[], parse={"n_malformed": 0, "n_unlabeled": 0,
                                                 "n_refs": 0, "has_im_end": False},
            timing=None, vram=None, decode_stats=None, error=error, adapter=self.adapter)

    @staticmethod
    def _rng(sample: DatasetSample, run: RunSpec) -> Optional[int]:
        if run.greedy or run.seed is None:
            return None
        return derive_seed(run.seed, run.pass_idx, sample.dataset, sample.sample_id)

    def _check_stop(self) -> None:
        if _STOP.is_set():
            raise EvalInterrupted()

    def _count_error(self, exc: BaseException) -> None:
        """Count a non-OOM error; raises EvalAborted after MAX_CONSECUTIVE_ERRORS in a row."""
        self.consecutive_errors += 1
        if self.consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
            raise EvalAborted(f"{self.consecutive_errors} consecutive errors; last: "
                              f"{type(exc).__name__}: {exc}") from exc

    @staticmethod
    def _release_after_oom() -> None:
        """Called after the except block, once the traceback (and the failed generate's
        frames with their activations) is gone, so the cache can really be returned."""
        gc.collect()
        gpu.empty_cache()

    def _fail_all(self, sample: DatasetSample, runs: Sequence[RunSpec], error: str,
                  prompt: str = "", inputs: Any = None) -> None:
        for run in runs:
            self._written(self._error_record(sample, run, error, prompt, inputs))

    # one sample, several runs of the same variant
    def process(self, decoder, sample: DatasetSample, runs: Sequence[RunSpec]) -> None:
        self._check_stop()
        self._status({"dataset": sample.dataset, "sample_id": sample.sample_id,
                      "run": runs[0].to_json()})
        free_before = -1.0
        if self.on_gpu:
            ok = gpu.wait_for_free_vram(self.min_free_vram_gb, self.wait_max_min,
                                        free_fn=self.h["free_vram"], should_stop=_STOP.is_set)
            self._check_stop()
            if not ok:
                self._fail_all(sample, runs, NO_VRAM)
                self.consecutive_no_vram += 1
                if self.consecutive_no_vram >= MAX_CONSECUTIVE_NO_VRAM:
                    raise EvalAborted(f"{NO_VRAM}: {self.consecutive_no_vram} samples in a row "
                                      f"found < {self.min_free_vram_gb} GB free after waiting "
                                      f"{self.wait_max_min} min; resume later")
                return
            self.consecutive_no_vram = 0
            fb = gpu.free_vram_mb(include_own=False)
            free_before = -1.0 if fb is None else fb

        prompt = ""
        failed = oom = False
        t0 = time.perf_counter()
        try:
            prompt = self.h["prompt"](sample, self.prompt_style)
            image = self.h["load_image"](sample)
            inputs = self.h["prepare"](self.handle, image, prompt,
                                       self.short_side.get(sample.dataset))
            del image
        except Exception as exc:  # noqa: BLE001 - recorded per line, the run continues
            failed, oom = True, gpu.is_oom(exc)
            self._fail_all(sample, runs, ("OOM: " if oom else "") + _error_text(exc), prompt)
            if not oom:
                self._count_error(exc)
        if failed:
            if oom:
                self._release_after_oom()
            return
        t_ready = time.perf_counter() - t0   # image load + preprocess

        for run in runs:
            self._check_stop()
            rng = self._rng(sample, run)
            failed = oom = False
            try:
                if self.on_gpu:
                    gpu.reset_peak()
                t1 = time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    raw = decoder.generate(self.handle, inputs, run.gen, rng)
                self._report_warnings(caught, sample, run)
                parse = self.h["parse"](raw.text, sample.width, sample.height)
                t_e2e = t_ready + (time.perf_counter() - t1)
                vram = gpu.peak_vram(free_before) if self.on_gpu else None
                rec = PredRecord(
                    schema=PRED_SCHEMA, run_id=self.run_id, dataset=sample.dataset,
                    sample_id=sample.sample_id, mode=run.mode, variant=run.variant,
                    seed=run.seed, greedy=run.greedy, pass_idx=run.pass_idx, rng_seed=rng,
                    image_wh=(sample.width, sample.height),
                    model_input_wh=tuple(inputs.model_input_wh),
                    n_visual_tokens=int(inputs.n_visual_tokens),
                    prompt_len=int(inputs.prompt_len), prompt=prompt, raw_answer=raw.text,
                    terminated=raw.terminated, items=list(parse.items),
                    parse={"n_malformed": parse.n_malformed, "n_unlabeled": parse.n_unlabeled,
                           "n_refs": parse.n_refs, "has_im_end": parse.has_im_end},
                    timing=Timing(t_preprocess_s=float(inputs.t_preprocess_s),
                                  t_generate_s=float(raw.t_generate_s), t_e2e_s=float(t_e2e),
                                  t_prefill_s=raw.t_prefill_s,
                                  n_new_tokens=len(raw.new_token_ids)),
                    vram=vram, decode_stats=raw.stats, error=None, adapter=self.adapter)
            except EvalInterrupted:
                raise
            except Exception as exc:  # noqa: BLE001
                failed, oom = True, gpu.is_oom(exc)
                err = ("OOM: " if oom else "") + _error_text(exc)
                self._written(self._error_record(sample, run, err, prompt, inputs))
                if not oom:
                    self._count_error(exc)
            if failed:
                if oom:
                    self._release_after_oom()
                continue
            self._written(rec)
            self.consecutive_errors = 0
            if self.save_history:
                self._save_history(rec, raw)
            self._status({"dataset": sample.dataset, "sample_id": sample.sample_id,
                          "run": run.to_json()})

    @staticmethod
    def _report_warnings(caught: list, sample: DatasetSample, run: RunSpec) -> None:
        """Log warnings raised inside generate (e.g. la.history.HistoryMismatchWarning, where
        the replayed stats disagree with stock out_info) with the record they belong to."""
        for w in caught:
            print(f"[eval] warning {w.category.__name__} at {sample.dataset}/{sample.sample_id} "
                  f"mode={run.mode} variant={run.variant} seed={run.seed} "
                  f"pass={run.pass_idx}: {w.message}", file=sys.stderr, flush=True)

    def _save_history(self, rec: PredRecord, raw: Any) -> None:
        hist = getattr(raw, "history", None)
        if hist is None:
            if not self.history_checked:
                warnings.warn(f"save_history: {type(raw).__name__} has no `history`; nothing is "
                              "written to history/ for this decoder", stacklevel=2)
            self.history_checked = True
            return
        self.history_checked = True
        hdir = self.run_dir / "history"
        hdir.mkdir(exist_ok=True)
        line = {"key": list(rec.key()), "history": [list(h) for h in hist]}
        with open(hdir / f"{rec.dataset}.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")


def evaluate(handle, samples: Sequence[DatasetSample], runs: Sequence[RunSpec],
             variants: Mapping[str, VariantCfg], run_dir: str, *,
             prompt_style: str = "eval_code", short_side: Mapping[str, int] | None = None,
             order: str = "sample_major", resume: bool = True, adapter: str | None = None,
             min_free_vram_gb: float = 11.0, wait_free_vram_max_min: float = 60.0,
             cache_vision: bool = False, progress_cb: Callable[[int, int], None] | None = None,
             iou_thrs: Sequence[float] | None = None, save_history: bool = False,
             retry_errors: bool = False,
             _prepare_fn: Callable | None = None, _build_decoder: Callable | None = None,
             _load_image: Callable | None = None, _parse_fn: Callable | None = None,
             _prompt_fn: Callable | None = None, _score_fn: Callable | None = None,
             _free_vram_fn: Callable | None = None) -> dict:
    """Run every (variant, sample, run), append to preds.jsonl, then write metrics.json.

    Resume skips lines whose PredRecord.key() is already in preds.jsonl. Raises
    EvalInterrupted on SIGTERM/SIGINT (after finishing the current line) and EvalAborted
    after MAX_CONSECUTIVE_ERRORS non-OOM errors in a row.
    """
    if order not in ("sample_major", "run_major"):
        raise ValueError(f"order: {order!r}")
    if cache_vision:
        warnings.warn("cache_vision is not supported by the Decoder protocol yet; ignored",
                      stacklevel=2)
    keys = [(s.dataset, s.sample_id) for s in samples]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate (dataset, sample_id) in samples")
    run_keys = [(r.mode, r.variant, r.seed, r.greedy, r.pass_idx) for r in runs]
    if len(set(run_keys)) != len(run_keys):
        raise ValueError("duplicate RunSpec (mode, variant, seed, greedy, pass_idx) in runs")
    missing = {r.variant for r in runs} - set(variants)
    if missing:
        raise ValueError(f"runs reference unknown variants {sorted(missing)}")

    Path(run_dir).mkdir(parents=True, exist_ok=True)
    hooks = {"prepare": _prepare_fn or _default_prepare,
             "load_image": _load_image or functools.partial(
                 _default_load_image, in_token_limit=getattr(handle, "in_token_limit", None)),
             "parse": _parse_fn or _default_parse,
             "prompt": _prompt_fn or _default_prompt,
             "free_vram": _free_vram_fn or gpu.free_vram_mb}
    build = _build_decoder or _default_build_decoder
    r = _Runner(handle, run_dir, adapter, prompt_style, short_side or {}, min_free_vram_gb,
                wait_free_vram_max_min, save_history, progress_cb, hooks)
    r.done = _load_done(r.preds, resume, retry_errors)

    planned = {_key(s, run, adapter) for s in samples for run in runs}
    r.total = len(planned)
    r.n_done = len(planned & r.done)
    r._status(None, force=True)

    variant_order: list[str] = []
    for run in runs:
        if run.variant not in variant_order:
            variant_order.append(run.variant)
    try:
        for vname in variant_order:
            vruns = [run for run in runs if run.variant == vname]
            if all(_key(s, run, adapter) in r.done for s in samples for run in vruns):
                continue
            with build(variants[vname], handle) as decoder:
                if order == "sample_major":
                    for s in samples:
                        pending = [run for run in vruns if _key(s, run, adapter) not in r.done]
                        if pending:
                            r.process(decoder, s, pending)
                else:
                    for run in vruns:
                        for s in samples:
                            if _key(s, run, adapter) not in r.done:
                                r.process(decoder, s, [run])
    finally:
        r._status(None, force=True)

    return score_run_dir(run_dir, samples, iou_thrs, _score_fn=_score_fn)


# --- CLI ----------------------------------------------------------------------------------

def _subset_file(name: str, subset: str) -> Optional[str]:
    """Subset file behind `subset` (C's registry naming; Dense200Point shares Dense200's).
    None for "full" and the P4 split subsets, whose ids live in configs/splits/."""
    if subset.startswith("file:"):
        return subset[5:]
    if subset not in ("mini", "bal", "dev"):
        return None
    from la.data.registry import subset_file
    try:
        p = Path(subset_file(name, subset))
    except (FileNotFoundError, KeyError):
        return None
    try:
        return str(p.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(p)


def _datasets_meta(cfg: EvalConfig, samples: Mapping[str, Sequence[DatasetSample]]) -> dict:
    out = {}
    for name in cfg.data.datasets:
        sf = _subset_file(name, cfg.data.subset)
        sf_abs = None if sf is None else (sf if Path(sf).is_absolute() else PROJECT_ROOT / sf)
        out[name] = {"subset": cfg.data.subset, "subset_file": sf,
                     "subset_sha256": file_sha256(sf_abs) if sf_abs else None,
                     "n_images": len(samples.get(name, [])),
                     "short_side": cfg.data.short_side.get(name)}
    return out


def load_samples(cfg: EvalConfig) -> dict[str, list[DatasetSample]]:
    from la.data.registry import load_dataset
    return {name: load_dataset(name, subset=cfg.data.subset, limit=cfg.data.limit)
            for name in cfg.data.datasets}


def _resolve_cfg(args: argparse.Namespace) -> EvalConfig:
    saved = Path(args.run_dir) / "config.yaml" if args.run_dir else None
    if saved is not None and saved.exists():
        cfg = load_config(str(saved))
        if args.config:
            new = load_config(args.config)
            # A run started with --limit N keeps N in its config.yaml; no --limit on resume
            # means "as saved", not "no limit".
            new.data.limit = args.limit if args.limit is not None else cfg.data.limit
            if resolved_dict(new) != resolved_dict(cfg):
                raise SystemExit(f"error: {args.config} differs from {saved}; refusing to resume "
                                 "with a different config")
        elif args.limit is not None and args.limit != cfg.data.limit:
            raise SystemExit("error: --limit differs from the run dir config")
        return cfg
    if not args.config:
        raise SystemExit("error: need --config, or --run-dir with a config.yaml")
    cfg = load_config(args.config)
    if args.limit is not None:
        cfg.data.limit = args.limit
    return cfg


def _done_fraction(run_dir: Optional[str], n_planned: int) -> float:
    if not run_dir or n_planned <= 0:
        return 0.0
    p = Path(run_dir) / "preds.jsonl"
    if not p.exists():
        return 0.0
    repair_jsonl(p)
    keys = {rec.key() for rec in read_preds(str(p)) if rec.error != NO_VRAM}
    return min(1.0, len(keys) / n_planned)


def _positive_int(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if n <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {n}")
    return n


def _say(*args: Any, err: bool = False) -> None:
    """print() that survives a dead log pipe.

    Ctrl-C in the tmux pane signals the whole process group; if `tee` dies anyway, a print
    must not turn the clean exit 130 into a BrokenPipeError (exit 1 or 120). On a broken
    pipe both std streams are pointed at /dev/null for the rest of the process.
    """
    try:
        print(*args, file=sys.stderr if err else sys.stdout, flush=True)
    except BrokenPipeError:
        devnull = os.open(os.devnull, os.O_WRONLY)
        for fd in (1, 2):
            try:
                os.dup2(devnull, fd)
            except OSError:
                pass
        os.close(devnull)


def error_summary(run_dir: str) -> dict[str, int]:
    """Errored lines in preds.jsonl by kind: {"OOM": n, "NO_VRAM": n, "other": n}."""
    out = {"OOM": 0, NO_VRAM: 0, "other": 0}
    p = Path(run_dir) / "preds.jsonl"
    if not p.exists():
        return out
    for r in read_preds(str(p)):
        if r.error:
            kind = NO_VRAM if r.error == NO_VRAM else "OOM" if r.error.startswith("OOM") else "other"
            out[kind] += 1
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="scripts/eval.py", description=__doc__.splitlines()[0])
    ap.add_argument("--config", help="eval config YAML")
    ap.add_argument("--run-dir", help="run dir (created by run_eval.sh, or an existing one to resume)")
    ap.add_argument("--estimate", action="store_true", help="print time/VRAM estimate and exit")
    ap.add_argument("--dry-run", action="store_true", help="expand runs, load samples, print counts")
    ap.add_argument("--limit", type=_positive_int, default=None,
                    help="first N samples of each dataset (N > 0)")
    ap.add_argument("--retry-errors", action="store_true",
                    help="on resume, drop errored lines (OOM, NO_VRAM, ...) and rerun them")
    args = ap.parse_args(argv)
    cfg = _resolve_cfg(args)
    runs = expand_runs(cfg)

    if args.estimate:
        from la.runner.estimate import estimate, format_estimate, load_calibration
        est = estimate(cfg, load_calibration(cfg))
        frac = _done_fraction(args.run_dir, est["n_generations"])
        if frac > 0:
            est["done_fraction"] = frac
            est["est_hours"] = {k: v * (1 - frac) for k, v in est["est_hours"].items()}
        print(format_estimate(est))
        print(f"ESTIMATE_MAX_MIN={int(math.ceil(est['est_hours']['high'] * 60))}")
        print(f"ESTIMATE_VRAM_GB={est['est_peak_vram_gb']}")
        return EXIT_OK

    if args.dry_run:
        print(f"job={cfg.job} phase={cfg.phase} runs per sample={len(runs)}")
        by: dict[tuple[str, str], int] = {}
        for run in runs:
            by[(run.variant, run.mode)] = by.get((run.variant, run.mode), 0) + 1
        for (v, m), n in by.items():
            print(f"  variant={v:<20} mode={m:<6} runs={n}")
        n_total = 0
        for name in cfg.data.datasets:
            try:
                from la.data.registry import load_dataset
                n = len(load_dataset(name, subset=cfg.data.subset, limit=cfg.data.limit))
                n_total += n
                print(f"  {name:<10} samples={n:<6} generations={n * len(runs)}")
            except Exception as e:  # noqa: BLE001
                print(f"  {name:<10} cannot load: {type(e).__name__}: {e}")
        print(f"total generations={n_total * len(runs)}")
        return EXIT_OK

    run_dir = args.run_dir or create_run_dir(cfg.job)
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    _say(f"[eval] run dir: {run_dir}")
    rd = Path(run_dir)
    cfg_dict = resolved_dict(cfg)
    if not (rd / "config.yaml").exists():
        (rd / "config.yaml").write_text(dump_yaml(cfg_dict), encoding="utf-8")
    if not (rd / "nvidia_smi_start.txt").exists():
        (rd / "nvidia_smi_start.txt").write_text(gpu.nvidia_smi_text(), encoding="utf-8")
    (rd / "exit_code").unlink(missing_ok=True)

    # From here on SIGTERM/SIGINT only set a flag; it is checked at every safe point.
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, request_stop)

    samples_by_ds = load_samples(cfg)
    samples = [s for name in cfg.data.datasets for s in samples_by_ds[name]]
    snap = gpu.nvidia_smi_snapshot()
    g0 = snap["gpus"][0] if snap["gpus"] else {}
    write_meta(run_dir, cfg_dict, {
        "datasets": _datasets_meta(cfg, samples_by_ds),
        "n_runs_planned": len(samples) * len(runs),
        "gpu_other_procs_at_start": gpu.other_procs(snap),
        "driver": g0.get("driver"), "gpu_name": g0.get("name")})

    def check_stop() -> None:
        if _STOP.is_set():
            raise EvalInterrupted()

    status, code = "ok", EXIT_OK
    try:
        check_stop()
        on_cuda = cfg.runtime.device.startswith("cuda")

        # Wait with the weights already in RAM (adapter merge happens after the move): once the
        # shared GPU frees up, the move takes seconds instead of the ~90 s NFS load.
        def wait_vram() -> None:
            if on_cuda:
                ok = gpu.wait_for_free_vram(cfg.runtime.min_free_vram_gb,
                                            cfg.runtime.wait_free_vram_max_min,
                                            poll_s=cfg.runtime.vram_poll_s,
                                            should_stop=_STOP.is_set)
                check_stop()
                if not ok:
                    raise EvalAborted(f"{NO_VRAM} before model load")
                if cfg.runtime.reserve_vram_gb > 0 and cfg.model.gpu_budget_gb is None:
                    # grab before the move, not after: the shared GPU fills up within seconds
                    gpu.reserve_vram(cfg.runtime.reserve_vram_gb, log=lambda m: _say(m, err=True))

        from la.model import load_model
        from la.turing import TuringPatches
        handle = load_model(cfg.model.dir, dtype=cfg.model.dtype,
                            patches=TuringPatches.from_any(cfg.model.patches),
                            in_token_limit=cfg.model.in_token_limit,
                            adapter_dir=cfg.model.adapter, device=cfg.runtime.device,
                            gpu_budget_gb=cfg.model.gpu_budget_gb, before_place=wait_vram)
        if on_cuda and cfg.runtime.reserve_vram_gb > 0:
            gpu.reserve_vram(cfg.runtime.reserve_vram_gb, log=lambda m: _say(m, err=True))
        check_stop()
        from la.runner.rundir import software_info
        update_meta(run_dir, backend_report=getattr(handle, "backend_report", {}),
                    in_token_limit=getattr(handle, "in_token_limit", cfg.model.in_token_limit),
                    **software_info())
        t0 = time.monotonic()

        def progress(done: int, total: int) -> None:
            if done % 10 == 0 or done == total:
                _say(f"[eval] {done}/{total} ({time.monotonic() - t0:.0f}s)")

        evaluate(handle, samples, runs, variants_by_name(cfg), run_dir,
                 prompt_style=cfg.data.prompt_style, short_side=cfg.data.short_side,
                 order=cfg.runtime.order, resume=cfg.runtime.resume,
                 adapter=cfg.model.adapter, min_free_vram_gb=cfg.runtime.min_free_vram_gb,
                 wait_free_vram_max_min=cfg.runtime.wait_free_vram_max_min,
                 cache_vision=cfg.runtime.cache_vision, progress_cb=progress,
                 iou_thrs=cfg.metrics.thrs(), save_history=cfg.runtime.save_history,
                 retry_errors=args.retry_errors)
        _say(f"[eval] done; metrics: {rd / 'metrics.json'}")
    except EvalInterrupted:
        status, code = "interrupted", EXIT_INTERRUPTED
        _say("[eval] interrupted; resume with run_eval.sh --resume", err=True)
    except EvalAborted as e:
        status, code = f"aborted: {e}", EXIT_ABORTED
        _say(f"[eval] aborted: {e}", err=True)
    except Exception as e:  # noqa: BLE001
        status, code = f"error: {type(e).__name__}: {e}", EXIT_ERROR
        _say(traceback.format_exc().rstrip(), err=True)
    finally:
        update_meta(run_dir, end_time=now_iso(), exit_status=status)
    errs = error_summary(run_dir)
    n_err = sum(errs.values())
    if n_err:
        cfg_arg = args.config or "CONFIG"
        _say(f"[eval] {n_err} errored line(s) in preds.jsonl ({errs}); they score as empty "
             f"predictions. NO_VRAM lines rerun on any resume; to rerun all of them:\n"
             f"  scripts/run_eval.sh '{cfg_arg}' --resume '{run_dir}' --retry-errors --yes",
             err=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
