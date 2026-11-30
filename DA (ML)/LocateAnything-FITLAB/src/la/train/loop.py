"""P4 training driver: config, epochs, held-out eval, early stopping, checkpoints (SPEC §9).

Torch is imported lazily, so the config, schedule and early-stopping parts load (and are
tested) without it. Everything that touches the model runs only on the GPU.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import shutil
import statistics
import sys
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Optional, Sequence

import yaml

from la.config import ModelCfg, PatchesCfg, build_dataclass, expand_env  # noqa: F401 (PatchesCfg re-export)
from la.train.distill import DistillCfg, validate_distill  # C2 (train.distill, default off)
from la.train.order import ORDER_POLICIES
from la.train.refine import RefineCfg, validate_refine  # C3b (train.refine, default off)

TRAIN_METRICS_SCHEMA = "la.train_metrics/1"
MONITORS = {"heldout_loss": "min", "heldout_compat_f1_miou": "max"}
_JOB_RE = re.compile(r"^[a-z0-9_]+$")


# --- config ---------------------------------------------------------------------------------

def _train_model_default() -> ModelCfg:
    return ModelCfg(patches=PatchesCfg(slice_lm_head=False))


@dataclass
class TrainDataCfg:
    source: Literal["rex_internal", "official_train"] = "rex_internal"
    datasets: dict[str, float] = field(default_factory=lambda: {"SROIE": 1.0, "HierText": 1.0,
                                                                  "DocLayNet": 1.0, "COCO": 0.3})
    split_seed: int = 0
    heldout_frac: float = 0.15
    max_train_samples: Optional[int] = None
    heldout_gen_subset: int = 40
    heldout_loss_samples: Optional[int] = 100      # cap for the per-epoch held-out loss (null = all)
    prompt_style: Literal["eval_code", "readme"] = "eval_code"
    short_side: dict[str, int] = field(default_factory=lambda: {"COCO": 840})


@dataclass
class RowOrderCfg:
    tau: float = 0.5
    min_overlap: float = 0.5
    point_tol_bins: float = 10.0


@dataclass
class LoraCfg:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    targets: tuple[str, ...] = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    backend: Literal["auto", "peft", "minimal"] = "auto"


@dataclass
class OptimCfg:
    lr: float = 1.0e-4
    weight_decay: float = 0.0
    betas: tuple[float, ...] = (0.9, 0.999)
    eps: float = 1.0e-8
    warmup_frac: float = 0.05
    schedule: Literal["cosine", "linear", "constant"] = "cosine"


@dataclass
class TrainEvalCfg:
    loss_every_epochs: int = 1
    gen_every_epochs: int = 5
    gen_modes: tuple[str, ...] = ("hybrid",)
    gen_greedy: bool = True
    gen_seeds: tuple[int, ...] = ()


@dataclass
class EarlyStopCfg:
    monitor: Literal["heldout_loss", "heldout_compat_f1_miou"] = "heldout_compat_f1_miou"
    mode: Literal["min", "max"] = "max"
    patience_evals: int = 4
    min_delta: float = 0.002


@dataclass
class CheckpointCfg:
    dir: str = "/var/tmp/${USER}/la/ckpt"
    keep_last: int = 2
    keep_best: bool = True
    every_epochs: int = 1


@dataclass
class TrainCfg:
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    epochs: int = 100
    box_order: Literal["row", "original", "random"] = "row"
    row_order: RowOrderCfg = field(default_factory=RowOrderCfg)
    lora: LoraCfg = field(default_factory=LoraCfg)
    optim: OptimCfg = field(default_factory=OptimCfg)
    grad_accum: int = 16
    max_grad_norm: float = 1.0
    max_seq_len: int = 8192
    max_blocks_per_sample: int = 64
    mtp_loss_weight: float = 1.0
    ce_chunk: int = 512
    grad_checkpointing: bool = True
    amp: Literal["fp16", "off"] = "fp16"
    cache_vit_features: bool = False
    end_style: Literal["im_end", "null"] = "im_end"
    eval: TrainEvalCfg = field(default_factory=TrainEvalCfg)
    early_stopping: EarlyStopCfg = field(default_factory=EarlyStopCfg)
    checkpoint: CheckpointCfg = field(default_factory=CheckpointCfg)
    resume: bool = True
    distill: DistillCfg = field(default_factory=DistillCfg)   # C2; default = plain GT training
    refine: RefineCfg = field(default_factory=RefineCfg)      # C3b; default off


@dataclass
class TrainRuntimeCfg:
    device: str = "cuda"
    min_free_vram_gb: float = 14.0
    wait_free_vram_max_min: float = 60.0
    vram_poll_s: float = 30.0        # the weights wait in RAM, so a short poll grabs a freed GPU fast
    reserve_vram_gb: float = 0.0     # >0: reserve this much right after the load (training peak)


@dataclass
class TrainConfig:
    job: str
    phase: str = "P4"
    model: ModelCfg = field(default_factory=_train_model_default)
    data: TrainDataCfg = field(default_factory=TrainDataCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    runtime: TrainRuntimeCfg = field(default_factory=TrainRuntimeCfg)


def train_config_from_dict(raw: Any) -> TrainConfig:
    if not isinstance(raw, dict):
        raise ValueError("config: top level must be a mapping")
    raw = expand_env(raw)
    model_raw = raw.get("model") or {}
    if "patches" not in model_raw:          # training default: no lm_head slicing
        raw = {**raw, "model": {**model_raw, "patches": {"slice_lm_head": False}}}
    cfg = build_dataclass(TrainConfig, raw)
    _validate(cfg)
    return cfg


def load_train_config(path: str) -> TrainConfig:
    with open(path, "r", encoding="utf-8") as fh:
        return train_config_from_dict(yaml.safe_load(fh))


def _validate(cfg: TrainConfig) -> None:
    t = cfg.train
    if not _JOB_RE.match(cfg.job):
        raise ValueError(f"job {cfg.job!r} must match [a-z0-9_]+")
    if cfg.phase != "P4":
        raise ValueError("phase must be P4 for a training config")
    if cfg.model.dir is None:
        cfg.model.dir = os.environ.get("LA_MODEL_DIR")
        if not cfg.model.dir:
            raise ValueError("model.dir is null and $LA_MODEL_DIR is unset")
    if cfg.model.dtype not in ("float16", "float32"):
        raise ValueError(f"model.dtype {cfg.model.dtype!r}: float16 or float32 (never bfloat16)")
    if t.amp == "fp16" and cfg.model.dtype != "float16":
        raise ValueError("train.amp fp16 needs model.dtype float16")
    if t.amp == "off" and cfg.model.dtype != "float32":
        raise ValueError("train.amp off means an fp32 base: set model.dtype float32")
    if cfg.model.adapter is not None:
        raise ValueError("model.adapter must be null for training (LoRA is attached fresh)")
    if t.box_order not in ORDER_POLICIES:
        raise ValueError(t.box_order)
    if not t.seeds or len(set(t.seeds)) != len(t.seeds):
        raise ValueError("train.seeds must be a non-empty list of distinct ints")
    for name, v in (("epochs", t.epochs), ("grad_accum", t.grad_accum), ("ce_chunk", t.ce_chunk),
                    ("max_seq_len", t.max_seq_len), ("lora.r", t.lora.r),
                    ("eval.loss_every_epochs", t.eval.loss_every_epochs),
                    ("eval.gen_every_epochs", t.eval.gen_every_epochs),
                    ("early_stopping.patience_evals", t.early_stopping.patience_evals),
                    ("checkpoint.keep_last", t.checkpoint.keep_last),
                    ("checkpoint.every_epochs", t.checkpoint.every_epochs)):
        if v < 1:
            raise ValueError(f"train.{name} must be >= 1")
    if t.max_blocks_per_sample < 0:
        raise ValueError("train.max_blocks_per_sample must be >= 0")
    if len(t.optim.betas) != 2:
        raise ValueError("train.optim.betas needs two values")
    if not 0 <= t.optim.warmup_frac < 1:
        raise ValueError("train.optim.warmup_frac must be in [0, 1)")
    es = t.early_stopping
    if MONITORS[es.monitor] != es.mode:
        raise ValueError(f"early_stopping.mode for {es.monitor} must be {MONITORS[es.monitor]}")
    if es.monitor == "heldout_compat_f1_miou" and not (t.eval.gen_greedy or t.eval.gen_seeds):
        raise ValueError("monitor heldout_compat_f1_miou needs eval.gen_greedy or eval.gen_seeds")
    for m in t.eval.gen_modes:
        if m not in ("fast", "hybrid", "slow"):
            raise ValueError(f"eval.gen_modes: {m!r}")
    if not cfg.data.datasets or any(w < 0 for w in cfg.data.datasets.values()):
        raise ValueError("data.datasets must map names to non-negative weights")
    if not any(w > 0 for w in cfg.data.datasets.values()):
        raise ValueError("data.datasets needs at least one weight > 0")
    if not 0 < cfg.data.heldout_frac < 1:
        raise ValueError("data.heldout_frac must be in (0, 1)")
    d = cfg.data
    if d.max_train_samples is not None and d.max_train_samples < 1:
        raise ValueError("data.max_train_samples must be null or >= 1")
    if d.heldout_loss_samples is not None and d.heldout_loss_samples < 1:
        raise ValueError("data.heldout_loss_samples must be null or >= 1")
    if d.heldout_gen_subset < 0:
        raise ValueError("data.heldout_gen_subset must be >= 0")
    if es.monitor == "heldout_compat_f1_miou" and d.heldout_gen_subset < 1:
        raise ValueError("monitor heldout_compat_f1_miou needs data.heldout_gen_subset >= 1")
    if not t.lora.targets:
        raise ValueError("train.lora.targets must not be empty")
    if t.lora.alpha <= 0 or not 0 <= t.lora.dropout < 1:
        raise ValueError("train.lora: alpha > 0 and dropout in [0, 1)")
    if not t.optim.lr > 0 or t.optim.eps <= 0 or t.optim.weight_decay < 0:
        raise ValueError("train.optim: lr > 0, eps > 0, weight_decay >= 0")
    if not all(0 <= b < 1 for b in t.optim.betas):
        raise ValueError("train.optim.betas must be in [0, 1)")
    if not t.max_grad_norm > 0 or t.mtp_loss_weight < 0:
        raise ValueError("train.max_grad_norm > 0 and train.mtp_loss_weight >= 0")
    if not cfg.runtime.vram_poll_s > 0 or cfg.runtime.reserve_vram_gb < 0:
        raise ValueError("runtime: vram_poll_s > 0 and reserve_vram_gb >= 0")
    validate_distill(t.distill)
    validate_refine(t.refine)
    if t.refine.enabled and not t.refine.joint and t.distill.kl_weight > 0:
        raise ValueError("train.distill.kl_weight > 0 with train.refine needs refine.joint: true "
                         "(the separate refine adapter never touches the NTP/MTP streams)")
    if t.refine.enabled and any(m not in ("fast", "hybrid") for m in t.eval.gen_modes):
        raise ValueError("train.refine: eval.gen_modes must be fast/hybrid (refine decoding)")


def _plain(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return {f.name: _plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [_plain(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    return obj


def resolved_train_dict(cfg: TrainConfig) -> dict:
    return _plain(cfg)


# --- schedule and early stopping (pure) -------------------------------------------------------

def lr_factor(step: int, total_steps: int, warmup_steps: int, schedule: str = "cosine") -> float:
    """Multiplier of the peak lr at optimizer step `step` (0-based)."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    if schedule == "constant":
        return 1.0
    span = max(1, total_steps - warmup_steps)
    p = min(1.0, max(0.0, (step - warmup_steps) / span))
    if schedule == "linear":
        return 1.0 - p
    if schedule == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * p))
    raise ValueError(schedule)


class EarlyStopper:
    """Patience counted in evaluations; an eval improves when it beats best by > min_delta."""

    def __init__(self, mode: str, patience: int, min_delta: float = 0.0) -> None:
        if mode not in ("min", "max"):
            raise ValueError(mode)
        self.mode, self.patience, self.min_delta = mode, int(patience), float(min_delta)
        self.best: Optional[float] = None
        self.best_epoch: Optional[int] = None
        self.bad_evals = 0
        self.n_evals = 0
        self.stopped = False

    def _better(self, v: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "max":
            return v > self.best + self.min_delta
        return v < self.best - self.min_delta

    def update(self, epoch: int, value: Optional[float]) -> tuple[bool, bool]:
        """Record one evaluation; returns (is_best, should_stop). NaN/None counts as no improvement."""
        self.n_evals += 1
        ok = value is not None and not math.isnan(value)
        if ok and self._better(float(value)):         # type: ignore[arg-type]
            self.best, self.best_epoch, self.bad_evals = float(value), epoch, 0  # type: ignore[arg-type]
            return True, False
        self.bad_evals += 1
        self.stopped = self.bad_evals >= self.patience
        return False, self.stopped

    def state_dict(self) -> dict:
        return {"mode": self.mode, "patience": self.patience, "min_delta": self.min_delta,
                "best": self.best, "best_epoch": self.best_epoch, "bad_evals": self.bad_evals,
                "n_evals": self.n_evals, "stopped": self.stopped}

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        for k in ("best", "best_epoch", "bad_evals", "n_evals", "stopped"):
            setattr(self, k, d[k])


def extract_heldout_metrics(metrics: Mapping[str, Any]) -> dict:
    """Mean compat F1 over all groups (datasets x modes x seeds) of a la.metrics/1 dict."""
    groups = [g for g in metrics.get("groups", []) if g.get("compat")]
    out: dict[str, Any] = {"n_groups": len(groups), "by_dataset": {}}
    for key in ("f1_miou", "f1_50", "f1_95"):
        vals = [float(g["compat"][key]) for g in groups if g["compat"].get(key) is not None]
        out[f"compat_{key}"] = statistics.fmean(vals) if vals else None
    by: dict[str, list[float]] = {}
    for g in groups:
        if g["compat"].get("f1_miou") is not None:
            by.setdefault(g["dataset"], []).append(float(g["compat"]["f1_miou"]))
    out["by_dataset"] = {k: statistics.fmean(v) for k, v in sorted(by.items())}
    out["n_errors"] = sum(int(g.get("n_errors", 0)) for g in groups)
    return out


def summarize_seeds(seed_results: Sequence[Mapping[str, Any]]) -> dict:
    def ms(vals: list[float]) -> dict:
        if not vals:
            return {"mean": None, "std": None}
        return {"mean": statistics.fmean(vals), "std": statistics.stdev(vals) if len(vals) > 1 else 0.0}
    bm = [float(r["best_monitor"]) for r in seed_results if r.get("best_monitor") is not None]
    be = [float(r["best_epoch"]) for r in seed_results if r.get("best_epoch") is not None]
    return {"best_monitor": ms(bm), "best_epoch": ms(be)}


# --- checkpoints ------------------------------------------------------------------------------

def _rng_state() -> dict:
    import random
    import numpy as np
    import torch
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st: Mapping[str, Any]) -> None:
    import random
    import numpy as np
    import torch
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def _epoch_dir(seed_dir: str, epoch: int) -> str:
    return os.path.join(seed_dir, f"epoch{epoch:04d}")


def save_checkpoint(seed_dir: str, epoch: int, peft_lm: Any, optimizer: Any, scaler: Any = None,
                    scheduler: Any = None, stopper: Optional[EarlyStopper] = None,
                    extra: Optional[dict] = None, keep_last: int = 2) -> str:
    """Adapter (fp32) + optimizer/scaler/scheduler/stopper/RNG state; a DONE marker last."""
    import torch
    from la.train.lora import save_adapter
    d = _epoch_dir(seed_dir, epoch)
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(d)
    save_adapter(peft_lm, d, dtype="float32")
    state = {"epoch": epoch, "optimizer": optimizer.state_dict(),
             "scaler": scaler.state_dict() if scaler is not None else None,
             "scheduler": scheduler.state_dict() if scheduler is not None else None,
             "stopper": stopper.state_dict() if stopper is not None else None,
             "rng": _rng_state(), "extra": dict(extra or {})}
    torch.save(state, os.path.join(d, "state.pt"))
    with open(os.path.join(d, "DONE"), "w") as f:
        f.write(str(epoch))
    prune_checkpoints(seed_dir, keep_last)
    return d


def list_checkpoints(seed_dir: str) -> list[tuple[int, str]]:
    if not os.path.isdir(seed_dir):
        return []
    out = []
    for n in os.listdir(seed_dir):
        m = re.fullmatch(r"epoch(\d+)", n)
        p = os.path.join(seed_dir, n)
        if m and os.path.exists(os.path.join(p, "DONE")):
            out.append((int(m.group(1)), p))
    return sorted(out)


def latest_checkpoint(seed_dir: str) -> Optional[str]:
    cks = list_checkpoints(seed_dir)
    return cks[-1][1] if cks else None


def prune_checkpoints(seed_dir: str, keep_last: int) -> None:
    cks = list_checkpoints(seed_dir)
    for _, p in cks[:max(0, len(cks) - keep_last)]:
        shutil.rmtree(p, ignore_errors=True)
    if os.path.isdir(seed_dir):                       # half-written dirs from a crash
        for n in os.listdir(seed_dir):
            p = os.path.join(seed_dir, n)
            if re.fullmatch(r"epoch\d+", n) and not os.path.exists(os.path.join(p, "DONE")):
                shutil.rmtree(p, ignore_errors=True)


def load_checkpoint(path: str, peft_lm: Any, optimizer: Any = None, scaler: Any = None,
                    scheduler: Any = None, stopper: Optional[EarlyStopper] = None,
                    restore_rng: bool = True) -> dict:
    import torch
    from la.train.lora import load_adapter_weights
    load_adapter_weights(peft_lm, path)
    state = torch.load(os.path.join(path, "state.pt"), map_location="cpu", weights_only=False)
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])
    if scheduler is not None and state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])
    if stopper is not None and state.get("stopper") is not None:
        stopper.load_state_dict(state["stopper"])
    if restore_rng:
        _set_rng_state(state["rng"])
    return state


def _rm_dir(d: str) -> None:
    """Remove d for sure: on the sshfs project mount rmtree can silently leave an emptied dir
    behind while a file in it is still open or mmapped, so move it aside first."""
    if not os.path.lexists(d):
        return
    trash = f"{d}.trash.{os.getpid()}.{time.monotonic_ns()}"
    os.replace(d, trash)
    shutil.rmtree(trash, ignore_errors=True)


def save_best(seed_dir: str, peft_lm: Any, epoch: int, monitor: Optional[float]) -> str:
    from la.train.lora import save_adapter
    d = os.path.join(seed_dir, "best")
    tmp = d + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    save_adapter(peft_lm, tmp, dtype="float32")
    with open(os.path.join(tmp, "best.json"), "w") as f:
        json.dump({"epoch": epoch, "monitor": monitor}, f)
    _rm_dir(d)
    os.replace(tmp, d)
    return d


def export_adapter_fp16(src_dir: str, out_dir: str) -> None:
    """Copy an adapter dir, casting weights to fp16 (the run-dir copy, ~60 MB for r=16)."""
    from safetensors.torch import load_file, save_file
    from la.train.lora import CONFIG_FILE, WEIGHTS_FILE
    import torch
    os.makedirs(out_dir, exist_ok=True)
    sd = {k: v.to(torch.float16).contiguous() for k, v in load_file(os.path.join(src_dir, WEIGHTS_FILE)).items()}
    save_file(sd, os.path.join(out_dir, WEIGHTS_FILE), metadata={"format": "pt"})
    shutil.copy2(os.path.join(src_dir, CONFIG_FILE), os.path.join(out_dir, CONFIG_FILE))
    if os.path.exists(os.path.join(src_dir, "best.json")):
        shutil.copy2(os.path.join(src_dir, "best.json"), os.path.join(out_dir, "best.json"))


# --- GPU parts ---------------------------------------------------------------------------------

def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _append_jsonl(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=float) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=float)
    os.replace(tmp, path)


def _run_id(run_dir: str) -> str:
    p = os.path.abspath(run_dir).rstrip("/")
    return f"{os.path.basename(os.path.dirname(p))}/{os.path.basename(p)}"


def _ckpt_seed_dir(cfg: TrainConfig, run_dir: str, seed: int) -> str:
    return os.path.join(cfg.train.checkpoint.dir, _run_id(run_dir).replace("/", "__"), f"seed{seed}")


@dataclass
class _Data:
    train_pool: list[tuple[str, str]]
    samples: dict[tuple[str, str], Any]           # (dataset, sample_id) -> DatasetSample
    heldout_loss: list[tuple[str, str]]
    heldout_gen: list[tuple[str, str]]


def _load_data(cfg: TrainConfig, smoke: bool = False) -> _Data:
    from la.data.splits import assert_disjoint, load_split
    from la.train.dataset import build_train_pool, pick_gen_subset, pool_counts
    d = cfg.data
    samples: dict[tuple[str, str], Any] = {}
    train_ids: dict[str, list[str]] = {}
    held_ids: dict[str, list[str]] = {}
    for name in d.datasets:
        tr = load_split(name, d.source, "train", d.split_seed)
        he = load_split(name, d.source, "heldout", d.split_seed)
        te = load_split(name, d.source, "test", d.split_seed)
        assert_disjoint({"train": [s.sample_id for s in tr], "heldout": [s.sample_id for s in he],
                         "test": [s.sample_id for s in te]})
        train_ids[name] = [s.sample_id for s in tr]
        held_ids[name] = [s.sample_id for s in he]
        for s in tr + he:
            samples[(name, s.sample_id)] = s
    pool = build_train_pool(train_ids, d.datasets, d.max_train_samples, d.split_seed)
    if not pool:
        raise ValueError(f"empty training pool (datasets {dict(d.datasets)}, "
                         f"train split sizes { {k: len(v) for k, v in train_ids.items()} })")
    held_all = pick_gen_subset(held_ids, sum(len(v) for v in held_ids.values()), d.split_seed)
    n_loss = len(held_all) if d.heldout_loss_samples is None else d.heldout_loss_samples
    held_loss = held_all[:n_loss]
    held_gen = pick_gen_subset(held_ids, d.heldout_gen_subset, d.split_seed + 1)
    _log(f"data: train pool {len(pool)} {pool_counts(pool)}, heldout loss {len(held_loss)}, heldout gen {len(held_gen)} "
         f"(source {d.source}, split_seed {d.split_seed})")
    return _Data(pool, samples, held_loss, held_gen)


def _load_handle(cfg: TrainConfig) -> Any:
    from la.model import load_model
    from la.runner.gpu import reserve_vram, wait_for_free_vram
    from la.turing import TuringPatches
    rt = cfg.runtime
    on_cuda = rt.device.startswith("cuda")

    # Wait with the weights already in RAM: once the GPU frees up, the move to it takes
    # seconds instead of the ~90 s NFS load, so the shared GPU has little time to fill up again.
    def wait_vram() -> None:
        if on_cuda and not wait_for_free_vram(rt.min_free_vram_gb, rt.wait_free_vram_max_min,
                                              poll_s=rt.vram_poll_s, log=_log):
            raise RuntimeError(f"NO_VRAM: less than {rt.min_free_vram_gb} GB free")
        if on_cuda and rt.reserve_vram_gb > 0:
            reserve_vram(rt.reserve_vram_gb, log=_log)   # grab before the move, not after

    patches = TuringPatches.from_any(cfg.model.patches)
    handle = load_model(cfg.model.dir, dtype=cfg.model.dtype, patches=patches,
                        in_token_limit=cfg.model.in_token_limit, device=rt.device,
                        before_place=wait_vram)
    if on_cuda and rt.reserve_vram_gb > 0:
        reserve_vram(rt.reserve_vram_gb, log=_log)
    return handle


def _builder(cfg: TrainConfig, handle: Any) -> Any:
    from la.train.dataset import ItemBuilder
    t = cfg.train
    return ItemBuilder(handle, prompt_style=cfg.data.prompt_style, short_side=cfg.data.short_side,
                       max_seq_len=t.max_seq_len, max_blocks=t.max_blocks_per_sample,
                       row_order_kw=dataclasses.asdict(t.row_order), end_style=t.end_style)


class _Model:
    """Loaded model + training mask + LoRA for one seed."""

    def __init__(self, cfg: TrainConfig, seed: int, attach: bool = True) -> None:
        import torch
        from la.train.lora import attach_lora
        from la.train.mask import install_training_mask
        self.cfg = cfg
        self.seed = seed
        self.refine_epoch = -1               # C3b: per-epoch refine corruption draw (-1 = held-out)
        self.refine_switch = None
        self.handle = _load_handle(cfg)
        self.uninstall_mask = install_training_mask(self.handle)
        lm = self.handle.model.language_model
        self.peft_lm = None
        if attach and cfg.train.refine.enabled:
            from la.train.gated_lora import attach_switchable_lora   # C3b: LoRA only in the refine pass
            lc = cfg.train.lora
            self.peft_lm, self.refine_switch = attach_switchable_lora(self.handle, lc.r, lc.alpha,
                                                                      lc.dropout, lc.targets, seed)
            if cfg.train.refine.joint:       # one adapter for C2 + C3b: active in every pass
                self.refine_switch.locked_on = True
                self.refine_switch.on = True
            lm = self.handle.model.language_model
        elif attach:
            lc = cfg.train.lora
            self.peft_lm = attach_lora(self.handle, lc.r, lc.alpha, lc.dropout, lc.targets, seed,
                                       backend=lc.backend)
            lm = self.handle.model.language_model
        else:
            for p in self.handle.model.parameters():
                p.requires_grad_(False)
            self.peft_lm = _BareWrapper(lm)
        if cfg.train.grad_checkpointing:
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.handle.model.eval()            # frozen ViT / mlp1 stay in eval
        lm.train()                          # training mask path (modeling_qwen2.py:1331-1332)
        self.amp = cfg.train.amp == "fp16"
        self.device_type = "cuda" if str(cfg.runtime.device).startswith("cuda") else "cpu"
        self.vit_cache = None
        if cfg.train.cache_vit_features:
            from la.train.dataset import VitCache
            root = os.path.join(os.path.dirname(cfg.train.checkpoint.dir.rstrip("/")), "vit_cache")
            self.vit_cache = VitCache(root, f"{self.handle.in_token_limit}|{cfg.model.dtype}|"
                                            f"{sorted(cfg.data.short_side.items())}")
        torch.backends.cuda.matmul.allow_tf32 = False

    def autocast(self):
        import torch
        return torch.autocast(self.device_type, dtype=torch.float16, enabled=self.amp)

    def batch(self, item: Any) -> dict:
        from la.train.dataset import to_batch
        from la.train.forward import vision_embeds
        vit = None
        if self.vit_cache is not None:
            vit = self.vit_cache.get_or_compute(item, lambda: vision_embeds(
                self.handle, item.prepared.pixel_values, item.prepared.image_grid_hws))
        return to_batch(item, self.cfg.runtime.device, vit_embeds=vit)

    def loss(self, item: Any) -> Any:
        from la.train.forward import train_step_forward
        dc = self.cfg.train.distill
        rc = self.cfg.train.refine
        if self.refine_switch is not None:   # C3b: stock prefix + drafts, LoRA refine pass
            import random as _random
            from la.train.dataset import stable_seed
            from la.train.refine_step import refine_step_forward
            rng = _random.Random(stable_seed("refine", self.seed, self.refine_epoch,
                                             item.sample.dataset, item.sample.sample_id))
            batch = self.batch(item)
            with self.autocast():
                ref = refine_step_forward(self.handle, self.peft_lm, self.refine_switch, batch,
                                          item.seq, rc, rng, ce_chunk=self.cfg.train.ce_chunk)
            if not rc.joint:
                return ref
            # joint C2+C3b: the C2 loss of the same sample (training-mask forward) + w * refine
            with self.autocast():
                if dc.kl_weight > 0:
                    from la.train.distill import distill_step_forward
                    out = distill_step_forward(self.handle, self.peft_lm, batch,
                                               ce_chunk=self.cfg.train.ce_chunk,
                                               mtp_weight=self.cfg.train.mtp_loss_weight,
                                               kl_weight=dc.kl_weight, kl_tau=dc.kl_tau,
                                               kl_kinds=dc.kl_kinds, kl_chunk=dc.kl_chunk,
                                               kl_coords_only=dc.kl_coords_only)
                else:
                    out = train_step_forward(self.handle, self.peft_lm, batch,
                                             ce_chunk=self.cfg.train.ce_chunk,
                                             mtp_weight=self.cfg.train.mtp_loss_weight)
            out.loss = out.loss + rc.loss_weight * ref.loss
            out.refine = ref.refine                              # type: ignore[attr-defined]
            return out
        if dc.kl_weight > 0:                 # C2 ablation: + KL(p_NTP || p_MTP) in the same forward
            from la.train.distill import distill_step_forward
            with self.autocast():
                return distill_step_forward(self.handle, self.peft_lm, self.batch(item),
                                            ce_chunk=self.cfg.train.ce_chunk,
                                            mtp_weight=self.cfg.train.mtp_loss_weight,
                                            kl_weight=dc.kl_weight, kl_tau=dc.kl_tau,
                                            kl_kinds=dc.kl_kinds, kl_chunk=dc.kl_chunk,
                                            kl_coords_only=dc.kl_coords_only)
        with self.autocast():
            return train_step_forward(self.handle, self.peft_lm, self.batch(item),
                                      ce_chunk=self.cfg.train.ce_chunk,
                                      mtp_weight=self.cfg.train.mtp_loss_weight)

    def close(self) -> None:
        import gc
        import torch
        self.uninstall_mask()
        self.handle = None
        self.peft_lm = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class _BareWrapper:
    """peft_lm stand-in without LoRA (sanity gate on the base model)."""

    def __init__(self, lm: Any) -> None:
        self.base_model = type("B", (), {"model": lm})()
        self.training = True


def _mean_loss(outs: Sequence[Any]) -> dict:
    def m(vals):
        vals = [v for v in vals if v is not None and not math.isnan(v)]
        return statistics.fmean(vals) if vals else None
    kinds = sorted({k for o in outs for k in o.mtp_by_kind})
    return {"loss": m([float(getattr(o.loss, "detach", lambda: o.loss)()) for o in outs]),
            "ntp": m([o.ntp for o in outs]),
            "mtp": m([o.mtp for o in outs]),
            "mtp_by_offset": [m([o.mtp_by_offset[j] for o in outs]) for j in range(6)],
            "mtp_by_kind": {k: m([o.mtp_by_kind.get(k, math.nan) for o in outs]) for k in kinds},
            "kl": m([getattr(o, "kl", None) for o in outs]),     # C2 ablation; None otherwise
            "refine": _refine_summary(outs),                    # C3b; None otherwise
            "n": len(outs)}


def _refine_summary(outs: Sequence[Any]) -> Optional[dict]:
    st = [o.refine for o in outs if getattr(o, "refine", None) is not None]
    if not st:
        return None
    from la.train.refine_step import merge_refine_stats
    return merge_refine_stats(st)


def _heldout_loss(mdl: _Model, data: _Data, builder: Any, seed: int, epoch: int) -> dict:
    import torch
    from la.train.dataset import sample_rng
    from la.train.lora import lora_dropout_off
    outs = []
    prev_refine_epoch, mdl.refine_epoch = mdl.refine_epoch, -1     # fixed C3b draw on held-out
    with torch.no_grad(), lora_dropout_off(mdl.peft_lm):
        for key in data.heldout_loss:
            s = data.samples[key]
            # Fixed per sample (not per epoch) so the curve compares like with like.
            oom = False
            try:
                item = builder.build(s, mdl.cfg.train.box_order, sample_rng(seed, -1, *key))
                if item is not None:
                    outs.append(mdl.loss(item))
            except torch.cuda.OutOfMemoryError:
                oom = True
            if oom:
                item = None
                _empty_cache()
                _log(f"heldout OOM, skipped {key}")
    mdl.refine_epoch = prev_refine_epoch
    return _mean_loss(outs)


def _gen_eval(mdl: _Model, data: _Data, run_dir: str, seed: int, epoch: int) -> dict:
    from la.config import RunSpec, VariantCfg
    from la.runner.eval import evaluate
    from la.schemas import GenParams
    from la.train.lora import generation_view
    ev = mdl.cfg.train.eval
    # C3b: held-out generation through the refine decoder (stock drafts + the LoRA refine pass
    # of the training model); the stock variant alone would not see the adapter at all.
    vname, build = "stock", None
    if mdl.refine_switch is not None:
        from la.decoding.refine import RefineDecodeCfg, refine_builder
        vname, build = "refine", refine_builder({"refine": RefineDecodeCfg()})
    runs = []
    for mode in ev.gen_modes:
        if ev.gen_greedy:
            runs.append(RunSpec(mode=mode, variant=vname, seed=None, greedy=True, pass_idx=0,
                                gen=GenParams(mode=mode, temperature=0.0)))
        for s in ev.gen_seeds:
            runs.append(RunSpec(mode=mode, variant=vname, seed=int(s), greedy=False, pass_idx=0,
                                gen=GenParams(mode=mode)))
    out_dir = _heldout_eval_dir(run_dir, seed, epoch)
    shutil.rmtree(out_dir, ignore_errors=True)        # never mix with a crashed attempt's preds
    os.makedirs(out_dir)
    samples = [data.samples[k] for k in data.heldout_gen]
    with generation_view(mdl.handle, mdl.peft_lm) as h:
        metrics = evaluate(h, samples, runs, {vname: VariantCfg(name=vname)}, out_dir,
                           prompt_style=mdl.cfg.data.prompt_style, short_side=mdl.cfg.data.short_side,
                           adapter=f"seed{seed}_epoch{epoch}", resume=False,
                           min_free_vram_gb=0.0, wait_free_vram_max_min=0.0, _build_decoder=build)
    return extract_heldout_metrics(metrics)


def _heldout_eval_dir(run_dir: str, seed: int, epoch: int) -> str:
    return os.path.join(run_dir, "train", f"seed{seed}", "heldout_eval", f"epoch{epoch}")


def _empty_cache() -> None:
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _safe_gen_eval(mdl: _Model, data: _Data, run_dir: str, seed: int, epoch: int) -> dict:
    """_gen_eval; an OOM gives a missing eval (monitor None) instead of killing the seed."""
    import torch
    oom = ""
    try:
        return _gen_eval(mdl, data, run_dir, seed, epoch)
    except torch.cuda.OutOfMemoryError as e:
        oom = str(e)[:300]
    _empty_cache()
    _log(f"seed {seed} epoch {epoch}: held-out generation eval OOM; counted as no improvement")
    return {"compat_f1_miou": None, "compat_f1_50": None, "compat_f1_95": None,
            "error": f"OutOfMemoryError: {oom}"}


# Keys that hit OOM this many times are skipped for the rest of the seed. Two strikes, not
# one: the GPU is shared, so a single OOM can come from another user's job.
OOM_SKIP_AFTER = 2


def _truncate_jsonl(path: str, before_epoch: int) -> int:
    """Keep only rows with epoch < before_epoch (rows of a crashed attempt are re-run)."""
    if not os.path.exists(path):
        return 0
    kept, dropped = [], 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:            # torn last line
                dropped += 1
                continue
            if int(row.get("epoch", -1)) < before_epoch:
                kept.append(line if line.endswith("\n") else line + "\n")
            else:
                dropped += 1
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(kept)
    os.replace(tmp, path)
    return dropped


def _clean_from_epoch(seed_run: str, start_epoch: int) -> None:
    """Remove logs and held-out eval dirs of epochs >= start_epoch (they will be re-run)."""
    n = sum(_truncate_jsonl(os.path.join(seed_run, f), start_epoch)
            for f in ("train_log.jsonl", "epochs.jsonl"))
    ev = os.path.join(seed_run, "heldout_eval")
    gone = []
    if os.path.isdir(ev):
        for name in os.listdir(ev):
            m = re.fullmatch(r"epoch(\d+)", name)
            if m and int(m.group(1)) >= start_epoch:
                shutil.rmtree(os.path.join(ev, name), ignore_errors=True)
                gone.append(name)
    if n or gone:
        _log(f"resume at epoch {start_epoch}: dropped {n} log rows and eval dirs {sorted(gone)}")


def _read_best_epoch(best_dir: str) -> Optional[int]:
    try:
        with open(os.path.join(best_dir, "best.json")) as f:
            return json.load(f).get("epoch")
    except (OSError, ValueError):
        return None


def _reconcile_best(ckpt_dir: str, stopper: EarlyStopper) -> None:
    """Make ckpt_dir/best match the restored stopper (a crash can leave it ahead or behind)."""
    from la.train.lora import CONFIG_FILE, WEIGHTS_FILE
    best = os.path.join(ckpt_dir, "best")
    have = _read_best_epoch(best) if os.path.isdir(best) else None
    want = stopper.best_epoch
    if have == want and (want is None or os.path.isdir(best)):
        return
    _rm_dir(best)
    if want is None:
        return
    src = _epoch_dir(ckpt_dir, want)
    if not os.path.exists(os.path.join(src, "DONE")):
        _log(f"best adapter of epoch {want} is not recoverable; the last state will be exported")
        return
    tmp = best + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for n in (CONFIG_FILE, WEIGHTS_FILE):
        shutil.copy2(os.path.join(src, n), os.path.join(tmp, n))
    with open(os.path.join(tmp, "best.json"), "w") as f:
        json.dump({"epoch": want, "monitor": stopper.best}, f)
    os.replace(tmp, best)
    _log(f"best adapter restored from checkpoint epoch {want}")


def _train_seed(cfg: TrainConfig, run_dir: str, seed: int, data: _Data) -> dict:
    import torch
    from la.train.dataset import epoch_order, sample_rng
    from la.train.lora import trainable_parameters
    t = cfg.train
    seed_run = os.path.join(run_dir, "train", f"seed{seed}")
    done_path = os.path.join(seed_run, "seed_result.json")
    if t.resume and os.path.exists(done_path):
        with open(done_path) as f:
            _log(f"seed {seed}: already finished, skipping")
            return json.load(f)
    os.makedirs(seed_run, exist_ok=True)
    ckpt_dir = _ckpt_seed_dir(cfg, run_dir, seed)
    if not t.resume:
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    torch.manual_seed(seed)
    mdl = _Model(cfg, seed)
    builder = _builder(cfg, mdl.handle)
    from la.train.distill import wrap_builder
    train_builder = wrap_builder(t.distill, builder, log=_log,   # C2 pseudo targets; held-out stays GT
                                 train_pool=data.train_pool, run_dir=run_dir)   # coverage, pinned file
    params = [p for _, p in trainable_parameters(mdl.peft_lm)]
    _log(f"seed {seed}: {sum(p.numel() for p in params) / 1e6:.1f}M trainable params")
    opt = torch.optim.AdamW(params, lr=t.optim.lr, betas=tuple(t.optim.betas), eps=t.optim.eps,
                            weight_decay=t.optim.weight_decay)
    steps_per_epoch = math.ceil(len(data.train_pool) / t.grad_accum)
    total = t.epochs * steps_per_epoch
    warm = int(t.optim.warmup_frac * total)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total, warm, t.optim.schedule))
    scaler = torch.amp.GradScaler(mdl.device_type, enabled=mdl.amp)
    es = t.early_stopping
    stopper = EarlyStopper(es.mode, es.patience_evals, es.min_delta)
    start_epoch, opt_step = 0, 0
    oom_strikes: dict[str, int] = {}          # "dataset|sample_id" -> number of OOMs
    last = latest_checkpoint(ckpt_dir) if t.resume else None
    if last:
        st = load_checkpoint(last, mdl.peft_lm, opt, scaler, sched, stopper)
        start_epoch, opt_step = st["epoch"] + 1, int(st["extra"].get("opt_step", 0))
        oom_strikes = dict(st["extra"].get("oom_strikes", {}))
        _log(f"seed {seed}: resumed from {last} (next epoch {start_epoch})")
    if t.checkpoint.keep_best:
        _reconcile_best(ckpt_dir, stopper)
    _clean_from_epoch(seed_run, start_epoch)

    log_path = os.path.join(seed_run, "train_log.jsonl")
    ep_path = os.path.join(seed_run, "epochs.jsonl")
    stop_reason, epoch = "max_epochs", start_epoch - 1
    first_epoch = start_epoch
    if stopper.stopped:                      # resumed after the stopping epoch's checkpoint
        stop_reason, first_epoch = "early_stopping", t.epochs
    for epoch in range(first_epoch, t.epochs):
        t_ep = time.time()
        skip = {k for k, n in oom_strikes.items() if n >= OOM_SKIP_AFTER}
        order = [k for k in epoch_order(data.train_pool, seed, epoch) if f"{k[0]}|{k[1]}" not in skip]
        ep_losses: list[float] = []
        n_dropped = n_oom = 0
        oom_keys: list[str] = []
        mdl.refine_epoch = epoch
        for g0 in range(0, len(order), t.grad_accum):
            group = order[g0:g0 + t.grad_accum]
            t_step = time.time()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            outs, seq_lens, oom_key = [], [], None
            for key in group:
                try:
                    item = train_builder.build(data.samples[key], t.box_order, sample_rng(seed, epoch, *key))
                    if item is None:
                        n_dropped += 1
                        continue
                    out = mdl.loss(item)
                    # 1/len(group) here, rescaled to 1/len(outs) below when samples are dropped.
                    scaler.scale(out.loss / len(group)).backward()
                except torch.cuda.OutOfMemoryError:
                    oom_key = f"{key[0]}|{key[1]}"
                    break
                outs.append(out)
                seq_lens.append(len(item.seq.input_ids))
            if oom_key is not None:
                item = out = None
                n_oom += 1
                oom_keys.append(oom_key)
                oom_strikes[oom_key] = oom_strikes.get(oom_key, 0) + 1
                opt.zero_grad(set_to_none=True)
                _empty_cache()
                _log(f"seed {seed} epoch {epoch}: OOM on {oom_key} (strike {oom_strikes[oom_key]}), "
                     f"dropped accumulation group at {g0}")
                sched.step()
                opt_step += 1
                continue
            if not outs:
                sched.step()
                opt_step += 1
                continue
            if len(outs) < len(group):
                with torch.no_grad():
                    for p in params:
                        if p.grad is not None:
                            p.grad.mul_(len(group) / len(outs))
            scaler.unscale_(opt)
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, t.max_grad_norm))
            scale_before = float(scaler.get_scale()) if mdl.amp else 1.0
            scaler.step(opt)
            scaler.update()
            skipped = mdl.amp and float(scaler.get_scale()) < scale_before
            opt.zero_grad(set_to_none=True)
            lr = sched.get_last_lr()[0]
            sched.step()
            opt_step += 1
            ml = _mean_loss(outs)
            ep_losses.append(ml["loss"])
            _append_jsonl(log_path, {
                "epoch": epoch, "step": g0 // t.grad_accum, "opt_step": opt_step, "loss": ml["loss"],
                "ntp": ml["ntp"], "mtp": ml["mtp"], "mtp_by_offset": ml["mtp_by_offset"], "lr": lr,
                "grad_norm": gnorm, "scale": scale_before, "skipped": bool(skipped),
                "kl": ml["kl"], "refine": ml["refine"], "n_samples": len(outs), "seq_len": max(seq_lens), "t_step_s": round(time.time() - t_step, 3),
                "peak_mb": (torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None})
        rec: dict[str, Any] = {"epoch": epoch, "train_loss": statistics.fmean(ep_losses) if ep_losses else None,
                               "heldout_loss": None, "heldout_ntp": None, "heldout_mtp": None,
                               "heldout_metrics": None, "is_best": False, "n_dropped_long": n_dropped,
                               "n_oom_groups": n_oom, "oom_keys": oom_keys,
                               "n_skipped_oom_keys": len(data.train_pool) - len(order)}
        if hasattr(train_builder, "take_counts"):   # C2: gt / pseudo / dropped_no_pseudo built this epoch
            rec["distill_counts"] = train_builder.take_counts()
        monitor_val: Optional[float] = None
        evaluated = False
        if (epoch + 1) % t.eval.loss_every_epochs == 0:
            hl = _heldout_loss(mdl, data, builder, seed, epoch)
            rec.update(heldout_loss=hl["loss"], heldout_ntp=hl["ntp"], heldout_mtp=hl["mtp"])
            if hl.get("refine") is not None:
                rec["heldout_refine"] = hl["refine"]
            if es.monitor == "heldout_loss":
                monitor_val, evaluated = hl["loss"], True
        if (epoch + 1) % t.eval.gen_every_epochs == 0 or epoch == t.epochs - 1:
            hm = _safe_gen_eval(mdl, data, run_dir, seed, epoch)
            rec["heldout_metrics"] = hm
            if es.monitor == "heldout_compat_f1_miou":
                monitor_val, evaluated = hm["compat_f1_miou"], True
        is_best = False
        if evaluated:
            is_best, stop = stopper.update(epoch, monitor_val)
            rec["is_best"] = is_best
            if stop:
                stop_reason = "early_stopping"
        rec["t_epoch_s"] = round(time.time() - t_ep, 1)
        _append_jsonl(ep_path, rec)
        _log(f"seed {seed} epoch {epoch}: train {rec['train_loss']} heldout {rec['heldout_loss']} "
             f"monitor {monitor_val} best {stopper.best}@{stopper.best_epoch}")
        # A new best is always checkpointed, so ckpt_dir/best never runs ahead of the latest
        # checkpoint and can be rebuilt from it after a crash (_reconcile_best).
        if ((epoch + 1) % t.checkpoint.every_epochs == 0 or stopper.stopped or epoch == t.epochs - 1
                or (is_best and t.checkpoint.keep_best)):
            save_checkpoint(ckpt_dir, epoch, mdl.peft_lm, opt, scaler, sched, stopper,
                            extra={"opt_step": opt_step, "oom_strikes": oom_strikes},
                            keep_last=t.checkpoint.keep_last)
        if is_best and t.checkpoint.keep_best:
            save_best(ckpt_dir, mdl.peft_lm, epoch, monitor_val)
        if stopper.stopped:
            break

    best_src = os.path.join(ckpt_dir, "best")
    have_best = (t.checkpoint.keep_best and stopper.best_epoch is not None
                 and os.path.isdir(best_src) and _read_best_epoch(best_src) == stopper.best_epoch)
    adapter_is_last = not have_best
    if adapter_is_last:                      # keep_best off, or no eval ever improved
        best_src = save_best(ckpt_dir, mdl.peft_lm, epoch, None)
    best_out = os.path.join(seed_run, "best_adapter")
    _rm_dir(best_out)
    export_adapter_fp16(best_src, best_out)
    result = {"seed": seed,
              "best_epoch": epoch if adapter_is_last else stopper.best_epoch,
              "best_monitor": None if adapter_is_last else stopper.best,
              "adapter_is_last": adapter_is_last,
              "monitor_best_epoch": stopper.best_epoch, "monitor_best": stopper.best,
              "stopped_epoch": epoch, "stop_reason": stop_reason, "adapter_path": best_out,
              "oom_skipped_keys": sorted(k for k, n in oom_strikes.items() if n >= OOM_SKIP_AFTER)}
    _write_json(done_path, result)
    mdl.close()
    return result


def train(cfg: TrainConfig, run_dir: str) -> dict:
    """All seeds sequentially; writes run_dir/metrics.json (la.train_metrics/1) and returns it."""
    from la.train.dataset import pool_counts
    data = _load_data(cfg)
    _write_json(os.path.join(run_dir, "train", "pool.json"),
                {"train_pool": pool_counts(data.train_pool), "n_train": len(data.train_pool),
                 "heldout_loss": pool_counts(data.heldout_loss), "heldout_gen": pool_counts(data.heldout_gen),
                 "weights": dict(cfg.data.datasets), "max_train_samples": cfg.data.max_train_samples})
    results = []
    for seed in cfg.train.seeds:
        results.append(_train_seed(cfg, run_dir, int(seed), data))
    metrics = {"schema": TRAIN_METRICS_SCHEMA, "run_id": _run_id(run_dir), "seeds": results,
               "summary": summarize_seeds(results), "monitor": cfg.train.early_stopping.monitor}
    _write_json(os.path.join(run_dir, "metrics.json"), metrics)
    return metrics


def sanity_gate(cfg: TrainConfig, run_dir: str, n: int = 50) -> dict:
    """Base-model NTP/MTP losses on held-out samples with our block layout (training.md §4).

    Also scores both end-block styles, so open question 2 of training.md §9 can be settled.
    A large MTP/NTP gap means our layout disagrees with NVIDIA's (unreleased) collator.
    """
    import torch
    from la.train.dataset import sample_rng
    data = _load_data(cfg)
    mdl = _Model(cfg, seed=0, attach=False)
    res: dict[str, Any] = {"n_requested": n}
    try:
        for style in ("im_end", "null"):
            b = _builder(cfg, mdl.handle)
            b.end_style = style
            outs = []
            with torch.no_grad():
                for key in data.heldout_loss[:n]:
                    item = b.build(data.samples[key], cfg.train.box_order, sample_rng(0, -1, *key))
                    if item is not None:
                        outs.append(mdl.loss(item))
            res[f"end_{style}"] = _mean_loss(outs)
    finally:
        mdl.close()
    main = res["end_im_end"]
    ntp, mtp = main["ntp"], main["mtp"]
    res["mtp_over_ntp"] = (mtp / ntp) if ntp else None
    # Released training logs a mixed loss of ~0.33 (training.md §1.3); a base-model MTP loss
    # far above 1 means the reconstructed block layout is wrong.
    res["pass"] = bool(mtp is not None and math.isfinite(mtp) and mtp <= 1.0)
    ends = {s: res[f"end_{s}"]["mtp_by_kind"].get("end") for s in ("im_end", "null")}
    res["end_block_loss"] = ends
    _write_json(os.path.join(run_dir, "train", "sanity_gate.json"), res)
    return res


def smoke(cfg: TrainConfig, run_dir: str, n_samples: int = 8, steps: int = 20,
          lengths: Sequence[int] = (2048, 8192)) -> dict:
    """training.md §7 smoke: VRAM, s/step, GradScaler, efficient SDPA kernel, step-0 loss,
    adapter save/reload round trip. Writes train/smoke.json."""
    import torch
    from la.train.dataset import epoch_order, sample_rng
    from la.train.lora import (load_adapter_weights, lora_disabled, lora_dropout_off,
                               save_adapter, trainable_parameters)
    data = _load_data(cfg)
    mdl = _Model(cfg, seed=0)
    t = cfg.train
    keys = epoch_order(data.train_pool, 0, 0)[:n_samples]
    out: dict[str, Any] = {"n_samples": len(keys), "steps": steps, "by_length": {}}
    try:
        from transformers import AutoProcessor
        for target in lengths:
            limit = max(1024, 4 * (int(target) - 768))        # ~4 patches per LLM token
            proc = AutoProcessor.from_pretrained(cfg.model.dir, trust_remote_code=True, in_token_limit=limit)
            proc.image_processor.in_token_limit = limit
            mdl.handle.processor = proc
            builder = _builder(cfg, mdl.handle)
            builder.max_seq_len = max(int(target) * 2, t.max_seq_len)
            items = [builder.build(data.samples[k], t.box_order, sample_rng(0, 0, *k)) for k in keys]
            items = [i for i in items if i is not None]
            params = [p for _, p in trainable_parameters(mdl.peft_lm)]
            opt = torch.optim.AdamW(params, lr=t.optim.lr)
            scaler = torch.amp.GradScaler(mdl.device_type, enabled=mdl.amp)
            rec: dict[str, Any] = {"in_token_limit": limit, "seq_lens": [len(i.seq.input_ids) for i in items]}
            with torch.no_grad(), lora_dropout_off(mdl.peft_lm):
                base = float(_with(lora_disabled(mdl.peft_lm), lambda: mdl.loss(items[0])).loss)
                step0 = float(mdl.loss(items[0]).loss)
            rec.update(base_loss=base, step0_loss=step0, step0_matches_base=abs(base - step0) < 1e-3)
            try:
                from torch.nn.attention import SDPBackend, sdpa_kernel
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                    mdl.loss(items[0]).loss.backward()
                opt.zero_grad(set_to_none=True)
                rec["efficient_kernel_ok"] = True
            except Exception as e:                       # noqa: BLE001
                opt.zero_grad(set_to_none=True)
                rec["efficient_kernel_ok"] = False
                rec["efficient_kernel_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            steps_log = []
            for s in range(steps):
                torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                it = items[s % len(items)]
                o = mdl.loss(it)
                scaler.scale(o.loss).backward()
                scaler.unscale_(opt)
                gn = float(torch.nn.utils.clip_grad_norm_(params, t.max_grad_norm))
                sc = float(scaler.get_scale()) if mdl.amp else 1.0
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                steps_log.append({"loss": float(o.loss), "ntp": o.ntp, "mtp": o.mtp, "grad_norm": gn,
                                  "scale": sc, "skipped": mdl.amp and float(scaler.get_scale()) < sc,
                                  "seq_len": len(it.seq.input_ids), "t_step_s": time.time() - t0,
                                  "peak_mb": torch.cuda.max_memory_allocated() / 2**20})
            rec["steps"] = steps_log
            rec["t_step_mean_s"] = statistics.fmean(x["t_step_s"] for x in steps_log[2:] or steps_log)
            rec["peak_mb_max"] = max(x["peak_mb"] for x in steps_log)
            rec["skip_rate"] = sum(x["skipped"] for x in steps_log) / len(steps_log)
            tmp = os.path.join(run_dir, "train", "smoke_adapter")
            with torch.no_grad(), lora_dropout_off(mdl.peft_lm):
                before = float(mdl.loss(items[0]).loss)
                save_adapter(mdl.peft_lm, tmp)
                for p in params:
                    p.add_(0.01)
                load_adapter_weights(mdl.peft_lm, tmp)
                after = float(mdl.loss(items[0]).loss)
            rec.update(reload_loss_before=before, reload_loss_after=after,
                       reload_matches=abs(before - after) < 1e-3)
            out["by_length"][str(target)] = rec
            _log(f"smoke L~{target}: {json.dumps({k: v for k, v in rec.items() if k != 'steps'}, default=str)}")
    except Exception:
        out["error"] = traceback.format_exc()[-3000:]
        raise
    finally:
        _write_json(os.path.join(run_dir, "train", "smoke.json"), out)
        mdl.close()
    return out


def _with(cm: Any, fn: Any) -> Any:
    with cm:
        return fn()


def estimate(cfg: TrainConfig, n_train: Optional[int] = None, s_per_sample: Optional[float] = None,
             s_per_gen: float = 15.0) -> dict:
    """Rough wall time before launching (project rule: announce jobs > 30 min).

    Without a measured s/sample (from train/smoke.json) it uses training.md §7: 1.5-2.5 s.
    """
    t = cfg.train
    n = n_train if n_train is not None else (cfg.data.max_train_samples or 7500)
    lo, hi = (s_per_sample, s_per_sample) if s_per_sample else (1.5, 2.5)
    n_loss = cfg.data.heldout_loss_samples or 0
    n_gen_evals = t.epochs // t.eval.gen_every_epochs + int(t.epochs % t.eval.gen_every_epochs != 0)
    gens = n_gen_evals * cfg.data.heldout_gen_subset * len(t.eval.gen_modes) \
        * (int(t.eval.gen_greedy) + len(t.eval.gen_seeds))
    n_loss_evals = t.epochs // t.eval.loss_every_epochs
    # Training work does not depend on the eval cadence; held-out loss is forward only (~1/3).
    per_seed = [(t.epochs * n * s + n_loss_evals * n_loss * s / 3 + gens * s_per_gen) / 3600
                for s in (lo, hi)]
    return {"n_train_per_epoch": n, "epochs_max": t.epochs, "seeds": len(t.seeds),
            "est_hours_per_seed_max": {"low": round(per_seed[0], 1), "high": round(per_seed[1], 1)},
            "est_hours_total_max": {"low": round(per_seed[0] * len(t.seeds), 1),
                                    "high": round(per_seed[1] * len(t.seeds), 1)},
            "est_peak_vram_gb": 13.0 if t.max_seq_len > 4096 else 11.0,
            "assumptions": "s/sample from smoke.json if given, else 1.5-2.5 s (training.md §7); "
                           f"{s_per_gen:.0f} s per held-out generation; early stopping usually ends sooner"}
