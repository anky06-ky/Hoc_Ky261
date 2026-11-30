"""Eval config: YAML -> dataclasses, validation, env expansion, run expansion (SPEC §6.1).

No torch import here (SPEC §0.1 rule 6). The decoding blocks `penalty` and `verify` are
converted into owner E's `PenaltyCfg` / `VerifyCfg` only when they are set, so configs
without them never import `la.decoding`.
"""
from __future__ import annotations

import dataclasses
import math
import os
import re
import sys
import types
import typing
import warnings
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import yaml

from la.schemas import GenParams, Mode

MODES: tuple[str, ...] = ("fast", "hybrid", "slow")
PHASES: tuple[str, ...] = ("P0", "P1", "P2", "P3", "P4")
DTYPES: tuple[str, ...] = ("float16", "float32")
SUBSET_TIERS: tuple[str, ...] = ("mini", "bal", "dev", "full", "heldout", "test", "train")
PROMPT_STYLES: tuple[str, ...] = ("eval_code", "readme")
ORDERS: tuple[str, ...] = ("sample_major", "run_major")
LOOPS: tuple[str, ...] = ("stock", "instrumented")
OVERRIDABLE_GEN_KEYS: tuple[str, ...] = (
    "temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens", "keep_k_avg")
DEFAULT_DATASETS: tuple[str, ...] = ("SROIE", "HierText", "DocLayNet", "Dense200", "COCO")

_NAME_RE = re.compile(r"^[a-z0-9_]+$")
# C's split subsets: split:<source>:<split>[:<seed>] (la.data.registry.resolve_subset).
_SPLIT_SUBSET_RE = re.compile(r"^split:[a-z_]+:(train|heldout|test)(:\d+)?$")
_UNRESOLVED_RE = re.compile(r"\$(\{[A-Za-z_][A-Za-z0-9_]*\}|[A-Za-z_][A-Za-z0-9_]*)")


def default_iou_thrs() -> tuple[float, ...]:
    """SPEC §2.3: 0.5:0.05:0.95 built without float accumulation."""
    return tuple(round(0.5 + 0.05 * i, 2) for i in range(10))


# --- dataclasses (mirror the YAML exactly) -----------------------------------------------

@dataclass
class PatchesCfg:
    vit_sdpa: bool = True
    slice_lm_head: bool = True
    share_rope: bool = True
    fp32_residual: bool = False
    fp32_mlp_layers: tuple[int, ...] = ()


@dataclass
class ModelCfg:
    dir: Optional[str] = None                 # None -> $LA_MODEL_DIR
    dtype: str = "float16"
    in_token_limit: Optional[int] = None
    adapter: Optional[str] = None
    patches: PatchesCfg = field(default_factory=PatchesCfg)
    gpu_budget_gb: Optional[float] = None     # set -> partial CPU offload (la.offload); also
                                              # set runtime.min_free_vram_gb to about this value


@dataclass
class DataCfg:
    datasets: tuple[str, ...] = DEFAULT_DATASETS
    subset: str = "dev"
    limit: Optional[int] = None
    prompt_style: str = "eval_code"
    short_side: dict[str, int] = field(default_factory=lambda: {"COCO": 840})


@dataclass
class GenerationCfg:
    modes: tuple[str, ...] = MODES
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    # per-mode sampling seeds replacing `seeds` for that mode, e.g. {slow: []} = slow greedy only
    mode_seeds: dict[str, tuple[int, ...]] = field(default_factory=dict)
    greedy: bool = True
    passes: int = 1
    greedy_passes: int = 1
    temperature: float = 0.7
    top_p: Optional[float] = 0.9
    top_k: Optional[int] = None
    repetition_penalty: float = 1.1
    max_new_tokens: int = 8192
    keep_k_avg: int = 4


@dataclass
class VariantCfg:
    name: str = "stock"
    modes: Optional[tuple[str, ...]] = None
    generation_overrides: dict[str, Any] = field(default_factory=dict)
    loop: str = "stock"
    penalty: Optional[Any] = None             # la.decoding.PenaltyCfg (or raw dict if E is absent)
    verify: Optional[Any] = None              # la.decoding.VerifyCfg (or raw dict if E is absent)


@dataclass
class DecodingCfg:
    variants: tuple[VariantCfg, ...] = (VariantCfg(),)


@dataclass
class MetricsCfg:
    iou_thrs: Optional[tuple[float, ...]] = None

    def thrs(self) -> tuple[float, ...]:
        return self.iou_thrs if self.iou_thrs is not None else default_iou_thrs()


@dataclass
class RuntimeCfg:
    device: str = "cuda"
    order: str = "sample_major"
    min_free_vram_gb: float = 11.0
    wait_free_vram_max_min: float = 60.0
    vram_poll_s: float = 30.0        # the weights wait in RAM, so a short poll grabs a freed GPU fast
    reserve_vram_gb: float = 0.0     # >0: reserve this much right after the load (see la.runner.gpu)
    resume: bool = True
    cache_vision: bool = False
    save_history: bool = False
    calibration: Optional[str] = None


@dataclass
class EvalConfig:
    job: str
    phase: str
    model: ModelCfg = field(default_factory=ModelCfg)
    data: DataCfg = field(default_factory=DataCfg)
    generation: GenerationCfg = field(default_factory=GenerationCfg)
    decoding: DecodingCfg = field(default_factory=DecodingCfg)
    metrics: MetricsCfg = field(default_factory=MetricsCfg)
    runtime: RuntimeCfg = field(default_factory=RuntimeCfg)


@dataclass(frozen=True)
class RunSpec:
    mode: Mode
    variant: str
    seed: Optional[int]
    greedy: bool
    pass_idx: int
    gen: GenParams

    def to_json(self) -> dict:
        return {"mode": self.mode, "variant": self.variant, "seed": self.seed,
                "greedy": self.greedy, "pass_idx": self.pass_idx, "gen": self.gen.to_json()}


# --- generic strict builder -------------------------------------------------------------

def _expand_env(obj: Any, path: str = "") -> Any:
    if isinstance(obj, str):
        out = os.path.expandvars(obj)
        m = _UNRESOLVED_RE.search(out)
        if m:
            raise ValueError(f"{path or '<root>'}: unresolved environment variable {m.group(0)}")
        return out
    if isinstance(obj, dict):
        return {k: _expand_env(v, f"{path}.{k}" if path else str(k)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    return obj


expand_env = _expand_env   # public name (used by la.train.loop for TrainConfig)


def build_dataclass(cls: type, data: Any, path: str = "") -> Any:
    """Build dataclass `cls` from a dict. Unknown keys and wrong types raise ValueError."""
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"{path or cls.__name__}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls, globalns=vars(sys.modules[cls.__module__]))
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ValueError(f"{path or cls.__name__}: unknown key(s) {unknown}")
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        sub = f"{path}.{f.name}" if path else f.name
        if f.name in data:
            kwargs[f.name] = _convert(hints[f.name], data[f.name], sub)
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:  # type: ignore[misc]
            raise ValueError(f"{sub}: required key missing")
    return cls(**kwargs)


def _convert(tp: Any, v: Any, path: str) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if tp is Any:
        return v
    if origin in (typing.Union, types.UnionType):
        if v is None:
            if type(None) in args:
                return None
            raise ValueError(f"{path}: null not allowed")
        non_none = [a for a in args if a is not type(None)]
        errors = []
        for a in non_none:
            try:
                return _convert(a, v, path)
            except ValueError as e:
                errors.append(str(e))
        raise ValueError("; ".join(errors))
    if v is None:
        raise ValueError(f"{path}: null not allowed")
    if origin is Literal:
        if v not in args:
            raise ValueError(f"{path}: {v!r} not in {list(args)}")
        return v
    if dataclasses.is_dataclass(tp):
        return build_dataclass(tp, v, path)
    if origin is tuple or origin is list:
        if not isinstance(v, (list, tuple)):
            raise ValueError(f"{path}: expected a list, got {type(v).__name__}")
        elem = args[0] if args else Any
        items = [_convert(elem, x, f"{path}[{i}]") for i, x in enumerate(v)]
        return tuple(items) if origin is tuple else items
    if origin is dict:
        if not isinstance(v, dict):
            raise ValueError(f"{path}: expected a mapping, got {type(v).__name__}")
        vt = args[1] if args else Any
        return {k: _convert(vt, x, f"{path}.{k}") for k, x in v.items()}
    if tp is bool:
        if not isinstance(v, bool):
            raise ValueError(f"{path}: expected true/false, got {v!r}")
        return v
    if tp is int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"{path}: expected an integer, got {v!r}")
        return v
    if tp is float:
        if isinstance(v, bool):
            raise ValueError(f"{path}: expected a number, got {v!r}")
        if isinstance(v, (int, float)):
            if math.isnan(v):
                raise ValueError(f"{path}: NaN is not allowed")
            return float(v)
        if isinstance(v, str) and v.strip().lower() in ("inf", "+inf", ".inf", "infinity"):
            return float("inf")
        raise ValueError(f"{path}: expected a number, got {v!r}")
    if tp is str:
        if not isinstance(v, str):
            raise ValueError(f"{path}: expected a string, got {v!r}")
        return v
    return v


# --- loading and validation -------------------------------------------------------------

def load_config(path: str) -> EvalConfig:
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return config_from_dict(raw)


def config_from_dict(raw: Any) -> EvalConfig:
    if not isinstance(raw, dict):
        raise ValueError("config: top level must be a mapping")
    raw = _expand_env(raw)
    cfg = build_dataclass(EvalConfig, raw)
    _resolve_and_validate(cfg)
    return cfg


def _check_in(value: Any, allowed: tuple, path: str) -> None:
    if value not in allowed:
        raise ValueError(f"{path}: {value!r} not in {list(allowed)}")


def _resolve_and_validate(cfg: EvalConfig) -> None:
    if not _NAME_RE.match(cfg.job):
        raise ValueError(f"job: {cfg.job!r} must match [a-z0-9_]+")
    _check_in(cfg.phase, PHASES, "phase")

    m = cfg.model
    if m.dir is None:
        env = os.environ.get("LA_MODEL_DIR")
        if not env:
            raise ValueError("model.dir: not set and $LA_MODEL_DIR is unset")
        m.dir = env
    if m.dtype in ("bfloat16", "bf16"):
        raise ValueError("model.dtype: bfloat16 is not supported on Turing (sm_75)")
    _check_in(m.dtype, DTYPES, "model.dtype")
    if m.in_token_limit is not None and m.in_token_limit <= 0:
        raise ValueError("model.in_token_limit: must be > 0")
    if m.patches.fp32_mlp_layers and not m.patches.fp32_residual:
        raise ValueError("model.patches.fp32_mlp_layers requires fp32_residual: true")

    d = cfg.data
    if not d.datasets:
        raise ValueError("data.datasets: empty")
    if len(set(d.datasets)) != len(d.datasets):
        raise ValueError("data.datasets: duplicates")
    if not (d.subset in SUBSET_TIERS or (d.subset.startswith("file:") and len(d.subset) > 5)
            or _SPLIT_SUBSET_RE.match(d.subset)):
        raise ValueError(f"data.subset: {d.subset!r} not in {list(SUBSET_TIERS)}, file:<path> "
                         "or split:<source>:<split>[:<seed>]")
    if d.limit is not None and d.limit <= 0:
        raise ValueError("data.limit: must be > 0")
    _check_in(d.prompt_style, PROMPT_STYLES, "data.prompt_style")
    known = _known_datasets()
    for k, v in d.short_side.items():
        if k not in known:
            raise ValueError(f"data.short_side: unknown dataset {k!r} (known: {sorted(known)})")
        if v <= 0:
            raise ValueError(f"data.short_side.{k}: must be > 0")

    g = cfg.generation
    if not g.modes:
        raise ValueError("generation.modes: empty")
    for mode in g.modes:
        _check_in(mode, MODES, "generation.modes")
    if len(set(g.modes)) != len(g.modes):
        raise ValueError("generation.modes: duplicates")
    if len(set(g.seeds)) != len(g.seeds):
        raise ValueError("generation.seeds: duplicates")
    if any(s < 0 for s in g.seeds):
        raise ValueError("generation.seeds: must be >= 0")
    for mode, seeds in g.mode_seeds.items():
        if mode not in g.modes:
            raise ValueError(f"generation.mode_seeds.{mode}: not in generation.modes")
        if len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
            raise ValueError(f"generation.mode_seeds.{mode}: duplicates or negative seeds")
        if not seeds and not g.greedy:
            raise ValueError(f"generation.mode_seeds.{mode}: no seeds and greedy: false gives no runs")
    if g.passes < 1 or g.greedy_passes < 1:
        raise ValueError("generation.passes and greedy_passes must be >= 1")
    if not g.seeds and not g.greedy:
        raise ValueError("generation: no seeds and greedy: false gives no runs")
    if not math.isfinite(g.temperature):
        raise ValueError("generation.temperature: must be finite")
    if g.seeds and g.temperature <= 0:
        raise ValueError("generation.temperature: must be > 0 for sampling seeds; "
                         "use greedy: true for temperature 0")
    _validate_gen_values(g.top_p, g.top_k, g.repetition_penalty, g.max_new_tokens,
                         g.keep_k_avg, "generation")

    if not cfg.decoding.variants:
        raise ValueError("decoding.variants: empty")
    seen: set[str] = set()
    for i, v in enumerate(cfg.decoding.variants):
        p = f"decoding.variants[{i}]"
        if not _NAME_RE.match(v.name):
            raise ValueError(f"{p}.name: {v.name!r} must match [a-z0-9_]+")
        if v.name in seen:
            raise ValueError(f"{p}.name: duplicate variant {v.name!r}")
        seen.add(v.name)
        if v.modes is not None:
            if not v.modes:
                raise ValueError(f"{p}.modes: empty (use null for all modes)")
            for mode in v.modes:
                if mode not in g.modes:
                    raise ValueError(f"{p}.modes: {mode!r} not in generation.modes")
        _check_in(v.loop, LOOPS, f"{p}.loop")
        _validate_overrides(v.generation_overrides, f"{p}.generation_overrides")
        merged = {k: getattr(g, k) for k in OVERRIDABLE_GEN_KEYS}
        merged.update(v.generation_overrides)
        _validate_gen_values(merged["top_p"], merged["top_k"], merged["repetition_penalty"],
                             merged["max_new_tokens"], merged["keep_k_avg"],
                             f"{p}.generation_overrides")
        if v.verify is not None and v.loop != "instrumented":
            raise ValueError(f"{p}.verify requires loop: instrumented")
        if v.verify is not None and "slow" in (v.modes or g.modes):
            raise ValueError(f"{p}.verify: only modes fast/hybrid (set {p}.modes)")
        v.penalty = _decoding_block("PenaltyCfg", v.penalty, f"{p}.penalty")
        v.verify = _decoding_block("VerifyCfg", v.verify, f"{p}.verify")
        rule = (v.verify.get("accept_rule") if isinstance(v.verify, dict)
                else getattr(v.verify, "accept_rule", None))
        if rule == "argmax" and g.seeds:
            # argmax acceptance keeps a draft whenever it equals the AR mode, so sampled runs
            # decode near-greedily and are not comparable to sampled slow/fast/hybrid.
            raise ValueError(f"{p}.verify.accept_rule: argmax is only valid for greedy runs; "
                             "use speculative with sampling seeds (or generation.seeds: [])")

    if cfg.metrics.iou_thrs is not None:
        t = cfg.metrics.iou_thrs
        if not t or any(not 0 < x <= 1 for x in t):
            raise ValueError("metrics.iou_thrs: values must be in (0, 1]")
        if any(b <= a for a, b in zip(t, t[1:])):
            raise ValueError("metrics.iou_thrs: must be strictly increasing (no duplicates)")

    r = cfg.runtime
    _check_in(r.order, ORDERS, "runtime.order")
    if r.min_free_vram_gb < 0 or r.wait_free_vram_max_min < 0:
        raise ValueError("runtime: VRAM wait settings must be >= 0")
    if not math.isfinite(r.min_free_vram_gb):
        raise ValueError("runtime.min_free_vram_gb: must be finite")
    if not r.vram_poll_s > 0 or r.reserve_vram_gb < 0:
        raise ValueError("runtime: vram_poll_s > 0 and reserve_vram_gb >= 0")


def _known_datasets() -> set[str]:
    try:
        from la.data.registry import DATASETS  # owner C; no torch
        return set(DATASETS)
    except ImportError:
        return set(DEFAULT_DATASETS)


def _validate_gen_values(top_p: Any, top_k: Any, rp: Any, max_new: Any, keep_k: Any,
                         path: str) -> None:
    if top_p is not None and not 0 < top_p <= 1:   # also rejects NaN
        raise ValueError(f"{path}.top_p: must be in (0, 1]")
    if top_k is not None and top_k < 1:
        raise ValueError(f"{path}.top_k: must be >= 1")
    if not (math.isfinite(rp) and rp > 0):
        raise ValueError(f"{path}.repetition_penalty: must be > 0 and finite")
    if max_new < 1:
        raise ValueError(f"{path}.max_new_tokens: must be >= 1")
    if keep_k < 1:
        raise ValueError(f"{path}.keep_k_avg: must be >= 1")


def _validate_overrides(ov: dict, path: str) -> None:
    hints = typing.get_type_hints(GenerationCfg)
    for k, v in list(ov.items()):
        if k not in OVERRIDABLE_GEN_KEYS:
            raise ValueError(f"{path}: unknown key {k!r} (allowed: {list(OVERRIDABLE_GEN_KEYS)})")
        ov[k] = _convert(hints[k], v, f"{path}.{k}")
    if "temperature" in ov and not (math.isfinite(ov["temperature"]) and ov["temperature"] > 0):
        raise ValueError(f"{path}.temperature: must be > 0 (greedy runs come from generation.greedy)")


def _decoding_block(cls_name: str, block: Any, path: str) -> Any:
    """Convert a penalty/verify mapping into E's dataclass; keep the dict if E is not there."""
    if block is None or not isinstance(block, dict):
        return block
    try:
        import la.decoding as dec  # owner E; imported only when the block is set
        cls = getattr(dec, cls_name)
    except (ImportError, AttributeError) as e:
        warnings.warn(f"{path}: la.decoding.{cls_name} unavailable ({e}); kept as a raw mapping",
                      stacklevel=3)
        return dict(block)
    if hasattr(cls, "from_dict"):          # E's own validation (unknown keys, ranges)
        try:
            return cls.from_dict(block)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{path}: {e}") from e
    return build_dataclass(cls, block, path)


# --- outputs ----------------------------------------------------------------------------

def _plain(obj: Any) -> Any:
    if hasattr(obj, "to_dict") and not isinstance(obj, (type, dict)):
        return _plain(obj.to_dict())       # E's PenaltyCfg / VerifyCfg
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    return obj


def resolved_dict(cfg: EvalConfig) -> dict:
    """Fully resolved config (env expanded, defaults filled); written as config.yaml."""
    d = _plain(cfg)
    if d["metrics"]["iou_thrs"] is None:
        d["metrics"]["iou_thrs"] = list(default_iou_thrs())
    return d


def dump_yaml(d: dict) -> str:
    return yaml.safe_dump(d, sort_keys=False, allow_unicode=True, default_flow_style=None)


def expand_runs(cfg: EvalConfig) -> list[RunSpec]:
    """Every (variant, mode) gets seeds x passes sampling runs plus greedy_passes greedy runs.

    Variant overrides apply last; greedy runs then force temperature=0 (SPEC §0.1 rule 5).
    """
    g = cfg.generation
    runs: list[RunSpec] = []
    for v in cfg.decoding.variants:
        modes = v.modes if v.modes is not None else g.modes
        for mode in modes:
            base = dict(temperature=g.temperature, top_p=g.top_p, top_k=g.top_k,
                        repetition_penalty=g.repetition_penalty,
                        max_new_tokens=g.max_new_tokens, keep_k_avg=g.keep_k_avg)
            base.update(v.generation_overrides)
            for seed in g.mode_seeds.get(mode, g.seeds):
                for p in range(g.passes):
                    runs.append(RunSpec(mode=mode, variant=v.name, seed=seed, greedy=False,
                                        pass_idx=p, gen=GenParams(mode=mode, **base)))
            if g.greedy:
                greedy_kw = dict(base, temperature=0.0)
                for p in range(g.greedy_passes):
                    runs.append(RunSpec(mode=mode, variant=v.name, seed=None, greedy=True,
                                        pass_idx=p, gen=GenParams(mode=mode, **greedy_kw)))
    return runs


def variants_by_name(cfg: EvalConfig) -> dict[str, VariantCfg]:
    return {v.name: v for v in cfg.decoding.variants}


def _main(argv: list[str] | None = None) -> int:
    """`python -m la.config CONFIG [--field job]`: validate a config, print one field."""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m la.config")
    ap.add_argument("config")
    ap.add_argument("--field", default=None, help="dotted path to print, e.g. job")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.field is None:
        print(dump_yaml(resolved_dict(cfg)), end="")
        return 0
    cur: Any = resolved_dict(cfg)
    for part in a.field.split("."):
        cur = cur[part]
    print(cur)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
