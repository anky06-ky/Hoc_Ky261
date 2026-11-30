#!/usr/bin/env python
"""P0 smoke test (SPEC §4.7): 5 images x {fast, hybrid, slow}, greedy, on the Turing GPU.

Steps (all logged to <run_dir>/smoke.json, rewritten after every step):
  1. backend report, tokenizer facts, lm_head tying, weight load time
  2. patched fp16 run per image x mode (PredRecord each)
  3. patch identity: unpatched vs patched fp16 on the smallest image (<= 1024 px)
  4. fp16 vs fp32 (only with >= 18 GB free after the fp16 model is released)
  5. overflow probes on 2 OCR images
  6. box overlays of image 1 in viz/ (check x1,y1,x2,y2 by eye; GT in green)
  7. calibration.json (SPEC §6.5)

Usage:
  python scripts/smoke_test.py --config configs/smoke.yaml [--images P[::task[::cat1,cat2]] ...]
                               [--skip-fp32] [--run-dir DIR] [--dry-run]
Run it in tmux (jobs > 10 min). --dry-run resolves images and prompts without
touching torch or the GPU.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import re
import socket
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from la.parse import parse_answer  # noqa: E402
from la.prompts import build_prompt  # noqa: E402
from la.schemas import (PRED_SCHEMA, VRAM, GenParams, ParseResult, PredItem,  # noqa: E402
                        PredRecord, Timing)

MODES = ("fast", "hybrid", "slow")
SMOKE_SCHEMA = "la.smoke/1"
CALIB_SCHEMA = "la.calib/1"


def log(msg: str) -> None:
    print(f"[smoke {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# --- config ------------------------------------------------------------------------------------

def _expand(obj: Any, path: str = "") -> Any:
    if isinstance(obj, dict):
        return {k: _expand(v, f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, str) and "$" in obj:
        out = os.path.expandvars(obj)
        if "$" in out:
            raise ValueError(f"unresolved environment variable in {path}: {obj!r} "
                             f"(source env/fitlab.env)")
        return out
    return obj


def load_smoke_config(path: str) -> dict:
    import yaml
    with open(path, encoding="utf-8") as fh:
        cfg = _expand(yaml.safe_load(fh))
    for key in ("model", "data", "generation", "smoke"):
        if key not in cfg:
            raise ValueError(f"{path}: missing section {key!r}")
    if cfg["model"].get("dtype", "float16") != "float16":
        raise ValueError("smoke.yaml: model.dtype must be float16 (fp32 is the step-4 reference)")
    return cfg


def gen_params(cfg: dict, mode: str, **override: Any) -> GenParams:
    g = cfg["generation"]
    kw = dict(mode=mode, temperature=float(g.get("temperature", 0.0)), top_p=g.get("top_p", 0.9),
              top_k=g.get("top_k"), repetition_penalty=float(g.get("repetition_penalty", 1.1)),
              max_new_tokens=int(g.get("max_new_tokens", 8192)),
              keep_k_avg=int(g.get("keep_k_avg", 4)))
    kw.update(override)
    gp = GenParams(**kw)
    if not gp.greedy:
        raise ValueError("the smoke test is greedy only: generation.temperature must be 0")
    return gp


# --- images --------------------------------------------------------------------------------------

@dataclass
class SmokeImage:
    dataset: str
    sample_id: str
    path: str
    task: str
    categories: tuple[str, ...]
    width: int
    height: int
    short_side: Optional[int] = None
    sample: Any = None                     # DatasetSample when it came from the registry
    prompt: str = ""
    gt_boxes: list = field(default_factory=list)


def parse_image_arg(spec: str) -> tuple[str, str, tuple[str, ...]]:
    """PATH[::TASK[::CAT1,CAT2]]; default task ocr with category 'text line'."""
    parts = spec.split("::")
    path = parts[0]
    task = parts[1] if len(parts) > 1 and parts[1] else "ocr"
    if len(parts) > 2 and parts[2]:
        cats = tuple(c.strip() for c in parts[2].split(",") if c.strip())
    else:
        cats = ("text line",) if task == "ocr" else ("person",)
    if task not in ("ocr", "detection", "layout", "pointing"):
        raise ValueError(f"--images {spec!r}: unknown task {task!r}")
    return path, task, cats


def cli_sample_id(index: int, path: str) -> str:
    return f"{index}:{os.path.basename(path)}"


def collect_images(cfg: dict, cli_images: list[str]) -> list[SmokeImage]:
    d = cfg["data"]
    style = d.get("prompt_style", "eval_code")
    n_max = int(d.get("n_images", 5))
    short = d.get("short_side") or {}
    out: list[SmokeImage] = []
    if cli_images:
        from PIL import Image
        for i, spec in enumerate(cli_images[:n_max]):
            path, task, cats = parse_image_arg(spec)
            with Image.open(path) as im:
                w, h = im.size
            # The index keeps (dataset, sample_id) unique when two paths share a basename.
            out.append(SmokeImage("cli", cli_sample_id(i, path), os.path.abspath(path), task,
                                  cats if task != "pointing" else cats[:1], w, h))
    else:
        try:
            from la.data.registry import load_dataset
        except ImportError as exc:
            raise SystemExit(f"la.data.registry is not available ({exc}); pass --images") from exc
        for name in d.get("datasets", []):
            if len(out) >= n_max:
                break
            try:
                samples = load_dataset(name, subset=d.get("subset", "mini"), limit=1)
            except Exception as exc:  # noqa: BLE001 - missing data is expected early on
                log(f"dataset {name}: skipped ({type(exc).__name__}: {exc})")
                continue
            if not samples:
                continue
            s = samples[0]
            cats = tuple(s.categories) if s.task != "pointing" else tuple(s.categories[:1])
            gt = [list(g.xyxy) for g in s.gt if g.kind == "box" and g.xyxy is not None]
            out.append(SmokeImage(s.dataset, s.sample_id, s.image_path, s.task, cats, s.width,
                                  s.height, short.get(s.dataset), sample=s, gt_boxes=gt))
    if not out:
        raise SystemExit("no smoke images: no dataset found under $DATA_DIR and no --images")
    for im in out:
        im.prompt = build_prompt(im.task, im.categories, style)  # type: ignore[arg-type]
    return out


def open_image(img: SmokeImage) -> Any:
    if img.sample is not None:
        from la.data.images import load_image
        return load_image(img.sample)
    from PIL import Image
    with Image.open(img.path) as raw:
        raw.load()
        im = raw.convert("RGB") if raw.mode != "RGBA" else raw
        if im.mode == "RGBA":                       # composite on white, like fetch_image
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[3])
            im = bg
        return im.copy()


# --- run dir / io ----------------------------------------------------------------------------------

def make_run_dir(arg: Optional[str]) -> str:
    if arg:
        os.makedirs(arg, exist_ok=True)
        return os.path.abspath(arg)
    try:
        from la.runner.rundir import create_run_dir
        return create_run_dir(job="smoke")
    except ImportError:
        host = socket.gethostname().split(".")[0]
        base = ROOT / "runs" / host
        base.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M")
        n = 1
        while True:
            p = base / (f"{stamp}_smoke" if n == 1 else f"{stamp}_smoke-{n}")
            try:
                p.mkdir()
                return str(p)
            except FileExistsError:
                n += 1


def write_json(path: str, obj: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def run_id_for(run_dir: str) -> str:
    p = Path(run_dir).resolve()
    return f"{p.parent.name}/{p.name}"


# --- comparisons ------------------------------------------------------------------------------------

def box_iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = lambda r: max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])  # noqa: E731
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def match_boxes(a: list[list[float]], b: list[list[float]]) -> list[float]:
    """Greedy one-to-one matching by descending IoU; returns IoUs (> 0) of matched pairs."""
    pairs = sorted(((box_iou(x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b)),
                   reverse=True)
    used_a: set[int] = set()
    used_b: set[int] = set()
    ious = []
    for iou, i, j in pairs:
        if iou <= 0:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        ious.append(iou)
    return ious


def compare_ids(a: list[int], b: list[int]) -> dict:
    prefix = 0
    for x, y in zip(a, b):
        if x != y:
            break
        prefix += 1
    return {"identical": a == b, "common_prefix": prefix, "len_a": len(a), "len_b": len(b),
            "prefix_agreement": prefix / max(len(a), len(b), 1)}


def boxes_of(items: list[PredItem]) -> list[list[float]]:
    return [list(it.xyxy) for it in items if it.kind == "box" and it.xyxy is not None]


# --- records ----------------------------------------------------------------------------------------

def make_record(run_id: str, img: SmokeImage, mode: str, inputs: Any, raw: Any,
                parsed: Optional[ParseResult], t_e2e: float, vram: Optional[VRAM],
                variant: str = "stock", error: Optional[str] = None) -> PredRecord:
    p = parsed or ParseResult(items=[], n_malformed=0, n_unlabeled=0, has_im_end=False, n_refs=0)
    timing = None
    if raw is not None and inputs is not None:
        timing = Timing(t_preprocess_s=inputs.t_preprocess_s, t_generate_s=raw.t_generate_s,
                        t_e2e_s=t_e2e, t_prefill_s=raw.t_prefill_s,
                        n_new_tokens=len(raw.new_token_ids))
    return PredRecord(
        schema=PRED_SCHEMA, run_id=run_id, dataset=img.dataset, sample_id=img.sample_id,
        mode=mode, variant=variant, seed=None, greedy=True, pass_idx=0, rng_seed=None,
        image_wh=(img.width, img.height),
        model_input_wh=inputs.model_input_wh if inputs is not None else (0, 0),
        n_visual_tokens=inputs.n_visual_tokens if inputs is not None else 0,
        prompt_len=inputs.prompt_len if inputs is not None else 0, prompt=img.prompt,
        raw_answer=raw.text if raw is not None else "",
        terminated=raw.terminated if raw is not None else "error",
        items=list(p.items),
        parse={"n_malformed": p.n_malformed, "n_unlabeled": p.n_unlabeled, "n_refs": p.n_refs,
               "has_im_end": p.has_im_end},
        timing=timing, vram=vram, decode_stats=raw.stats if raw is not None else None,
        error=error)


class Runner:
    """Runs one greedy generation with VRAM accounting and OOM capture."""

    def __init__(self, handle: Any, run_id: str) -> None:
        import torch
        self.torch = torch
        self.handle = handle
        self.run_id = run_id

    def prepare(self, img: SmokeImage, image: Any) -> Any:
        from la.model import prepare
        return prepare(self.handle, image, img.prompt, short_side=img.short_side)

    def run(self, img: SmokeImage, image: Any, gen: GenParams, inputs: Any = None,
            t_load: float = 0.0, variant: str = "stock") -> tuple[PredRecord, Any]:
        from la.model import StockDecoder
        torch = self.torch
        torch.cuda.empty_cache()
        free_before = torch.cuda.mem_get_info()[0] / 2**20
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        raw = parsed = None
        error = None
        try:
            if inputs is None:
                inputs = self.prepare(img, image)
            with StockDecoder() as dec:
                raw = dec.generate(self.handle, inputs, gen, None)
            parsed = parse_answer(raw.text, img.width, img.height)
        except torch.cuda.OutOfMemoryError as exc:
            error = f"OOM: {str(exc).splitlines()[0][:300]}"
            raw = parsed = None
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001 - record and continue, like the runner
            error = "".join(traceback.format_exception_only(type(exc), exc)).strip()[:500]
            log(traceback.format_exc())
            raw = parsed = None
        vram = VRAM(peak_alloc_mb=torch.cuda.max_memory_allocated() / 2**20,
                    peak_reserved_mb=torch.cuda.max_memory_reserved() / 2**20,
                    free_before_mb=free_before)
        rec = make_record(self.run_id, img, gen.mode, inputs, raw, parsed,
                          t_load + time.perf_counter() - t0, vram, variant, error)
        return rec, raw


# --- derived reports ----------------------------------------------------------------------------------

def calibration(records: list[PredRecord], hostname: str, dtype: str) -> dict:
    per_mode: dict[str, dict] = {}
    for mode in MODES:
        rs = [r for r in records if r.mode == mode and r.error is None and r.timing is not None]
        tok = sum(r.timing.n_new_tokens for r in rs)
        dec_t = sum(max(r.timing.t_generate_s - (r.timing.t_prefill_s or 0.0), 1e-6) for r in rs)
        pf = [r.timing.t_prefill_s / (r.n_visual_tokens / 1000.0) for r in rs
              if r.timing.t_prefill_s is not None and r.n_visual_tokens > 0]
        per_mode[mode] = {"tokens_per_s": tok / dec_t if rs else 0.0,
                          "prefill_s_per_1k_vis_tokens": sum(pf) / len(pf) if pf else 0.0,
                          "n_runs": len(rs)}
    peak: dict[int, float] = {}
    for r in records:
        if r.error is None and r.vram is not None and r.n_visual_tokens:
            peak[r.n_visual_tokens] = max(peak.get(r.n_visual_tokens, 0.0), r.vram.peak_alloc_mb)
    return {"schema": CALIB_SCHEMA, "hostname": hostname, "dtype": dtype,
            "per_mode": per_mode,
            "peak_vram_mb_vs_vis_tokens": [[n, mb] for n, mb in sorted(peak.items())],
            "created": datetime.now().astimezone().isoformat(timespec="seconds")}


def open_items(records: list[PredRecord], images: list[SmokeImage], none_text: str) -> dict:
    ok = [r for r in records if r.error is None]
    has_spaces = any(re.search(r">\s+<", r.raw_answer) for r in ok)
    cats = {(im.dataset, im.sample_id): im.categories for im in images}
    ocr = [r for r in ok if any(im.task == "ocr" and (im.dataset, im.sample_id) ==
                                (r.dataset, r.sample_id) for im in images)]
    ocr_text: Optional[bool] = None
    if ocr:
        ocr_text = any(it.label is not None and it.label not in cats[(r.dataset, r.sample_id)]
                       for r in ocr for it in r.items)
    multi = [r for r in ok if len(cats.get((r.dataset, r.sample_id), ())) > 1]
    if not multi:
        layout = "no multi-category image in this smoke set"
    else:
        unl = sum(r.parse["n_unlabeled"] for r in multi)
        refs = sum(r.parse["n_refs"] for r in multi)
        nones = sum(1 for r in multi for it in r.items if it.kind == "none")
        ex = multi[0].raw_answer[:300]
        layout = (f"{len(multi)} runs: n_refs={refs}, unlabeled items={unl}, "
                  f"<box>None</box> items={nones}; example: {ex!r}")
    return {"none_token_text": none_text, "answer_has_spaces": has_spaces,
            "ocr_emits_ref_text": ocr_text, "multi_category_layout": layout}


def draw_viz(image: Any, items: list[PredItem], gt: list, path: str, scale_wh: tuple) -> None:
    from PIL import ImageDraw
    im = image.convert("RGB").copy()
    # `image` may be clipped by the loader; items are in original pixels.
    sx, sy = im.size[0] / scale_wh[0], im.size[1] / scale_wh[1]
    d = ImageDraw.Draw(im)
    for b in gt:
        d.rectangle([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], outline=(0, 200, 0), width=2)
    for k, it in enumerate(items):
        if it.kind == "box" and it.xyxy is not None:
            x1, y1, x2, y2 = it.xyxy
            d.rectangle([min(x1, x2) * sx, min(y1, y2) * sy, max(x1, x2) * sx, max(y1, y2) * sy],
                        outline=(230, 0, 0), width=2)
            d.text((x1 * sx + 2, y1 * sy + 1), f"{k}:{(it.label or '')[:20]}", fill=(230, 0, 0))
        elif it.kind == "point" and it.xy is not None:
            x, y = it.xy[0] * sx, it.xy[1] * sy
            d.ellipse([x - 4, y - 4, x + 4, y + 4], outline=(0, 0, 230), width=2)
    im.save(path)


def free_mb_nvidia_smi() -> Optional[float]:
    """Free MB on GPU 0 from nvidia-smi; None when it cannot be read (never a guess)."""
    try:
        from la.runner.gpu import nvidia_smi_snapshot
        snap = nvidia_smi_snapshot()
        gpus = snap.get("gpus") or []
        free = gpus[0].get("free_mb") if gpus else None
        return float(free) if isinstance(free, (int, float)) else None
    except ImportError:
        import subprocess
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                                  "--format=csv,noheader,nounits"], capture_output=True,
                                 text=True, timeout=30, check=True).stdout
            return float(out.split()[0])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None


def free_mb(torch: Any) -> tuple[Optional[float], str]:
    """nvidia-smi reading, else torch.cuda.mem_get_info(); (None, source) if both fail."""
    v = free_mb_nvidia_smi()
    if v is not None:
        return v, "nvidia-smi"
    try:
        return torch.cuda.mem_get_info()[0] / 2**20, "torch.cuda.mem_get_info"
    except Exception:  # noqa: BLE001 - any failure means "unknown", which refuses below
        return None, "unavailable"


def summarize_probe_runs(stats: dict, records: list[PredRecord], flag_max: float) -> dict:
    """summarize_probes plus the probe runs' errors. ok is None (not True) when there is no
    probe data or a probe run failed: missing data must not pass acceptance."""
    from la.probes import summarize_probes
    out = dict(summarize_probes(stats, flag_max))
    errors = [{"image": f"{r.dataset}/{r.sample_id}", "error": r.error}
              for r in records if r.error is not None]
    out["errors"] = errors
    out["n_runs"] = len(records)
    if (not records or errors) and out["ok"] is not False:
        out["ok"] = None
    return out


def nvidia_smi_text() -> str:
    import subprocess
    try:
        return subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return f"nvidia-smi failed: {exc}\n"


# --- main ----------------------------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "smoke.yaml"))
    ap.add_argument("--images", nargs="*", default=[], help="PATH[::task[::cat1,cat2]]")
    ap.add_argument("--skip-fp32", action="store_true")
    ap.add_argument("--gpu-budget-gb", type=float, default=None,
                    help="offload decoder layers to CPU to fit this GPU budget (la.offload); "
                         "replaces the min_free_gb gate; timings are then not comparable")
    ap.add_argument("--reference-device", choices=["cuda", "cpu"], default="cuda",
                    help="where the fp32 reference runs; cpu also runs the patch identity "
                         "check in fp32 on CPU when step 3 had to skip it")
    ap.add_argument("--offload-reserve-gb", type=float, default=2.0,
                    help="part of the GPU budget kept for activations and KV cache")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--dry-run", action="store_true", help="resolve images/prompts only; no torch")
    args = ap.parse_args(argv)

    cfg = load_smoke_config(args.config)
    images = collect_images(cfg, args.images)
    modes = [m for m in cfg["generation"].get("modes", MODES) if m in MODES]
    for m in modes:
        gen_params(cfg, m)                                     # validate early
    if args.dry_run:
        for im in images:
            print(json.dumps({"dataset": im.dataset, "sample_id": im.sample_id, "task": im.task,
                              "wh": [im.width, im.height], "short_side": im.short_side,
                              "prompt": im.prompt}, ensure_ascii=False))
        print(f"modes={modes} model_dir={cfg['model']['dir']}")
        return 0

    import torch
    from la.model import load_model
    from la.turing import TuringPatches, unpatched
    from la.tokens import NONE_WORD
    sc = cfg["smoke"]
    if not torch.cuda.is_available():
        log("CUDA is not available; the smoke test needs the GPU")
        return 2
    run_dir = make_run_dir(args.run_dir)
    run_id = run_id_for(run_dir)
    hostname = socket.gethostname().split(".")[0]
    with open(os.path.join(run_dir, "nvidia_smi_start.txt"), "w") as fh:
        fh.write(nvidia_smi_text())
    free0, free_src = free_mb(torch)
    log(f"run dir {run_dir}; GPU free {free0} MB ({free_src})")
    if free0 is None:
        log("refusing: free GPU memory could not be read (shared GPU)")
        return 2
    budget = args.gpu_budget_gb
    if budget is not None:
        if free0 < (budget + 0.5) * 1024:
            log(f"refusing: {free0:.0f} MB free < budget {budget} GB + 0.5 GB margin")
            return 2
        log(f"offload mode: GPU budget {budget} GB (timings not comparable)")
    elif free0 < float(sc.get("min_free_gb", 11.0)) * 1024:
        log(f"refusing: {free0:.0f} MB free < {sc.get('min_free_gb')} GB (shared GPU); "
            f"use --gpu-budget-gb to run with partial offload")
        return 2

    smoke_path = os.path.join(run_dir, "smoke.json")
    smoke: dict[str, Any] = {
        "schema": SMOKE_SCHEMA, "run_id": run_id, "config": cfg,
        "env": {"hostname": hostname, "python": platform.python_version(),
                "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                "gpu_name": torch.cuda.get_device_name(0), "cmdline": " ".join(sys.argv),
                "gpu_free_mb_at_start": free0},
        "images": [{"dataset": im.dataset, "sample_id": im.sample_id, "task": im.task,
                    "wh": [im.width, im.height], "short_side": im.short_side,
                    "prompt": im.prompt} for im in images],
        "backend": {}, "tokenizer": {}, "runs": [], "patch_identity": {},
        "fp16_vs_fp32": "pending", "probes": {}, "open_items": {}, "acceptance": {}}

    def save() -> None:
        write_json(smoke_path, smoke)

    m = cfg["model"]
    patches = TuringPatches.from_any(m.get("patches"))

    # Step 1 ---------------------------------------------------------------------------------
    t0 = time.perf_counter()
    handle = load_model(m["dir"], "float16", patches=patches, in_token_limit=m.get("in_token_limit"),
                        gpu_budget_gb=budget, offload_reserve_gb=args.offload_reserve_gb)
    load_s = time.perf_counter() - t0
    tok = handle.tokenizer
    smoke["backend"] = dict(handle.backend_report, load_s=load_s,
                            in_token_limit=handle.in_token_limit,
                            vram_after_load_mb=torch.cuda.memory_allocated() / 2**20)
    smoke["tokenizer"] = {"class": type(tok).__name__, "is_fast": bool(getattr(tok, "is_fast", False)),
                          "decode_4064": tok.decode([NONE_WORD]),
                          "model_max_length": int(tok.model_max_length)}
    log(f"loaded in {load_s:.1f}s: {smoke['backend']}")
    save()

    # Step 2 ---------------------------------------------------------------------------------
    runner = Runner(handle, run_id)
    records: list[PredRecord] = []
    rec_by: dict[tuple[int, str], PredRecord] = {}     # (image index, mode)
    raws: dict[tuple[int, str], Any] = {}
    pil: dict[int, Any] = {}
    for idx, img in enumerate(images):
        t_load0 = time.perf_counter()
        try:
            image = open_image(img)
        except Exception as exc:  # noqa: BLE001
            log(f"image {img.path}: cannot open ({exc})")
            continue
        t_load = time.perf_counter() - t_load0
        pil[idx] = image
        try:
            inputs = runner.prepare(img, image)
        except Exception as exc:  # noqa: BLE001
            inputs = None
            log(f"prepare failed for {img.sample_id}: {exc}")
        for mode in modes:
            rec, raw = runner.run(img, image, gen_params(cfg, mode), inputs=inputs, t_load=t_load)
            records.append(rec)
            rec_by[(idx, mode)] = rec
            raws[(idx, mode)] = raw
            smoke["runs"].append(rec.to_json())
            log(f"[{idx}] {img.dataset}/{img.sample_id} {mode}: "
                f"{'ERROR ' + rec.error if rec.error else f'{len(rec.items)} items'}, "
                f"{rec.timing.n_new_tokens if rec.timing else 0} tok, "
                f"{rec.timing.t_generate_s if rec.timing else 0:.1f}s, "
                f"peak {rec.vram.peak_alloc_mb if rec.vram else 0:.0f} MB")
            save()
        del inputs

    # Step 3: patch identity ------------------------------------------------------------------
    max_side = int(sc.get("identity_max_side", 1024))
    sizes = {i: r.model_input_wh for (i, _), r in rec_by.items() if r.error is None}
    cand = sorted((w * h, i) for i, (w, h) in sizes.items() if max(w, h) <= max_side)
    if patches.fp32_residual or patches.fp32_mlp_layers:
        smoke["patch_identity"] = {"skipped": "fp32 islands cannot be unpatched"}
    elif not cand:
        smoke["patch_identity"] = {"skipped": f"no image with model input <= {max_side}px"}
    else:
        i = cand[0][1]
        img = images[i]
        detail: dict[str, dict] = {}
        try:
            with unpatched(handle):
                for mode in modes:
                    ref = raws.get((i, mode))
                    rec, raw = runner.run(img, pil[i], gen_params(cfg, mode),
                                          variant="unpatched")
                    if ref is None or raw is None:
                        detail[mode] = {"error": rec.error or "patched run failed"}
                        continue
                    detail[mode] = dict(compare_ids(ref.new_token_ids, raw.new_token_ids),
                                        peak_alloc_mb_unpatched=rec.vram.peak_alloc_mb)
            smoke["patch_identity"] = {mode: bool(d.get("identical"))
                                       for mode, d in detail.items()}
            smoke["patch_identity_detail"] = {"image": f"{img.dataset}/{img.sample_id}",
                                              **detail}
        except Exception as exc:  # noqa: BLE001 - keep steps 5-7 and 4
            log(traceback.format_exc())
            smoke["patch_identity"] = {"skipped": f"step 3 failed: {type(exc).__name__}: {exc}"}
            smoke["patch_identity_detail"] = detail
        log(f"patch identity: {smoke['patch_identity']}")
    save()

    # Step 5: overflow probes -----------------------------------------------------------------
    from la.probes import install_overflow_probes
    order = sorted(range(len(images)), key=lambda k: (images[k].task != "ocr",
                                                      -(images[k].width * images[k].height)))
    probe_idx = [k for k in order if k in pil][: int(sc.get("probe_images", 2))]
    pmode = sc.get("probe_mode", "hybrid")
    stats, hooks = install_overflow_probes(handle)
    probe_recs: list[PredRecord] = []
    try:
        for k in probe_idx:
            prec, _ = runner.run(images[k], pil[k], gen_params(
                cfg, pmode, max_new_tokens=int(sc.get("probe_max_new_tokens", 1024))),
                variant="probe")
            probe_recs.append(prec)
    finally:
        for h in hooks:
            h.remove()
    smoke["probes"] = dict(summarize_probe_runs(stats, probe_recs,
                                                float(sc.get("probe_flag_max", 2e4))),
                           images=[f"{images[k].dataset}/{images[k].sample_id}" for k in probe_idx],
                           mode=pmode, per_point=stats)
    log(f"probes: ok={smoke['probes']['ok']} max={smoke['probes']['max_overall']:.1f} "
        f"flagged={smoke['probes']['flagged'][:5]} errors={len(smoke['probes']['errors'])}")
    save()

    # Step 6: viz of image 1 ------------------------------------------------------------------------
    viz_dir = os.path.join(run_dir, "viz")
    os.makedirs(viz_dir, exist_ok=True)
    if 0 in pil:
        img = images[0]
        for mode in sc.get("viz_modes", ["slow"]):
            rec = rec_by.get((0, mode))
            if rec is not None and rec.error is None:
                safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{img.dataset}_{img.sample_id}")[:80]
                draw_viz(pil[0], rec.items, img.gt_boxes,
                         os.path.join(viz_dir, f"0_{safe}_{mode}.png"), (img.width, img.height))

    smoke["open_items"] = open_items(records, images, tok.decode([NONE_WORD]))
    calib = calibration(records, hostname, "float16")
    if budget is not None:
        calib["offloaded"] = True          # D's estimator must not trust these timings
        calib["gpu_budget_gb"] = budget
    write_json(os.path.join(run_dir, "calibration.json"), calib)
    save()

    # Step 4: fp16 vs fp32 (needs the fp16 model released first) ---------------------------------
    del runner
    handle_dtype_report = smoke["backend"]
    del handle
    gc.collect()
    torch.cuda.empty_cache()
    on_cpu = args.reference_device == "cpu"
    if args.skip_fp32:
        smoke["fp16_vs_fp32"] = "skipped"
    else:
        free, _ = free_mb(torch)
        need = (float(sc.get("fp32_min_free_gb", 18.0)) if budget is None else budget + 0.5) * 1024
        handle32 = None
        if not on_cpu and (free is None or free < need):
            smoke["fp16_vs_fp32"] = "skipped"
            smoke["fp16_vs_fp32_reason"] = f"{free} MB free < {need:.0f} MB"
        else:
            try:
                if on_cpu:
                    torch.set_num_threads(os.cpu_count() or 1)
                    handle32 = load_model(m["dir"], "float32", patches=patches,
                                          in_token_limit=m.get("in_token_limit"), device="cpu")
                else:
                    handle32 = load_model(m["dir"], "float32", patches=patches,
                                          in_token_limit=m.get("in_token_limit"),
                                          gpu_budget_gb=budget,
                                          offload_reserve_gb=args.offload_reserve_gb)
            except RuntimeError as exc:          # e.g. fp32 does not fit the offload budget
                smoke["fp16_vs_fp32"] = "skipped"
                smoke["fp16_vs_fp32_reason"] = f"fp32 load failed: {exc}"
                log(f"fp32 reference skipped: {exc}")
        if handle32 is not None:
            log(f"fp32 reference on {args.reference_device}")
            smoke["fp32_reference_device"] = args.reference_device
            runner32 = Runner(handle32, run_id)
            raws32: dict = {}
            per_run = []
            for idx, img in enumerate(images):
                if idx not in pil:
                    continue
                for mode in modes:
                    ref = raws.get((idx, mode))
                    rec32, raw32 = runner32.run(img, pil[idx], gen_params(cfg, mode),
                                                variant="fp32")
                    raws32[(idx, mode)] = raw32
                    if ref is None or raw32 is None:
                        per_run.append({"image": idx, "mode": mode, "error": rec32.error})
                        continue
                    rec16 = rec_by[(idx, mode)]
                    b16, b32 = boxes_of(rec16.items), boxes_of(rec32.items)
                    ious = match_boxes(b16, b32)
                    per_run.append(dict(compare_ids(ref.new_token_ids, raw32.new_token_ids),
                                        image=idx, mode=mode, n_boxes_fp16=len(b16),
                                        n_boxes_fp32=len(b32), n_matched=len(ious),
                                        n_matched_iou95=sum(1 for v in ious if v >= 0.95),
                                        peak_alloc_mb_fp32=rec32.vram.peak_alloc_mb))
                    log(f"fp32 [{idx}] {mode}: identical={per_run[-1]['identical']}")
            ok = [r for r in per_run if "error" not in r]
            n_match = sum(r["n_matched"] for r in ok)
            n_union = sum(max(r["n_boxes_fp16"], r["n_boxes_fp32"]) for r in ok)
            smoke["fp16_vs_fp32"] = {
                "identical_run_rate": sum(r["identical"] for r in ok) / len(ok) if ok else None,
                "mean_prefix_agreement": (sum(r["prefix_agreement"] for r in ok) / len(ok)
                                          if ok else None),
                "matched_iou95_fraction": (sum(r["n_matched_iou95"] for r in ok) / n_match
                                           if n_match else None),
                "iou95_fraction_of_max_boxes": (sum(r["n_matched_iou95"] for r in ok) / n_union
                                                if n_union else None),
                "per_run": per_run}
            save()
            if on_cpu and "skipped" in smoke["patch_identity"]:
                cand32 = sorted((w * h, i) for i, (w, h) in sizes.items())
                if cand32:
                    i = cand32[0][1]
                    img = images[i]
                    detail32: dict[str, dict] = {}
                    try:
                        with unpatched(handle32):
                            for mode in modes:
                                ref = raws32.get((i, mode))
                                rec, raw = runner32.run(img, pil[i], gen_params(cfg, mode),
                                                        variant="fp32_unpatched")
                                if ref is None or raw is None:
                                    detail32[mode] = {"error": rec.error or "patched run failed"}
                                    continue
                                detail32[mode] = compare_ids(ref.new_token_ids, raw.new_token_ids)
                        smoke["patch_identity"] = {mode: bool(d.get("identical"))
                                                   for mode, d in detail32.items()}
                        smoke["patch_identity_detail"] = {
                            "image": f"{img.dataset}/{img.sample_id}", "dtype": "float32",
                            "device": "cpu", **detail32}
                    except Exception as exc:  # noqa: BLE001
                        log(traceback.format_exc())
                        smoke["patch_identity_detail"] = {"cpu_fp32_failed": str(exc), **detail32}
                    log(f"patch identity (fp32, cpu): {smoke['patch_identity']}")
            del runner32, handle32
            gc.collect()
            torch.cuda.empty_cache()
    save()

    # Step 7 and acceptance ---------------------------------------------------------------------------
    fp = smoke["fp16_vs_fp32"]
    smoke["acceptance"] = {
        "no_errors": all(r.error is None for r in records),
        "patch_identity_all": (all(smoke["patch_identity"].values())
                               if "skipped" not in smoke["patch_identity"] else None),
        "probes_ok": smoke["probes"].get("ok"),
        "fp16_vs_fp32_iou95": fp.get("matched_iou95_fraction") if isinstance(fp, dict) else None,
        "lm_head_tied": handle_dtype_report.get("lm_head_tied"),
    }
    save()
    log(f"done: {smoke_path}")
    log(f"acceptance: {smoke['acceptance']}")
    log(f"open items: {smoke['open_items']}")
    log(f"calibration: {os.path.join(run_dir, 'calibration.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
