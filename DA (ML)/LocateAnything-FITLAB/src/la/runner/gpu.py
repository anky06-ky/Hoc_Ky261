"""GPU helpers (SPEC §6.6): nvidia-smi snapshot, free-VRAM wait, peak VRAM.

torch is imported lazily and only used when CUDA is available, so this module (and the
runner tests) work in a torch-free venv. Nothing here ever kills a process.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Callable, Optional

from la.schemas import VRAM

_GPU_FIELDS = ("index", "uuid", "name", "driver_version", "memory.total", "memory.used",
               "memory.free", "utilization.gpu")
_APP_FIELDS = ("pid", "gpu_uuid", "used_memory", "process_name")


def _num(s: str) -> Optional[float]:
    try:
        return float(s)
    except ValueError:
        return None


def parse_gpu_csv(text: str) -> list[dict]:
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < len(_GPU_FIELDS):
            continue
        gpus.append({"index": int(parts[0]), "uuid": parts[1], "name": parts[2],
                     "driver": parts[3], "total_mb": _num(parts[4]), "used_mb": _num(parts[5]),
                     "free_mb": _num(parts[6]), "util_pct": _num(parts[7])})
    return gpus


def parse_apps_csv(text: str) -> list[dict]:
    apps = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",", 3)]
        if len(parts) < len(_APP_FIELDS) or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        apps.append({"pid": pid, "gpu_uuid": parts[1], "used_mb": _num(parts[2]),
                     "name": parts[3], "uid": pid_uid(pid)})
    return apps


def pid_uid(pid: int) -> Optional[int]:
    """Real uid of a process from /proc (None if not visible)."""
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("Uid:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def _run_smi(args: list[str]) -> str:
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=30,
                          check=True).stdout


def nvidia_smi_snapshot() -> dict:
    """{"gpus": [...], "apps": [{"pid","gpu_uuid","used_mb","name","uid"}], "error": str|None}."""
    try:
        gpus = parse_gpu_csv(_run_smi([f"--query-gpu={','.join(_GPU_FIELDS)}",
                                       "--format=csv,noheader,nounits"]))
        apps = parse_apps_csv(_run_smi([f"--query-compute-apps={','.join(_APP_FIELDS)}",
                                        "--format=csv,noheader,nounits"]))
        return {"gpus": gpus, "apps": apps, "error": None}
    except (OSError, subprocess.SubprocessError) as e:
        return {"gpus": [], "apps": [], "error": f"{type(e).__name__}: {e}"}


def nvidia_smi_text() -> str:
    try:
        return _run_smi([])
    except (OSError, subprocess.SubprocessError) as e:
        return f"nvidia-smi failed: {type(e).__name__}: {e}\n"


def other_procs(snapshot: dict) -> list[dict]:
    me = os.getpid()
    return [{"pid": a["pid"], "used_mb": a["used_mb"], "uid": a.get("uid")}
            for a in snapshot.get("apps", []) if a["pid"] != me]


def _cuda_torch():
    """torch module if CUDA is usable in this process, else None. Never imports torch anew
    when it is not installed."""
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        return None
    try:
        return torch if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


def free_vram_mb(device: Optional[int] = None, include_own: bool = True) -> Optional[float]:
    """VRAM budget of this job in MB.

    include_own=True: device free + everything this process has reserved (weights, cache),
    i.e. what the job could use if the other users stay as they are. This is how
    `min_free_vram_gb` is interpreted (a whole-job budget, valid before and after the model
    load). include_own=False: raw device free (torch.cuda.mem_get_info).
    Falls back to nvidia-smi when CUDA is not initialised here; None if unknown.
    """
    torch = _cuda_torch()
    if torch is not None:
        free_b, _ = torch.cuda.mem_get_info(device)
        own = torch.cuda.memory_reserved(device) if include_own else 0
        return (free_b + own) / 2**20
    snap = nvidia_smi_snapshot()
    if snap["gpus"]:
        idx = device or 0
        g = next((g for g in snap["gpus"] if g["index"] == idx), snap["gpus"][0])
        return g["free_mb"]
    return None


def wait_for_free_vram(min_free_gb: float, max_wait_min: float, poll_s: float = 30, *,
                       free_fn: Callable[[], Optional[float]] = free_vram_mb,
                       sleep: Callable[[float], None] = time.sleep,
                       clock: Callable[[], float] = time.monotonic,
                       log: Callable[[str], None] | None = None,
                       should_stop: Callable[[], bool] | None = None) -> bool:
    """Block until free VRAM >= min_free_gb or max_wait_min elapsed. Unknown free -> True.

    Returns False on timeout, or early when should_stop() becomes true.
    """
    log = log or (lambda s: print(s, file=sys.stderr, flush=True))
    need_mb = min_free_gb * 1024
    t0 = clock()
    announced = False
    while True:
        free = free_fn()
        if free is None or free >= need_mb:
            if announced:
                log(f"[gpu] {free:.0f} MB free, continuing" if free is not None else "[gpu] continuing")
            return True
        waited = clock() - t0
        if should_stop is not None and should_stop():
            return False
        if waited >= max_wait_min * 60:
            log(f"[gpu] gave up after {waited / 60:.1f} min: {free:.0f} MB free < {need_mb:.0f} MB")
            return False
        if not announced:
            log(f"[gpu] {free:.0f} MB free < {need_mb:.0f} MB needed; polling every {poll_s:.0f}s "
                f"for up to {max_wait_min:.0f} min")
            announced = True
        sleep(poll_s)


def reserve_vram(total_gb: float, log: Callable[[str], None] | None = None) -> float:
    """Grow this process's CUDA cache to total_gb reserved, so the shared GPU cannot fill up
    between the model load and the training peak. The block is freed at once but stays in
    torch's cache (nothing here calls empty_cache) and is reused by later allocations.
    Returns MB reserved afterwards; 0 without CUDA."""
    torch = _cuda_torch()
    if torch is None or total_gb <= 0:
        return 0.0
    want = int(total_gb * 2**30) - torch.cuda.memory_reserved()
    if want > 0:
        try:
            block = torch.empty(want, dtype=torch.uint8, device="cuda")
            del block
        except torch.cuda.OutOfMemoryError:
            if log:
                log(f"[gpu] could not reserve {total_gb:.1f} GB; continuing without the reservation")
    got = torch.cuda.memory_reserved() / 2**20
    if log:
        log(f"[gpu] reserved {got:.0f} MB for this job")
    return got


def reset_peak() -> None:
    torch = _cuda_torch()
    if torch is not None:
        torch.cuda.reset_peak_memory_stats()


def peak_vram(free_before_mb: float = -1.0) -> Optional[VRAM]:
    """Peak allocated/reserved since the last reset_peak(); None without CUDA."""
    torch = _cuda_torch()
    if torch is None:
        return None
    return VRAM(peak_alloc_mb=torch.cuda.max_memory_allocated() / 2**20,
                peak_reserved_mb=torch.cuda.max_memory_reserved() / 2**20,
                free_before_mb=float(free_before_mb))


def synchronize() -> None:
    torch = _cuda_torch()
    if torch is not None:
        torch.cuda.synchronize()


def empty_cache() -> None:
    torch = _cuda_torch()
    if torch is not None:
        torch.cuda.empty_cache()


def is_oom(exc: BaseException) -> bool:
    torch = sys.modules.get("torch")
    oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None) if torch else None
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return type(exc).__name__ == "OutOfMemoryError" or "CUDA out of memory" in str(exc)
