"""Partial CPU offload of LLM decoder layers, for a shared GPU whose free memory is below
the fp16 weights (7.66 GB).

Offloaded layers keep a pinned CPU copy of their parameters. A forward pre-hook copies them
to the GPU right before the layer runs (and prefetches the next offloaded layer on a side
stream); a forward hook points the parameters back at the CPU copy so the GPU copy is freed.
Every layer still runs on the GPU in the same dtype, so numerics match a fully resident
model; only speed changes. Timing numbers from an offloaded run are not comparable.

torch is imported lazily so the module can be imported in the torch-free venv.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

MB = 2**20


@dataclass
class OffloadReport:
    budget_mb: float
    reserve_mb: float
    n_layers: int
    n_offloaded: int
    layer_mb: float
    resident_mb: float               # parameters + buffers placed on the GPU at load time
    offloaded_layers: list[int] = field(default_factory=list)

    def to_json(self) -> dict:
        return dict(self.__dict__)


def plan_offload(nonlayer_mb: float, layer_mb: float, n_layers: int, budget_mb: float,
                 reserve_mb: float) -> int:
    """Number of decoder layers to offload so that resident weights + two streamed layers
    (current + prefetched) + `reserve_mb` (activations, KV cache, workspace) fit `budget_mb`."""
    avail = budget_mb - reserve_mb - nonlayer_mb
    if avail >= n_layers * layer_mb:
        return 0
    n_resident = int((avail - 2 * layer_mb) // layer_mb)
    if n_resident < 0:
        raise RuntimeError(
            f"GPU budget {budget_mb:.0f} MB too small: non-layer weights {nonlayer_mb:.0f} MB "
            f"+ reserve {reserve_mb:.0f} MB + 2 streamed layers {2 * layer_mb:.0f} MB")
    return n_layers - min(n_resident, n_layers)


class _Stash:
    """Pinned CPU copies of one module's parameters plus its GPU load state."""

    def __init__(self, module: Any, device: Any) -> None:
        self.device = device
        self.params = []
        for p in module.parameters():
            cpu = p.data.to("cpu").pin_memory()
            p.data = cpu
            self.params.append((p, cpu))
        self.event: Any = None
        self.loaded = False

    def load(self, stream: Any) -> None:
        import torch
        if self.loaded:
            return
        with torch.cuda.stream(stream):
            for p, cpu in self.params:
                p.data = cpu.to(self.device, non_blocking=True)
            self.event = torch.cuda.Event()
            self.event.record(stream)
        self.loaded = True

    def ready(self) -> None:
        """Make the current stream wait for the copy, and tell the allocator the GPU
        tensors are used there (they were allocated on the copy stream)."""
        import torch
        cur = torch.cuda.current_stream()
        if self.event is not None:
            cur.wait_event(self.event)
            self.event = None
        for p, _ in self.params:
            p.data.record_stream(cur)

    def unload(self) -> None:
        for p, cpu in self.params:
            p.data = cpu
        self.loaded = False
        self.event = None


def _bytes(tensors: Any) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)


def place_with_offload(model: Any, device: Any, budget_mb: float,
                       reserve_mb: float = 2048.0) -> OffloadReport:
    """Move `model` (on CPU) to `device`, offloading the last decoder layers of
    `model.language_model.model.layers` as needed to fit `budget_mb`.

    Call instead of `model.to(device)`; never call `.to()` on the model afterwards (it would
    pull every offloaded layer onto the GPU and break the hooks).
    """
    import torch

    layers = model.language_model.model.layers
    n_layers = len(layers)
    layer_ids = {id(p) for layer in layers for p in layer.parameters()}
    layer_mb = _bytes(p for p in layers[0].parameters()) / MB
    nonlayer_mb = _bytes(p for p in model.parameters() if id(p) not in layer_ids) / MB
    n_off = plan_offload(nonlayer_mb, layer_mb, n_layers, budget_mb, reserve_mb)
    off_idx = list(range(n_layers - n_off, n_layers))

    stashes = [_Stash(layers[i], device) for i in off_idx]
    off_ids = {id(p) for i in off_idx for p in layers[i].parameters()}
    for p in model.parameters():
        if id(p) not in off_ids:
            p.data = p.data.to(device)
    moved: dict[int, Any] = {}                   # keep shared buffers (RoPE cache) shared
    for b_owner in model.modules():
        for name, buf in list(b_owner._buffers.items()):
            if buf is not None:
                key = buf.data_ptr()
                if key not in moved:
                    moved[key] = buf.to(device)
                b_owner._buffers[name] = moved[key]

    copy_stream = torch.cuda.Stream(device=device)

    def make_hooks(k: int) -> tuple:
        def pre(module: Any, args: Any, kwargs: Any = None) -> None:
            st = stashes[k]
            st.load(torch.cuda.current_stream())     # no-op if prefetched
            st.ready()
            stashes[(k + 1) % len(stashes)].load(copy_stream)

        def post(module: Any, args: Any, output: Any) -> None:
            stashes[k].unload()

        return pre, post

    for k, i in enumerate(off_idx):
        pre, post = make_hooks(k)
        layers[i].register_forward_pre_hook(pre)
        layers[i].register_forward_hook(post)

    resident_mb = (_bytes(p for p in model.parameters() if p.is_cuda)
                   + _bytes(b for b in model.buffers() if b.is_cuda)) / MB
    model._la_offload = True
    return OffloadReport(budget_mb=budget_mb, reserve_mb=reserve_mb, n_layers=n_layers,
                         n_offloaded=n_off, layer_mb=layer_mb, resident_mb=resident_mb,
                         offloaded_layers=off_idx)


def free_gpu_mb(device: Optional[Any] = None) -> Optional[float]:
    """Free memory on the device as the driver reports it (counts other users' processes)."""
    import torch
    if not torch.cuda.is_available():
        return None
    free, _ = torch.cuda.mem_get_info(device)
    return free / MB
