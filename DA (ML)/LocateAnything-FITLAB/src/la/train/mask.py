"""SDPA training mask for NTP + MTP blocks (training.md §2.2, §3).

`block_mtp_mask` has the semantics of the remote `create_block_diff_mask_by_pe_4d`
(mask_sdpa_utils.py:138-198) with three fixes: it returns bool masks (no bf16 hardcode,
mask_sdpa_utils.py:195), a sample without any block (x0_len == -1) becomes pure causal,
and it never yields an all-False row.
"""
from __future__ import annotations

import sys
from typing import Any, Callable

import torch

MASK_FN_NAME = "create_block_diff_mask_by_pe_4d"


def block_mtp_mask(block_size: int, x0_len_list: torch.Tensor, position_ids: torch.Tensor,
                   causal_attn: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Bool attention mask [B, 1, L, L], True = may attend; returned twice like the original.

    Sequence = [x0 (x0_len tokens) | block_0 | block_1 | ...], each block `block_size` tokens.
    - x0 rows: causal over x0 only (they never see blocks).
    - block rows: keys of x0 with index < position id of the block's first token, plus the
      whole own block (or its causal part when `causal_attn`).
    x0_len < 0 means "no block": the whole row is x0 (pure causal).
    """
    B, L = position_ids.shape
    dev = position_ids.device
    x0 = x0_len_list.to(device=dev, dtype=torch.long).reshape(B).clone()
    x0[x0 < 0] = L
    q = torch.arange(L, device=dev).view(1, L, 1)
    k = torch.arange(L, device=dev).view(1, 1, L)
    x0v = x0.view(B, 1, 1)
    q_in, k_in = q < x0v, k < x0v
    causal = q_in & k_in & (q >= k)
    qb = torch.div(q - x0v, block_size, rounding_mode="floor")
    kb = torch.div(k - x0v, block_size, rounding_mode="floor")
    mutual = ~q_in & ~k_in & (qb == kb)
    if causal_attn:
        mutual = mutual & (q >= k)
    blk_start = (x0.view(B, 1) + qb[:, :, 0] * block_size).clamp(0, L - 1)      # [B, L]
    prefix_len = position_ids.long().gather(1, blk_start).unsqueeze(2)          # [B, L, 1]
    prefix = ~q_in & k_in & (k < prefix_len)
    m = (causal | mutual | prefix).unsqueeze(1)
    return m, m


def _resolve_qwen2_mod(handle: Any):
    mod = getattr(handle, "qwen2_mod", None)
    if mod is not None:
        return mod
    lm = handle.model.language_model
    if hasattr(lm, "get_base_model"):
        lm = lm.get_base_model()
    return sys.modules[type(lm.model).__module__]


def install_training_mask(handle: Any) -> Callable[[], None]:
    """Replace the training mask builder in the remote modeling_qwen2 namespace.

    `Qwen2Model.forward` looks the name up as a module global at call time
    (imported by name at modeling_qwen2.py:75-80, called at :1312-1319), so rebinding the
    global is enough. Returns a callable that restores the original.
    """
    mod = _resolve_qwen2_mod(handle)
    if not hasattr(mod, MASK_FN_NAME):
        raise RuntimeError(f"{mod.__name__} has no {MASK_FN_NAME}; remote code changed?")
    original = getattr(mod, MASK_FN_NAME)
    setattr(mod, MASK_FN_NAME, block_mtp_mask)

    def uninstall() -> None:
        if getattr(mod, MASK_FN_NAME) is block_mtp_mask:
            setattr(mod, MASK_FN_NAME, original)

    return uninstall
