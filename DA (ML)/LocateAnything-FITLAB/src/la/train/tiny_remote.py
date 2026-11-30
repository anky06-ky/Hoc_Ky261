"""A tiny random LocateAnything language model built from the REAL remote code (CPU tests/smoke).

Copies modeling_qwen2.py, configuration_qwen2.py, mask_sdpa_utils.py, mask_magi_utils.py and
generate_utils.py from $LA_MODEL_DIR into a scratch package (the model dir stays read-only,
no bytecode is written there) and instantiates `Qwen2ForCausalLM` with a 2-layer, 32-wide
config but the real vocabulary, token ids, block size and SDPA attention, so the mask code,
the KV cache handling and `sample_tokens` / `handle_pattern` are the released ones.
`tiny_handle` wraps it into the minimal handle `la.decoding.loop._Loop` needs (identity
"ViT": the visual features are passed as the input embeddings of the <IMG_CONTEXT> rows).
"""
from __future__ import annotations

import importlib
import os
import shutil
import sys
from types import SimpleNamespace
from typing import Any, Optional

from la import tokens as T

FILES = ("modeling_qwen2.py", "configuration_qwen2.py", "mask_sdpa_utils.py", "mask_magi_utils.py",
         "generate_utils.py")

TOKEN_IDS = {
    "box_start_token_id": T.BOX_START, "box_end_token_id": T.BOX_END,
    "coord_start_token_id": T.COORD_START, "coord_end_token_id": T.COORD_END,
    "ref_start_token_id": T.REF_START, "ref_end_token_id": T.REF_END,
    "none_token_id": T.NONE_WORD, "null_token_id": T.NULL, "im_end_token_id": T.IM_END,
    "switch_token_id": T.SWITCH, "default_mask_token_id": T.TEXT_MASK,
}


def import_remote(model_dir: str, scratch: str, pkg: str = "la3b_tiny_remote") -> tuple[Any, Any, Any]:
    """(modeling_qwen2, configuration_qwen2, generate_utils) modules from a copy in `scratch`."""
    if pkg in sys.modules:
        return (sys.modules[f"{pkg}.modeling_qwen2"], sys.modules[f"{pkg}.configuration_qwen2"],
                sys.modules[f"{pkg}.generate_utils"])
    d = os.path.join(scratch, pkg)
    os.makedirs(d, exist_ok=True)
    for f in FILES:
        shutil.copy(os.path.join(model_dir, f), d)
    open(os.path.join(d, "__init__.py"), "w").close()
    if scratch not in sys.path:
        sys.path.insert(0, scratch)
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        mq = importlib.import_module(f"{pkg}.modeling_qwen2")
        cq = importlib.import_module(f"{pkg}.configuration_qwen2")
        gu = importlib.import_module(f"{pkg}.generate_utils")
    finally:
        sys.dont_write_bytecode = prev
    return mq, cq, gu


def tiny_lm(model_dir: str, scratch: str, hidden: int = 32, layers: int = 2, seed: int = 0) -> Any:
    import torch
    mq, cq, _ = import_remote(model_dir, scratch)
    cfg = cq.Qwen2Config(vocab_size=T.VOCAB_SIZE, hidden_size=hidden, intermediate_size=2 * hidden,
                         num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=4096)
    cfg._attn_implementation = "sdpa"
    cfg.block_size = T.BLOCK_SIZE
    cfg.text_mask_token_id = T.TEXT_MASK
    cfg.causal_attn = False
    torch.manual_seed(seed)
    lm = mq.Qwen2ForCausalLM(cfg)
    with torch.no_grad():                      # larger init so tiny random outputs are not flat
        for p in lm.parameters():
            if p.dim() == 2:
                p.normal_(0.0, 0.2)
    return lm.eval()


def tiny_handle(lm: Any, gen_utils: Any, vit: Any, lm_head_window: Optional[int] = None) -> Any:
    """Minimal handle for la.decoding.loop._Loop around a tiny remote LM."""
    model = SimpleNamespace(language_model=lm, token_ids=dict(TOKEN_IDS),
                            config=SimpleNamespace(image_token_index=T.IMG_CONTEXT),
                            extract_feature=lambda pv, grid: [vit], mlp1=lambda x: x)
    tok = SimpleNamespace(model_max_length=4096,
                          decode=lambda ids, skip_special_tokens=False: " ".join(str(int(i)) for i in ids))
    return SimpleNamespace(model=model, tokenizer=tok, modeling_mod=gen_utils, gen_utils_mod=gen_utils,
                           lm_head_window=lm_head_window, device="cpu")


__all__ = ["import_remote", "tiny_lm", "tiny_handle", "TOKEN_IDS"]
