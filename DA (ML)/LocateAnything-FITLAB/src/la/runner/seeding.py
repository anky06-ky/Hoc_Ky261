"""Per-sample RNG seeds (SPEC §6.2, verbatim).

Common random numbers: every mode and variant gets the same rng_seed for the same
(seed, pass, sample), so mode comparisons are paired and resume/order do not matter.
Greedy runs use rng_seed=None.
"""
import hashlib


def derive_seed(base_seed: int, pass_idx: int, dataset: str, sample_id: str) -> int:
    h = hashlib.sha256(f"{base_seed}|{pass_idx}|{dataset}|{sample_id}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big")
