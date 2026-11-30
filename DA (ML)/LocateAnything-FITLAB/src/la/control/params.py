"""Settings shared by the VERIFY actions (no torch)."""
from __future__ import annotations

from dataclasses import dataclass

from la.decoding.verify import VerifyCfg


@dataclass
class VerifyParams:
    """k comes from the action; tau / kmax / point_k drive `verify_tau` (la.decoding.verify)."""
    tau: float = 0.9
    kmax: int = 8
    point_k: int = 1
    verify_text: bool = True
    accept_rule: str = "speculative"   # equals argmax under greedy (la.decoding.verify.decide)

    def __post_init__(self) -> None:
        self.cfg()                      # validates through VerifyCfg

    def cfg(self) -> VerifyCfg:
        return VerifyCfg(kind="coord_tol", verify_text=self.verify_text, verify_struct=True,
                         tau=self.tau, kmax=self.kmax, point_k=self.point_k,
                         accept_rule=self.accept_rule)  # type: ignore[arg-type]


__all__ = ["VerifyParams"]
