"""C7: a learned per-block decoding controller for LocateAnything MTP decoding.

At every MTP block the controller sees cheap features of the parallel draft (block type,
per-slot confidence, stock hybrid trigger bits, layout and loop features) and picks one of

- ACCEPT     keep the parallel draft (stock fast behaviour),
- VERIFY_k   check the draft against exact AR rows (P3, `la.decoding.verify`) with a coordinate
             tolerance k in {0, 1, 2, size-scaled (tau)},
- REDECODE   drop the draft and decode the block autoregressively (stock hybrid fallback).

Modules (torch is imported lazily; `actions`, `features` helpers, `reward` and the config
dataclasses import without torch):

- `actions`   action set and per-action specs.
- `features`  `BlockFeatures`, the feature vector and the layout / loop trackers.
- `policies`  fixed, threshold (stock-hybrid-equivalent with stock params), epsilon and MLP
              policies; `build_policy` from a config mapping.
- `loop`      `ControlLoop` (subclass of `la.decoding.loop._Loop`) and the controlled
              inference loop (pipelined VERIFY, stock-equivalent ACCEPT/REDECODE).
- `collect`   counterfactual collection: per block, the outcome of EVERY action from the
              same prefix (contextual bandit with fixed prefix); the prefix follows a
              behaviour policy (stock hybrid, epsilon-random, or a learned policy for a
              DAgger-style on-policy refresh).
- `reward`    per-block utility, image-level F1@mIoU and cost formulations.
- `learn`     offline learners: cost-sensitive classifier (oracle imitation), IPS / DR
              bandit, REINFORCE / PPO over replayed counterfactual episodes, and the offline
              simulator used to compare all policies (oracle included).
- `decoder`   `ControlledDecoder` (the `la.model.Decoder` protocol) and the builder hook for
              `la.runner.eval.evaluate(_build_decoder=...)`.

See `docs` in each module for what is exact and what is approximate.
"""
from __future__ import annotations

from la.control.actions import ACTION_NAMES, ActionSpec, parse_actions

__all__ = ["ACTION_NAMES", "ActionSpec", "parse_actions"]
