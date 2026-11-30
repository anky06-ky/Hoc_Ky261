"""Offline learning and evaluation of C7 controllers on collected counterfactual episodes (CPU).

Learners
--------
1. `train_classifier`  supervised cost-sensitive classifier (Learn2PD-style oracle imitation):
   label = argmax_a [utility_a - lam * cost_a] over the actions computed for the block; loss
   "ce" (cross-entropy on the oracle label) or "cs" (maximise the expected block reward under
   the policy's softmax, which weighs mistakes by how much reward they lose).
2. `train_bandit`      offline contextual bandit from the LOGGED action only, with the logged
   behaviour propensities: "ips" or "dr" (doubly robust: per-action ridge reward model plus an
   importance-weighted correction, weights clipped at `max_weight`). The pseudo-reward vectors
   are optimised with the "cs" loss. Uses only (x, a_logged, r, p), so it also works on
   blocks collected with cf_fraction < 1.
3. `train_rl`          REINFORCE or PPO (clipped) over whole episodes. Episode reward =
   image F1@mIoU of the replayed answer, under `multiplicative` F1 * min(1, B/cost)^alpha or
   `lagrangian` F1 - mu (cost/B - 1) with dual ascent on mu. B = budget_frac * (tokens of the
   logged answer), i.e. a fraction of what slow mode would spend (one forward per token).

Replay simulator (`simulate`), used by every learner's evaluation and by the baselines
-------------------------------------------------------------------------------------
An episode is replayed block by block along the LOGGED prefixes: at block t the policy picks
an action among those whose outcome was computed; its logged outcome text and cost are
appended; a terminal outcome ends the episode. This is exact for the behaviour policy and
for any policy that agrees with it up to block t; after a deviation, later blocks are the
behaviour's states, not the policy's (prefix mismatch). It is therefore an APPROXIMATION for
sequential effects; on-policy re-collection (behaviour = the learned policy, DAgger-style)
and a real GPU eval through scripts/c7_eval.py are the checks. Blocks without full
counterfactuals force the behaviour action.

Baselines available in the simulator: every fixed action (accept ~ fast, redecode-everything,
verify_*), the threshold policy (stock hybrid params or any grid point), the behaviour
policy, and the block ORACLE (argmax of the block reward with full counterfactuals; offline
only, an upper bound of per-block decisions under the proxy utility, not of F1).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

from la.control.actions import ACTION_NAMES
from la.control.features import FEATURE_NAMES, BlockFeatures, boxes_in
from la.control.reward import (UtilityCfg, _claim, block_utility, gt_boxes_bins,
                               image_f1_miou, lagrangian_reward, multiplicative_reward)


# --- loading ---------------------------------------------------------------------------------

def load_episodes(paths: Iterable[str]) -> list[dict]:
    out = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
    return out


def _sample_of(ep: dict) -> Any:
    from la.schemas import DatasetSample
    s = ep["meta"]["sample"]
    return s if not isinstance(s, dict) else DatasetSample.from_json(s)


def _boxes_with_end(tokens: Sequence[int]) -> list[tuple[int, tuple]]:
    """(end position exclusive, box) of every complete box in the stream."""
    from la import tokens as T
    out = []
    i, n = 0, len(tokens)
    while i < n:
        if tokens[i] == T.BOX_START:
            j = i + 1
            while j < n and j <= i + 5 and tokens[j] not in (T.BOX_END, T.BOX_START):
                j += 1
            if j < n and tokens[j] == T.BOX_END:
                bs = boxes_in(tokens[i:j + 1])
                if bs:
                    out.append((j + 1, bs[0]))
                i = j + 1
                continue
        i += 1
    return out


# --- per-block table -------------------------------------------------------------------------

@dataclass
class BlockTable:
    action_names: tuple[str, ...]
    X: np.ndarray            # [N, F]
    U: np.ndarray            # [N, A] utility (nan = not computed)
    C: np.ndarray            # [N, A] cost in forwards (nan = not computed)
    beh: np.ndarray          # [N] logged action index
    prop: np.ndarray         # [N] behaviour probability of the logged action
    ep: np.ndarray           # [N] episode index
    t: np.ndarray            # [N] block index in the episode

    @property
    def avail(self) -> np.ndarray:
        return ~np.isnan(self.U)

    def rewards(self, lam: float) -> np.ndarray:
        return self.U - lam * self.C

    def oracle(self, lam: float) -> np.ndarray:
        R = np.where(self.avail, self.rewards(lam), -np.inf)
        return np.argmax(R, axis=1)       # ties -> earliest (cheapest) action


def build_table(episodes: Sequence[dict], action_names: Optional[Sequence[str]] = None,
                ucfg: UtilityCfg = UtilityCfg()) -> BlockTable:
    names = tuple(action_names or episodes[0]["meta"]["actions"])
    A = len(names)
    X, U, C, beh, prop, epi, tt = [], [], [], [], [], [], []
    for ei, ep in enumerate(episodes):
        ep_names = tuple(ep["meta"]["actions"])
        sample = _sample_of(ep)
        gt = gt_boxes_bins(sample)
        boxes = _boxes_with_end(ep["final_tokens"])
        claimed = np.zeros(len(gt), dtype=bool)
        bi = 0
        for blk in ep["blocks"]:
            while bi < len(boxes) and boxes[bi][0] <= blk["prefix_len"]:
                _claim(boxes[bi][1], gt, claimed, ucfg.match_thr)
                bi += 1
            outs = blk["outcomes"]
            ar = outs.get("redecode", {}).get("tokens")
            u = np.full(A, np.nan)
            c = np.full(A, np.nan)
            for j, n in enumerate(names):
                if n in outs:
                    o = outs[n]
                    u[j] = block_utility(o["tokens"], o["terminal"], claimed, gt, ar, ucfg)
                    c[j] = o["cost"]
            X.append(np.asarray(blk["x"], dtype=np.float32))
            U.append(u)
            C.append(c)
            b = blk["behaviour"]
            beh.append(names.index(b))
            prop.append(float(blk["propensity"][ep_names.index(b)]))
            epi.append(ei)
            tt.append(blk["t"])
    F = len(FEATURE_NAMES)
    return BlockTable(names, np.asarray(X, dtype=np.float32).reshape(-1, F),
                      np.asarray(U).reshape(-1, A), np.asarray(C).reshape(-1, A),
                      np.asarray(beh, dtype=np.int64), np.asarray(prop),
                      np.asarray(epi, dtype=np.int64), np.asarray(tt, dtype=np.int64))


# --- policy network --------------------------------------------------------------------------

def _torch():
    import torch
    return torch


class PolicyNet:
    """Small MLP over standardised features (torch, CPU). Not an nn.Module subclass so this
    module imports without torch; `self.module` is the torch part."""

    def __init__(self, n_in: int, action_names: Sequence[str], hidden: int = 64,
                 mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None,
                 feature_names: Sequence[str] = FEATURE_NAMES, seed: int = 0):
        torch = _torch()
        torch.manual_seed(seed)
        self.n_in = int(n_in)
        self.hidden = int(hidden)
        self.action_names = tuple(action_names)
        self.feature_names = tuple(feature_names)
        self.mean = np.zeros(n_in, np.float32) if mean is None else np.asarray(mean, np.float32)
        self.std = np.ones(n_in, np.float32) if std is None else np.asarray(std, np.float32)
        self.module = torch.nn.Sequential(
            torch.nn.Linear(n_in, hidden), torch.nn.Tanh(),
            torch.nn.Linear(hidden, hidden), torch.nn.Tanh(),
            torch.nn.Linear(hidden, len(self.action_names)))
        self.meta: dict = {}

    def fit_norm(self, X: np.ndarray) -> None:
        self.mean = X.mean(axis=0).astype(np.float32)
        self.std = (X.std(axis=0) + 1e-6).astype(np.float32)

    def logits(self, X: Any) -> Any:
        torch = _torch()
        if not torch.is_tensor(X):
            X = torch.as_tensor(np.asarray(X, np.float32))
        Z = (X - torch.as_tensor(self.mean)) / torch.as_tensor(self.std)
        return self.module(Z)

    def probs_np(self, X: np.ndarray, avail: Optional[np.ndarray] = None) -> np.ndarray:
        torch = _torch()
        with torch.no_grad():
            lg = self.logits(X)
            if avail is not None:
                lg = lg.masked_fill(~torch.as_tensor(avail), -1e9)
            return torch.softmax(lg, dim=-1).numpy()

    def save(self, path: str) -> None:
        torch = _torch()
        torch.save({"n_in": self.n_in, "hidden": self.hidden, "action_names": self.action_names,
                    "feature_names": self.feature_names, "mean": self.mean, "std": self.std,
                    "state": self.module.state_dict(), "meta": self.meta}, path)

    @classmethod
    def load(cls, path: str) -> "PolicyNet":
        torch = _torch()
        d = torch.load(path, map_location="cpu", weights_only=False)
        net = cls(d["n_in"], d["action_names"], d["hidden"], d["mean"], d["std"],
                  d["feature_names"])
        net.module.load_state_dict(d["state"])
        net.meta = d.get("meta", {})
        return net


def _masked_logits(net: PolicyNet, X: Any, avail: Any) -> Any:
    return net.logits(X).masked_fill(~avail, -1e9)


def _fit(net: PolicyNet, X: np.ndarray, avail: np.ndarray, loss_fn: Callable, epochs: int,
         lr: float, wd: float, batch: int, seed: int) -> list[float]:
    torch = _torch()
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(net.module.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    At = torch.as_tensor(avail)
    hist = []
    n = len(X)
    for _ in range(epochs):
        perm = rng.permutation(n)
        tot = 0.0
        for s in range(0, n, batch):
            idx = torch.as_tensor(perm[s:s + batch])
            lg = _masked_logits(net, Xt[idx], At[idx])
            loss = loss_fn(lg, idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        hist.append(tot / max(1, n))
    return hist


def train_classifier(table: BlockTable, lam: float, loss: str = "ce", hidden: int = 64,
                     epochs: int = 50, lr: float = 3e-3, wd: float = 1e-4, batch: int = 128,
                     seed: int = 0, rows: Optional[np.ndarray] = None) -> PolicyNet:
    torch = _torch()
    rows = np.flatnonzero(table.avail.sum(axis=1) >= 2) if rows is None else rows
    X = table.X[rows]
    avail = table.avail[rows]
    net = PolicyNet(X.shape[1], table.action_names, hidden, seed=seed)
    net.fit_norm(X)
    if loss == "ce":
        y = torch.as_tensor(table.oracle(lam)[rows])

        def fn(lg, idx):
            return torch.nn.functional.cross_entropy(lg, y[idx])
    elif loss == "cs":
        R = np.where(avail, table.rewards(lam)[rows], 0.0)
        R = (R - R.mean()) / (R.std() + 1e-8)
        Rt = torch.as_tensor(R, dtype=torch.float32)

        def fn(lg, idx):
            return -(torch.softmax(lg, dim=-1) * Rt[idx]).sum(dim=-1).mean()
    else:
        raise ValueError(f"loss {loss!r} not in ['ce', 'cs']")
    net.meta = {"learner": f"classifier_{loss}", "lam": lam,
                "loss_hist": _fit(net, X, avail, fn, epochs, lr, wd, batch, seed)}
    return net


def ridge_q(X: np.ndarray, a: np.ndarray, r: np.ndarray, n_actions: int, l2: float = 1.0
            ) -> dict:
    """Per-action ridge regression of the reward on [1, standardised x]: {W [A, F+1], mu, sd}."""
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    Z = np.hstack([np.ones((len(X), 1)), (X - mu) / sd])
    W = np.zeros((n_actions, Z.shape[1]))
    for k in range(n_actions):
        m = a == k
        if m.sum() == 0:
            continue
        Zk = Z[m]
        reg = l2 * np.eye(Z.shape[1])
        reg[0, 0] = 0.0
        W[k] = np.linalg.solve(Zk.T @ Zk + reg, Zk.T @ r[m])
    return {"W": W, "mu": mu, "sd": sd}


def q_predict(model: dict, X: np.ndarray) -> np.ndarray:
    Z = np.hstack([np.ones((len(X), 1)), (X - model["mu"]) / model["sd"]])
    return Z @ model["W"].T


def bandit_targets(X: np.ndarray, a: np.ndarray, p: np.ndarray, r: np.ndarray, n_actions: int,
                   method: str = "dr", max_weight: float = 20.0, l2: float = 1.0) -> np.ndarray:
    w = np.minimum(1.0 / np.clip(p, 1e-9, None), max_weight)
    G = np.zeros((len(X), n_actions))
    if method == "ips":
        G[np.arange(len(X)), a] = r * w
        return G
    if method != "dr":
        raise ValueError(f"method {method!r} not in ['ips', 'dr']")
    q = q_predict(ridge_q(X, a, r, n_actions, l2), X)
    G[:] = q
    G[np.arange(len(X)), a] += (r - q[np.arange(len(X)), a]) * w
    return G


def train_bandit(table: BlockTable, lam: float, method: str = "dr", hidden: int = 64,
                 epochs: int = 50, lr: float = 3e-3, wd: float = 1e-4, batch: int = 128,
                 max_weight: float = 20.0, seed: int = 0) -> PolicyNet:
    """Uses only the logged action's reward and propensity."""
    torch = _torch()
    R = table.rewards(lam)
    r = R[np.arange(len(R)), table.beh]
    G = bandit_targets(table.X, table.beh, table.prop, r, len(table.action_names), method,
                       max_weight)
    G = (G - G.mean()) / (G.std() + 1e-8)
    net = PolicyNet(table.X.shape[1], table.action_names, hidden, seed=seed)
    net.fit_norm(table.X)
    Gt = torch.as_tensor(G, dtype=torch.float32)
    avail = np.ones_like(table.avail)          # the learned policy may pick any action

    def fn(lg, idx):
        return -(torch.softmax(lg, dim=-1) * Gt[idx]).sum(dim=-1).mean()

    net.meta = {"learner": f"bandit_{method}", "lam": lam,
                "loss_hist": _fit(net, table.X, avail, fn, epochs, lr, wd, batch, seed)}
    return net


# --- replay simulator ------------------------------------------------------------------------

@dataclass
class SimEpisode:
    sample: Any
    X: np.ndarray            # [T, F]
    avail: np.ndarray        # [T, A]
    texts: list[list[Optional[str]]]
    cost: np.ndarray         # [T, A]
    terminal: np.ndarray     # [T, A]
    beh: np.ndarray          # [T]
    feats: list[Optional[dict]]
    n_tokens: int            # tokens of the logged answer (slow-mode forward proxy)
    final_text: str
    _f1: dict = field(default_factory=dict)

    def f1(self, text: str, label_mode: Optional[str] = None) -> float:
        key = (text, label_mode)
        if key not in self._f1:
            self._f1[key] = image_f1_miou(text, self.sample, label_mode=label_mode)
        return self._f1[key]


def sim_episodes(episodes: Sequence[dict], action_names: Optional[Sequence[str]] = None
                 ) -> list[SimEpisode]:
    names = tuple(action_names or episodes[0]["meta"]["actions"])
    A = len(names)
    out = []
    for ep in episodes:
        T_ = len(ep["blocks"])
        avail = np.zeros((T_, A), dtype=bool)
        cost = np.zeros((T_, A))
        term = np.zeros((T_, A), dtype=bool)
        texts: list[list[Optional[str]]] = []
        X, beh, feats = [], [], []
        for t, blk in enumerate(ep["blocks"]):
            row: list[Optional[str]] = [None] * A
            for j, n in enumerate(names):
                o = blk["outcomes"].get(n)
                if o is not None:
                    avail[t, j] = True
                    cost[t, j] = o["cost"]
                    term[t, j] = o["terminal"]
                    row[j] = o["text"]
            texts.append(row)
            X.append(blk["x"])
            beh.append(names.index(blk["behaviour"]))
            feats.append(blk.get("features"))
        out.append(SimEpisode(_sample_of(ep), np.asarray(X, np.float32).reshape(T_, -1), avail,
                              texts, cost, term, np.asarray(beh), feats,
                              len(ep["final_tokens"]), ep["final_text"]))
    return out


def rollout(ep: SimEpisode, choose: Callable[[SimEpisode, int], int]) -> tuple[str, float, list[int]]:
    parts, cost, acts = [], 0.0, []
    for t in range(len(ep.X)):
        a = int(choose(ep, t))
        if not ep.avail[t, a]:
            a = int(ep.beh[t])
        acts.append(a)
        parts.append(ep.texts[t][a] or "")
        cost += float(ep.cost[t, a])
        if ep.terminal[t, a]:
            break
    return "".join(parts), cost, acts


def chooser(kind: str, names: Sequence[str], net: Optional[PolicyNet] = None,
            policy: Any = None, table_R: Optional[list[np.ndarray]] = None
            ) -> Callable[[SimEpisode, int], int]:
    if kind == "behaviour":
        return lambda ep, t: int(ep.beh[t])
    if kind == "net":
        def f(ep, t):
            return int(np.argmax(net.probs_np(ep.X[t:t + 1], ep.avail[t:t + 1])[0]))
        return f
    if kind == "policy":                       # any la.control.policies.Policy over `names`
        from la.control.policies import FixedPolicy
        idx = {a.name: i for i, a in enumerate(policy.actions)}
        if any(n not in names for n in idx):
            raise ValueError("policy action set must be within the logged action set")
        if isinstance(policy, FixedPolicy):
            j = list(names).index(policy.action)
            return lambda ep, t: j

        def g(ep, t):
            if ep.feats[t] is None:
                raise ValueError("rule policies need logged features (store_features: true)")
            i, _ = policy.act(BlockFeatures.from_json(ep.feats[t]))
            return list(names).index(policy.actions[i].name)
        return g
    if kind == "oracle":
        return lambda ep, t: int(np.argmax(np.where(ep.avail[t], table_R[id(ep)][t], -np.inf)))
    raise ValueError(kind)


def evaluate_policy(eps: Sequence[SimEpisode], choose: Callable, names: Sequence[str],
                    label_mode: Optional[str] = None) -> dict:
    f1s, costs, rel, counts = [], [], [], np.zeros(len(names))
    for ep in eps:
        text, cost, acts = rollout(ep, choose)
        f1s.append(ep.f1(text, label_mode))
        costs.append(cost)
        rel.append(cost / max(1, ep.n_tokens))
        for a in acts:
            counts[a] += 1
    tot = max(1.0, counts.sum())
    return {"n": len(eps), "f1_miou": float(np.mean(f1s)) if f1s else None,
            "cost_mean": float(np.mean(costs)) if costs else None,
            "cost_per_logged_token": float(np.mean(rel)) if rel else None,
            "action_rate": {n: float(c / tot) for n, c in zip(names, counts)}}


def oracle_rewards(eps: Sequence[SimEpisode], table: BlockTable, lam: float) -> dict:
    """{id(ep): [T, A] block rewards} aligned with `sim_episodes` order == table episode order."""
    R = table.rewards(lam)
    out = {}
    for ei, ep in enumerate(eps):
        out[id(ep)] = R[table.ep == ei]
    return out


# --- sequential RL ---------------------------------------------------------------------------

@dataclass
class RLCfg:
    method: str = "ppo"                  # ppo | reinforce
    formulation: str = "multiplicative"  # multiplicative | lagrangian
    budget_frac: float = 0.5             # B = budget_frac * logged answer tokens
    alpha: float = 1.0
    mu0: float = 0.0
    mu_lr: float = 0.05
    iters: int = 200
    batch: int = 16
    lr: float = 1e-3
    ppo_epochs: int = 4
    clip: float = 0.2
    entropy: float = 0.01
    seed: int = 0
    label_mode: Optional[str] = None


def train_rl(eps: Sequence[SimEpisode], net: PolicyNet, cfg: RLCfg) -> tuple[PolicyNet, list[dict]]:
    torch = _torch()
    rng = np.random.default_rng(cfg.seed)
    opt = torch.optim.Adam(net.module.parameters(), lr=cfg.lr)
    mu = cfg.mu0
    log: list[dict] = []
    for it in range(cfg.iters):
        batch = [eps[int(i)] for i in rng.integers(0, len(eps), size=cfg.batch)]
        trajs = []
        for ep in batch:
            probs = net.probs_np(ep.X, ep.avail)
            sampled: list[int] = []

            def pick(e, t, probs=probs, sampled=sampled):
                p = probs[t] / probs[t].sum()
                a = int(rng.choice(len(p), p=p))
                sampled.append(a)
                return a
            text, cost, acts = rollout(ep, pick)
            f1 = ep.f1(text, cfg.label_mode)
            B = max(1.0, cfg.budget_frac * ep.n_tokens)
            R = (multiplicative_reward(f1, cost, B, cfg.alpha) if cfg.formulation == "multiplicative"
                 else lagrangian_reward(f1, cost, B, mu))
            n = len(acts)
            old = np.log(np.clip(probs[np.arange(n), acts], 1e-12, None))
            trajs.append({"X": ep.X[:n], "avail": ep.avail[:n], "a": np.asarray(acts),
                          "old": old, "R": R, "f1": f1, "cost_rel": cost / B})
        Rs = np.asarray([tr["R"] for tr in trajs])
        adv = (Rs - Rs.mean()) / (Rs.std() + 1e-8)
        X = torch.as_tensor(np.concatenate([tr["X"] for tr in trajs]))
        AV = torch.as_tensor(np.concatenate([tr["avail"] for tr in trajs]))
        A = torch.as_tensor(np.concatenate([tr["a"] for tr in trajs]))
        OLD = torch.as_tensor(np.concatenate([tr["old"] for tr in trajs]), dtype=torch.float32)
        ADV = torch.as_tensor(np.concatenate([np.full(len(tr["a"]), adv[i])
                                              for i, tr in enumerate(trajs)]), dtype=torch.float32)
        W = torch.as_tensor(np.concatenate([np.full(len(tr["a"]), 1.0 / len(tr["a"]))
                                            for tr in trajs]), dtype=torch.float32) / len(trajs)
        epochs = cfg.ppo_epochs if cfg.method == "ppo" else 1
        for _ in range(epochs):
            lg = _masked_logits(net, X, AV)
            logp_all = torch.log_softmax(lg, dim=-1)
            logp = logp_all.gather(1, A[:, None]).squeeze(1)
            ent = -(torch.softmax(lg, dim=-1) * logp_all).sum(dim=-1)
            if cfg.method == "ppo":
                ratio = torch.exp(logp - OLD)
                obj = torch.minimum(ratio * ADV, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * ADV)
            elif cfg.method == "reinforce":
                obj = logp * ADV
            else:
                raise ValueError(f"method {cfg.method!r}")
            loss = -((obj + cfg.entropy * ent) * W).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        cost_rel = float(np.mean([tr["cost_rel"] for tr in trajs]))
        if cfg.formulation == "lagrangian":
            mu = max(0.0, mu + cfg.mu_lr * (cost_rel - 1.0))
        log.append({"iter": it, "R": float(Rs.mean()), "f1": float(np.mean([tr["f1"] for tr in trajs])),
                    "cost_over_budget": cost_rel, "mu": mu})
    net.meta = dict(net.meta, learner=f"rl_{cfg.method}_{cfg.formulation}", rl_cfg=cfg.__dict__)
    return net, log


__all__ = ["load_episodes", "BlockTable", "build_table", "PolicyNet", "train_classifier",
           "ridge_q", "q_predict", "bandit_targets", "train_bandit", "SimEpisode",
           "sim_episodes", "rollout", "chooser", "evaluate_policy", "oracle_rewards", "RLCfg",
           "train_rl", "ACTION_NAMES"]
