#!/usr/bin/env python
"""Train and compare C7 controllers offline on collected episodes (CPU is enough).

    python scripts/c7_train.py --episodes RUN/episodes.jsonl [RUN2/episodes.jsonl ...] \
        --method classifier_ce --lam 0.02 --out DIR

Methods: classifier_ce | classifier_cs (oracle imitation), bandit_dr | bandit_ips (logged
action + propensities only), ppo | reinforce (episode reward F1@mIoU under a cost
formulation, replayed over the logged counterfactuals; --init warm-starts from a policy.pt),
none (baselines only).

Episodes are split by sample (hash of dataset/sample_id) into train / val (--val-frac). The
report (DIR/report.json, also printed) gives, on both parts, replayed F1@mIoU, cost and action
rates for: behaviour, each fixed action, stock hybrid thresholds, an optional threshold grid,
the block oracle (offline only) and the learned policy. Replay is approximate after the
first deviation from the behaviour (see la.control.learn); confirm on GPU with
scripts/c7_eval.py.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def is_val(ep: dict, frac: float, seed: int) -> bool:
    m = ep["meta"]
    ds = m.get("dataset") or m["sample"]["dataset"]
    sid = m.get("sample_id") or m["sample"]["sample_id"]
    h = hashlib.sha256(f"c7:{seed}:{ds}:{sid}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64 < frac


def floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes", nargs="+", required=True)
    ap.add_argument("--method", default="classifier_ce",
                    choices=["classifier_ce", "classifier_cs", "bandit_dr", "bandit_ips", "ppo",
                             "reinforce", "none"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--lam", type=float, default=0.02, help="cost weight per forward (block reward)")
    ap.add_argument("--fp-weight", type=float, default=1.0)
    ap.add_argument("--early-end-weight", type=float, default=1.0)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--max-weight", type=float, default=20.0, help="bandit: importance weight clip")
    ap.add_argument("--label-mode", default=None, help="episode F1 label mode (default per task)")
    # RL
    ap.add_argument("--formulation", default="multiplicative", choices=["multiplicative", "lagrangian"])
    ap.add_argument("--budget-frac", type=float, default=0.5)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--mu0", type=float, default=0.0)
    ap.add_argument("--mu-lr", type=float, default=0.05)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rl-lr", type=float, default=1e-3)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--init", help="policy.pt to warm-start RL from")
    # threshold grid (offline grid search of the hybrid trigger)
    ap.add_argument("--grid-prob", default="", help="e.g. 0.8,0.9,0.95")
    ap.add_argument("--grid-spread", default="", help="e.g. 30,60,100")
    ap.add_argument("--grid-on-trigger", default="redecode", help="e.g. redecode,verify_tau")
    args = ap.parse_args(argv)

    import numpy as np

    from la.control.learn import (PolicyNet, RLCfg, build_table, chooser, evaluate_policy,
                                  load_episodes, oracle_rewards, sim_episodes, train_bandit,
                                  train_classifier, train_rl)
    from la.control.policies import FixedPolicy, ThresholdPolicy
    from la.control.reward import UtilityCfg

    eps = load_episodes(args.episodes)
    if not eps:
        raise SystemExit("no episodes")
    names = tuple(eps[0]["meta"]["actions"])
    if any(tuple(e["meta"]["actions"]) != names for e in eps):
        raise SystemExit("episodes were collected with different action sets")
    tr = [e for e in eps if not is_val(e, args.val_frac, args.seed)]
    va = [e for e in eps if is_val(e, args.val_frac, args.seed)]
    print(f"[c7] {len(eps)} episodes: train {len(tr)} / val {len(va)}; actions {list(names)}")
    ucfg = UtilityCfg(fp_weight=args.fp_weight, early_end_weight=args.early_end_weight)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t_tr = build_table(tr, names, ucfg)
    net = None
    rl_log = None
    if args.method.startswith("classifier"):
        net = train_classifier(t_tr, args.lam, loss=args.method.split("_")[1], hidden=args.hidden,
                               epochs=args.epochs, lr=args.lr, seed=args.seed)
    elif args.method.startswith("bandit"):
        net = train_bandit(t_tr, args.lam, method=args.method.split("_")[1], hidden=args.hidden,
                           epochs=args.epochs, lr=args.lr, max_weight=args.max_weight, seed=args.seed)
    elif args.method in ("ppo", "reinforce"):
        s_tr = sim_episodes(tr, names)
        if args.init:
            net = PolicyNet.load(args.init)
        else:
            net = PolicyNet(t_tr.X.shape[1], names, args.hidden, seed=args.seed)
            net.fit_norm(t_tr.X)
        cfg = RLCfg(method=args.method, formulation=args.formulation, budget_frac=args.budget_frac,
                    alpha=args.alpha, mu0=args.mu0, mu_lr=args.mu_lr, iters=args.iters,
                    batch=args.batch, lr=args.rl_lr, entropy=args.entropy, seed=args.seed,
                    label_mode=args.label_mode)
        net, rl_log = train_rl(s_tr, net, cfg)
    if net is not None:
        net.meta.update({"episodes": args.episodes, "lam": args.lam, "method": args.method})
        net.save(str(out / "policy.pt"))

    report: dict = {"args": vars(args), "n_train": len(tr), "n_val": len(va), "parts": {}}
    grid = []
    if args.grid_prob or args.grid_spread:
        for p, s, a in itertools.product(floats(args.grid_prob) or [0.9],
                                         floats(args.grid_spread) or [60.0],
                                         args.grid_on_trigger.split(",")):
            grid.append((f"thr_p{p}_s{s:g}_{a}", ThresholdPolicy(
                {"default": {"prob_thr": p, "spread_thr": s, "on_trigger": a}}, names)))
    has_feats = all(b.get("features") is not None for e in eps for b in e["blocks"])
    for part, data in (("train", tr), ("val", va)):
        if not data:
            continue
        sims = sim_episodes(data, names)
        table = build_table(data, names, ucfg)
        res = {"behaviour": evaluate_policy(sims, chooser("behaviour", names), names, args.label_mode)}
        for n in names:
            res[f"fixed_{n}"] = evaluate_policy(
                sims, chooser("policy", names, policy=FixedPolicy(n, names)), names, args.label_mode)
        if has_feats and "accept" in names and "redecode" in names:
            res["stock_hybrid"] = evaluate_policy(
                sims, chooser("policy", names, policy=ThresholdPolicy(None, names)), names,
                args.label_mode)
            for gname, pol in grid:
                res[gname] = evaluate_policy(sims, chooser("policy", names, policy=pol), names,
                                             args.label_mode)
        res["oracle_block"] = evaluate_policy(
            sims, chooser("oracle", names, table_R=oracle_rewards(sims, table, args.lam)), names,
            args.label_mode)
        if net is not None:
            res["learned"] = evaluate_policy(sims, chooser("net", names, net=net), names,
                                             args.label_mode)
            a = np.argmax(net.probs_np(table.X, table.avail), axis=1)
            full = table.avail.all(axis=1)
            if full.any():
                res["learned"]["block_oracle_agreement"] = float(
                    (a[full] == table.oracle(args.lam)[full]).mean())
        report["parts"][part] = res
        print(f"\n[{part}] {len(data)} episodes")
        print(f"  {'policy':<34} {'F1@mIoU':>8} {'cost':>9} {'cost/tok':>9}")
        for k, v in res.items():
            print(f"  {k:<34} {v['f1_miou']:8.4f} {v['cost_mean']:9.1f} {v['cost_per_logged_token']:9.3f}")
    if rl_log is not None:
        report["rl_log"] = rl_log
    if net is not None:
        report["learner_meta"] = {k: v for k, v in net.meta.items() if k != "loss_hist"}
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\n[c7] wrote {out / 'report.json'}" + (f" and {out / 'policy.pt'}" if net else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
