"""Command line: ``python -m shoplearn train | evaluate | compare``."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Sequence

import numpy as np

from .checkpoint import CheckpointError, load, save
from lab08_core import (ShopParams, compare_strategies, greedy_policy, legal_mask,
                         run_value_iteration, score_policy)
from .learners import bellman_backup, epsilon_greedy, q_update
from .training import GAMMA, Settings, new_state, train


class UsageError(Exception):
    """Arguments that are valid one by one but do not fit together (e.g. a resume mismatch)."""


# --- argument types: each rejects a value outside its allowed range ----------------------------

def _int_at_least(low: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
        if value < low:
            raise argparse.ArgumentTypeError(f"must be an integer >= {low}, got {value}")
        return value
    return parse


def _float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("nan is not allowed")
    return value


def _alpha(text: str) -> float:
    value = _float(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def _half_life(text: str) -> float:
    value = _float(text)
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0 (or inf), got {text}")
    return value


def _epsilon(text: str) -> float:
    value = _float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m shoplearn",
                                     description="Q-learning for the Lab 08 shop, with checkpoints.")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train (or continue training) and write a checkpoint")
    t.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, integer >= 0")
    t.add_argument("--days", type=_int_at_least(1), required=True, help="days to train in this run")
    t.add_argument("--seed", type=_int_at_least(0), required=True, help="seed of the run")
    t.add_argument("--out", required=True, help="checkpoint file to write")
    t.add_argument("--resume", help="checkpoint to continue from")
    t.add_argument("--alpha", type=_alpha, help="first step size, default 0.5")
    t.add_argument("--half-life", type=_half_life, help="step-size half-life, default 50 (inf allowed)")
    t.add_argument("--epsilon", type=_epsilon, help="exploration, default 0.2")

    e = sub.add_parser("evaluate", help="print a JSON report of a checkpoint")
    e.add_argument("file", help="checkpoint file")

    c = sub.add_parser("compare", help="run the three routes of Lab 07 and print JSON")
    c.add_argument("--fee", type=_int_at_least(0), required=True)
    c.add_argument("--days", type=_int_at_least(1), required=True)
    c.add_argument("--n-seeds", type=_int_at_least(2), required=True)
    return parser


# --- commands ----------------------------------------------------------------------------------

def cmd_train(args: argparse.Namespace) -> None:
    if args.resume is None:
        settings = Settings(fee=args.fee, seed=args.seed,
                            alpha=0.5 if args.alpha is None else args.alpha,
                            half_life=50.0 if args.half_life is None else args.half_life,
                            epsilon=0.2 if args.epsilon is None else args.epsilon)
        ts = new_state(settings)
    else:
        ts = load(args.resume)
        saved = ts.settings
        for name, given, kept in (("fee", args.fee, saved.fee), ("seed", args.seed, saved.seed),
                                  ("alpha", args.alpha, saved.alpha),
                                  ("half-life", args.half_life, saved.half_life),
                                  ("epsilon", args.epsilon, saved.epsilon)):
            if given is not None and given != kept:
                raise UsageError(f"--{name} {given} does not match the checkpoint ({kept})")
    train(ts, args.days)
    save(ts, args.out)


def report(path: str) -> dict:
    ts = load(path)
    params = ts.settings.params
    mask = legal_mask(params)
    policy = greedy_policy(ts.q, mask)
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    s = ts.settings
    return {
        "days_trained": ts.days_trained,
        "fee": s.fee,
        "seed": s.seed,
        "alpha": s.alpha,
        "half_life": None if math.isinf(s.half_life) else s.half_life,
        "epsilon": s.epsilon,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": hashlib.sha256(np.ascontiguousarray(ts.q, dtype="<f8").tobytes()).hexdigest(),
    }


def cmd_compare(args: argparse.Namespace) -> dict:
    cmp = compare_strategies(ShopParams(order_fixed_cost=args.fee), GAMMA, backup=bellman_backup,
                             choose_action=epsilon_greedy, update=q_update, q_steps=args.days,
                             seeds=tuple(range(args.n_seeds)))
    routes = [{k: v for k, v in row.items() if k != "seconds_per_run"} for row in cmp.rows()]
    return {"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
            "optimum": cmp.optimum, "routes": routes}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the program; return the exit code. Errors print one line to stderr, no traceback."""
    args = build_parser().parse_args(argv)  # argparse exits with code 2 on a bad argument
    try:
        if args.command == "train":
            cmd_train(args)
        elif args.command == "evaluate":
            print(json.dumps(report(args.file)))
        else:
            print(json.dumps(cmd_compare(args)))
    except (CheckpointError, UsageError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
