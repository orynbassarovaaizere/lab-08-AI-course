"""Q-learning that can stop and continue: the loop of ``run_q_learning``, split into sessions.

``TrainState`` holds everything the loop needs to take its next day. ``new_state`` builds it
exactly as ``run_q_learning`` starts, and ``train`` runs the same loop body for more days.
Training A days and then B more gives the same table, bit for bit, as A + B days at once,
because nothing the loop depends on is left out of ``TrainState``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from .learners import epsilon_greedy, q_update

GAMMA = 0.95


@dataclass
class Settings:
    """What a run was started with. They must stay the same for the whole run."""

    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    @property
    def params(self) -> ShopParams:
        return ShopParams(order_fixed_cost=self.fee)


@dataclass
class TrainState:
    """Everything needed to continue: settings, the table, visit counts, the shop, the agent."""

    settings: Settings
    days_trained: int
    q: np.ndarray            # (11, 11), -inf where the order does not fit
    visits: np.ndarray       # (11, 11), updates of each (stock, order) pair so far
    env: InventoryEnv        # stock, day of the episode and demand generator
    agent_rng: np.random.Generator  # exploration generator of epsilon_greedy

    @property
    def mask(self) -> np.ndarray:
        return legal_mask(self.settings.params)


def new_state(settings: Settings) -> TrainState:
    """Day 0, set up exactly as ``run_q_learning`` sets up its loop."""
    params = settings.params
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    env = InventoryEnv(params)
    env.reset(seed=env_seed)
    return TrainState(settings, 0, q, np.zeros(mask.shape), env,
                      np.random.default_rng(agent_seed))


def train(ts: TrainState, days: int) -> TrainState:
    """Run ``days`` more days of the ``run_q_learning`` loop on ``ts`` (changed in place)."""
    s = ts.settings
    mask = ts.mask
    q, visits, env, rng = ts.q, ts.visits, ts.env, ts.agent_rng
    state = env.get_state()["stock"]  # the loop's `state` is always the stock on the shelf
    for _ in range(days):
        action = int(epsilon_greedy(q, state, s.epsilon, mask, rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = s.alpha / (1.0 + visits[state, action] / s.half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()  # seed=None keeps the demand stream going
    ts.days_trained += days
    return ts
