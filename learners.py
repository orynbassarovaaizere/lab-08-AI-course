"""My three functions from Lab 07: value iteration's backup, Q-learning's choice and update."""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray,
                   v: np.ndarray, gamma: float) -> np.ndarray:
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2].

    ``p_next`` has shape (actions, states, states), ``reward`` and ``mask`` (states, actions),
    ``v`` (states,). Orders that do not fit get ``-inf``.
    """
    expected_next = (p_next @ v).T          # (actions, states) -> (states, actions)
    q = reward + gamma * expected_next
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability epsilon a uniformly random order that fits, otherwise the best one.

    Ties between equally good orders go to the smaller order (``argmax`` takes the first).
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """One Q-learning step on ``q[state, action]``, in place.

    The shop has no end state, so the target always looks ahead, also on the day the 100-day
    calendar cuts the episode (truncation, not termination).
    """
    best_next = q[next_state, mask[next_state]].max()
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
