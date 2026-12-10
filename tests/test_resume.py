"""The part that remembers: A days + B days must equal A + B days, without replaying A."""

import numpy as np
import pytest

from lab08_core import ShopParams, run_q_learning
from shoplearn import training
from shoplearn.checkpoint import load, save
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import GAMMA, Settings, new_state, train


@pytest.mark.parametrize("a,b", [(1, 1), (99, 1), (100, 1), (100, 100), (37, 263), (250, 750)])
def test_resume_through_file_equals_one_go(tmp_path, a, b):
    s = Settings(fee=100, seed=5)
    one_go = train(new_state(s), a + b)
    path = tmp_path / "ckpt.json"
    save(train(new_state(s), a), path)
    resumed = train(load(path), b)
    assert np.array_equal(resumed.q, one_go.q)
    assert np.array_equal(resumed.visits, one_go.visits)
    assert resumed.days_trained == a + b


def test_many_sessions_equal_one_go(tmp_path):
    s = Settings(fee=200, seed=9, alpha=0.4, half_life=float("inf"), epsilon=0.1)
    path = tmp_path / "ckpt.json"
    save(train(new_state(s), 10), path)
    for days in (90, 1, 150, 49):
        save(train(load(path), days), path)
    assert np.array_equal(load(path).q, train(new_state(s), 300).q)


def test_resume_does_not_replay_earlier_days(tmp_path, monkeypatch):
    path = tmp_path / "ckpt.json"
    save(train(new_state(Settings(fee=0, seed=1)), 500), path)
    calls = []
    real_update = training.q_update
    monkeypatch.setattr(training, "q_update", lambda *a: (calls.append(1), real_update(*a)))
    train(load(path), 20)
    assert len(calls) == 20  # only the new days are played


# --- a fresh run must build the same table as the supplied loop ---

def _q_of_run_q_learning(fee, days, seed, **kw):
    """The table `run_q_learning` builds: catch it through the update function it calls."""
    seen = {}

    def spy(q, *args):
        seen["q"] = q
        q_update(q, *args)

    run_q_learning(ShopParams(order_fixed_cost=fee), GAMMA, days, seed, epsilon_greedy, spy, **kw)
    return seen["q"]


@pytest.mark.parametrize("fee,days,seed", [(0, 1, 0), (100, 100, 1), (100, 250, 7), (200, 1234, 3)])
def test_train_matches_run_q_learning_bit_for_bit(fee, days, seed):
    ours = train(new_state(Settings(fee=fee, seed=seed)), days).q
    assert np.array_equal(ours, _q_of_run_q_learning(fee, days, seed))


def test_train_matches_run_q_learning_with_other_settings():
    s = Settings(fee=50, seed=2, alpha=0.3, half_life=float("inf"), epsilon=0.5)
    ours = train(new_state(s), 777).q
    ref = _q_of_run_q_learning(50, 777, 2, alpha=0.3, alpha_half_life=float("inf"), epsilon=0.5)
    assert np.array_equal(ours, ref)
