"""The three Lab 07 functions, against the supplied checks."""

import pytest

from lab08_core import ShopParams, check_bellman_backup, check_q_learning, run_value_iteration
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
GAMMA = 0.95


def test_bellman_backup_passes_supplied_check():
    check_bellman_backup(bellman_backup)


def test_q_learning_functions_pass_supplied_check():
    check_q_learning(epsilon_greedy, q_update)


def test_value_iteration_reaches_lab07_optimum():
    assert run_value_iteration(ShopParams(), GAMMA, bellman_backup).score == pytest.approx(8460.2, abs=0.05)

