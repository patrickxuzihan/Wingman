from itertools import permutations

import numpy as np
import pytest

from wingman.assignment import linear_sum_assignment, match_with_gate


def brute_force_min(cost: np.ndarray) -> float:
    if cost.shape[0] > cost.shape[1]:
        cost = cost.T
    n, m = cost.shape
    return min(sum(cost[i, cols[i]] for i in range(n)) for cols in permutations(range(m), n))


@pytest.mark.parametrize("shape", [(1, 1), (1, 4), (2, 3), (3, 2), (4, 4), (3, 5), (5, 3)])
@pytest.mark.parametrize("integer_costs", [False, True])
def test_matches_brute_force(shape: tuple[int, int], integer_costs: bool) -> None:
    rng = np.random.default_rng(sum(shape) + integer_costs)
    for _ in range(25):
        if integer_costs:  # many ties
            cost = rng.integers(0, 3, size=shape).astype(float)
        else:
            cost = rng.uniform(0.0, 10.0, size=shape)
        rows, cols = linear_sum_assignment(cost)
        assert len(rows) == min(shape)
        assert len(set(rows.tolist())) == len(rows)
        assert len(set(cols.tolist())) == len(cols)
        assert rows.tolist() == sorted(rows.tolist())
        assert cost[rows, cols].sum() == pytest.approx(brute_force_min(cost))


def test_empty_matrix() -> None:
    rows, cols = linear_sum_assignment(np.zeros((0, 3)))
    assert rows.size == 0
    assert cols.size == 0


def test_rejects_non_finite_costs() -> None:
    with pytest.raises(ValueError, match="finite"):
        linear_sum_assignment([[0.0, np.inf]])


def test_gate_prefers_more_matches_over_lower_cost() -> None:
    cost = np.array([[0.0, 5.0], [1.0, 0.0]])
    feasible = np.array([[True, True], [True, False]])
    assert sorted(match_with_gate(cost, feasible)) == [(0, 1), (1, 0)]


def test_gate_never_returns_infeasible_pairs() -> None:
    cost = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert match_with_gate(cost, np.zeros((2, 2), dtype=bool)) == []
    assert match_with_gate(cost, np.array([[False, True], [False, False]])) == [(0, 1)]


def test_gate_rejects_negative_costs() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        match_with_gate([[-1.0]], [[True]])
