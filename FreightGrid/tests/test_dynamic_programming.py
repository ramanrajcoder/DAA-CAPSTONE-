import itertools
import random

import pytest

from freight_operations.dynamic_programming import longest_common_subsequence, matrix_chain_order
from freight_operations.knapsack import knapsack_memoization, knapsack_tabulation, knapsack_two_constraints


def brute_force(weights, values, capacity):
    best = 0
    for mask in itertools.product([0, 1], repeat=len(weights)):
        if sum(w for w, m in zip(weights, mask) if m) <= capacity:
            best = max(best, sum(v for v, m in zip(values, mask) if m))
    return best


def test_knapsack_textbook_case():
    for solver in (knapsack_tabulation, knapsack_memoization):
        result = solver([1, 3, 4, 5], [1, 4, 5, 7], 7)
        assert result.best_value == 9
        assert result.total_weight <= 7
        assert sum([1, 4, 5, 7][i] for i in result.selected_indices) == 9


def test_knapsack_random_against_brute_force():
    rng = random.Random(11)
    for _ in range(40):
        n = rng.randint(0, 9)
        weights = [rng.randint(0, 12) for _ in range(n)]
        values = [rng.randint(0, 30) for _ in range(n)]
        capacity = rng.randint(0, 30)
        expected = brute_force(weights, values, capacity)
        for solver in (knapsack_tabulation, knapsack_memoization):
            result = solver(weights, values, capacity)
            assert result.best_value == expected
            assert sum(weights[i] for i in result.selected_indices) <= capacity
            assert sum(values[i] for i in result.selected_indices) == expected


def test_knapsack_edge_cases():
    assert knapsack_tabulation([], [], 10).best_value == 0
    assert knapsack_memoization([], [], 10).selected_indices == []
    assert knapsack_tabulation([5], [10], 0).best_value == 0
    assert knapsack_tabulation([5], [10], 4).selected_indices == []
    assert knapsack_memoization([2, 2], [3, 3], 4).best_value == 6


def test_knapsack_invalid_inputs():
    for solver in (knapsack_tabulation, knapsack_memoization):
        with pytest.raises(ValueError):
            solver([1, 2], [1], 5)
        with pytest.raises(ValueError):
            solver([1], [1], -1)
        with pytest.raises(ValueError):
            solver([-1], [1], 5)


def test_memoization_visits_fewer_states_than_table():
    weights = [10, 20, 30]
    result = knapsack_memoization(weights, [60, 100, 120], 500)
    assert result.subproblems_computed < len(weights) * 501


def test_memoization_handles_deep_recursion():
    # 1200 items => recursion depth 1200, above Python's default limit of 1000
    assert knapsack_memoization([1] * 1200, [1] * 1200, 30).best_value == 30


def test_knapsack_table_returned_on_request():
    result = knapsack_tabulation([2, 3], [3, 4], 5, keep_table=True)
    assert len(result.table) == 3 and len(result.table[0]) == 6


def test_two_constraint_against_brute_force():
    rng = random.Random(5)
    for _ in range(40):
        n = rng.randint(0, 8)
        weights = [rng.randint(0, 10) for _ in range(n)]
        volumes = [rng.randint(0, 8) for _ in range(n)]
        values = [rng.randint(1, 20) for _ in range(n)]
        cap_w, cap_v = rng.randint(0, 25), rng.randint(0, 20)
        best = 0
        for mask in itertools.product([0, 1], repeat=n):
            if (sum(w for w, m in zip(weights, mask) if m) <= cap_w
                    and sum(v for v, m in zip(volumes, mask) if m) <= cap_v):
                best = max(best, sum(x for x, m in zip(values, mask) if m))
        result = knapsack_two_constraints(weights, volumes, values, cap_w, cap_v)
        assert result.best_value == best
        assert sum(weights[i] for i in result.selected_indices) <= cap_w
        assert sum(volumes[i] for i in result.selected_indices) <= cap_v
        assert sum(values[i] for i in result.selected_indices) == best


def test_matrix_chain_known_answers():
    assert matrix_chain_order([30, 35, 15, 5, 10, 20, 25]).minimum_multiplications == 15125
    result = matrix_chain_order([10, 30, 5, 60])
    assert result.minimum_multiplications == 4500 and result.parenthesization == "((A1 x A2) x A3)"
    assert matrix_chain_order([5, 10]).minimum_multiplications == 0
    assert matrix_chain_order([5, 10]).parenthesization == "A1"


def test_matrix_chain_invalid():
    with pytest.raises(ValueError):
        matrix_chain_order([5])
    with pytest.raises(ValueError):
        matrix_chain_order([5, 0, 3])


def test_lcs_known_answers():
    assert longest_common_subsequence("ABCBDAB", "BDCABA").length == 4
    assert longest_common_subsequence("AGGTAB", "GXTXAYB").subsequence == "GTAB"
    assert longest_common_subsequence("", "ABC").length == 0
    assert longest_common_subsequence("ABC", "XYZ").subsequence == ""
    result = longest_common_subsequence(["Delhi", "Agra", "Kanpur"], ["Agra", "Kanpur", "Patna"])
    assert result.subsequence == ["Agra", "Kanpur"]


def test_lcs_result_is_a_subsequence_of_both():
    rng = random.Random(2)
    for _ in range(30):
        a = "".join(rng.choice("ABC") for _ in range(rng.randint(0, 12)))
        b = "".join(rng.choice("ABC") for _ in range(rng.randint(0, 12)))
        result = longest_common_subsequence(a, b)
        for source in (a, b):
            it = iter(source)
            assert all(ch in it for ch in result.subsequence)
        assert len(result.subsequence) == result.length
