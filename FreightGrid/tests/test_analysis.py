import math
import numpy as np
import pytest
from dsa_lab.analysis import *


# ---------------- dynamic array / amortized ----------------
def test_dynamic_array_contents_and_capacity():
    a = DynamicArray()
    for i in range(100):
        a.append(i)
    assert a.to_list() == list(range(100)) and len(a) == 100 and a.capacity >= 100
    assert a[0] == 0 and a[-1] == 99
    with pytest.raises(IndexError):
        a[100]
    with pytest.raises(ValueError):
        DynamicArray(0)
    with pytest.raises(ValueError):
        DynamicArray(growth_factor=1.0)


def test_empty_array_pop_and_shrink():
    a = DynamicArray()
    with pytest.raises(IndexError):
        a.pop()
    s = DynamicArray(shrink=True)
    for i in range(64):
        s.append(i)
    big = s.capacity
    for _ in range(60):
        s.pop()
    assert s.to_list() == [0, 1, 2, 3] and s.capacity < big and s.capacity >= len(s)


@pytest.mark.parametrize("n", [1, 2, 3, 10, 100, 1000, 4096, 5000])
def test_aggregate_method_bound_is_3n(n):
    r = aggregate_analysis(n)
    assert r["total_work"] < 3 * n and r["amortized_per_op"] < 3
    assert r["max_single_op"] <= n


def test_aggregate_empty_and_resizes_are_powers_of_two():
    assert aggregate_analysis(0)["total_work"] == 0
    r = aggregate_analysis(100)
    assert [new for _, _, new in r["resizes"]] == [2, 4, 8, 16, 32, 64, 128]


def test_accounting_method_three_credits_suffice_two_do_not():
    assert accounting_method(2000, 3)["always_nonnegative"]
    assert not accounting_method(2000, 2)["always_nonnegative"]


def test_potential_method_amortized_is_constant_three():
    r = potential_method(1000)
    assert set(r["amortized"]) == {3} and r["phi_final_ge_initial"]
    assert potential_method(0)["amortized"] == []
    assert all(row["phi_after"] >= row["phi_before"] - 2 * row["actual"] for row in r["rows"])


def test_additive_growth_is_quadratic_vs_doubling_linear():
    small, big = compare_growth_strategies(1000), compare_growth_strategies(4000)
    assert big["doubling_total"] / small["doubling_total"] < 5
    assert big["additive_total"] / small["additive_total"] > 12


# ---------------- master theorem ----------------
@pytest.mark.parametrize("a,b,c,k,theta,case", [
    (1, 2, 0, 0, "Θ(log n)", "Case 2"), (2, 2, 1, 0, "Θ(n log n)", "Case 2"), (3, 2, 1, 0, "Θ(n^1.58496)", "Case 1"),
    (7, 2, 2, 0, "Θ(n^2.80735)", "Case 1"), (4, 2, 3, 0, "Θ(n^3)", "Case 3"), (2, 2, 1, 1, "Θ(n log^2 n)", "Case 2"),
    (1, 2, 1, 0, "Θ(n)", "Case 3"), (2, 2, 2, 0, "Θ(n^2)", "Case 3"),
])
def test_master_theorem(a, b, c, k, theta, case):
    r = solve_master(a, b, c, k)
    assert r.theta == theta and r.case == case


def test_master_theorem_errors_and_extended_cases():
    with pytest.raises(ValueError):
        solve_master(0.5, 2, 1)
    with pytest.raises(ValueError):
        solve_master(2, 1, 1)
    assert "log log n" in solve_master(2, 2, 1, -1).theta
    assert solve_master(2, 2, 1, -2).theta == "Θ(n)"


def test_recursion_tree_totals_match_exact_recurrence():
    rows, total = recursion_tree(2, 2, 1, 64)
    assert [r["nodes"] for r in rows] == [1, 2, 4, 8, 16, 32, 64]
    assert all(r["work_level"] == 64 for r in rows)
    assert total == evaluate_recurrence(2, 2, lambda n: n, 64) + 0 or total == pytest.approx(7 * 64)
    with pytest.raises(ValueError):
        recursion_tree(0, 2, 1, 8)


def test_evaluate_recurrence_and_substitution():
    assert evaluate_recurrence(1, 2, lambda n: 1, 1024) == 11            # log2(1024) + base
    assert evaluate_recurrence(2, 2, lambda n: n, 1) == 1
    ok, bad = verify_substitution(2, 2, lambda n: n, lambda n: n * math.log2(n), 2.0, 2, 1500)
    assert ok and bad is None
    ok, bad = verify_substitution(2, 2, lambda n: n, lambda n: n, 2.0, 2, 1500)    # T(n) = O(n) is FALSE
    assert not ok and bad is not None


# ---------------- growth ----------------
def test_growth_models_ordering_and_checks():
    t = growth_table([2, 10, 20])
    assert t["O(log n)"][2] < t["O(n)"][2] < t["O(n log n)"][2] < t["O(n^2)"][2] < t["O(n^3)"][2] < t["O(2^n)"][2] < t["O(n!)"][2]
    assert MODELS["O(n!)"](200) == float("inf")
    f = lambda n: 3 * n * n + 10 * n + 5
    g = lambda n: n * n
    assert check_big_theta(f, g, 3, 4, 12) and not check_big_o(f, g, 3, 1) and not check_big_theta(f, lambda n: n, 1, 2, 5)
    assert ops_to_time(float("inf")) == "astronomical" and "s" in ops_to_time(1e9) and ops_to_time(0) == "<1 ns"


# ---------------- complexity classes ----------------
def test_graph_coloring():
    tri = [(0, 1), (1, 2), (0, 2)]
    assert k_colorable(3, tri, 2)[0] is None
    col, _ = k_colorable(3, tri, 3)
    assert is_proper_coloring(3, tri, col)
    k4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    assert chromatic_number(4, k4) == 4 and chromatic_number(4, [(0, 1), (1, 2), (2, 3), (3, 0)]) == 2
    assert chromatic_number(0, []) == 0 and chromatic_number(3, []) == 1
    assert k_colorable(0, [], 1)[0] == [] and k_colorable(2, [(0, 1)], 0)[0] is None and k_colorable(2, [(0, 0)], 3)[0] is None
    g = greedy_coloring(5, [(i, (i + 1) % 5) for i in range(5)])
    assert is_proper_coloring(5, [(i, (i + 1) % 5) for i in range(5)], g)
    assert not is_proper_coloring(2, [(0, 1)], [0, 0])
    with pytest.raises(ValueError):
        k_colorable(30, [], 3)


def test_tsp_certificate_verification():
    d = [[0, 1, 2], [1, 0, 1], [2, 1, 0]]
    assert verify_tsp_certificate(d, [0, 1, 2], 4) and not verify_tsp_certificate(d, [0, 1, 2], 3.9)
    assert not verify_tsp_certificate(d, [0, 1, 1], 100) and not verify_tsp_certificate(d, [0, 1], 100)
    assert search_space_size(5)["tours"] == 24 and "P" in CLASS_NOTES and len(TABLE) > 5


# ---------------- cache ----------------
def test_lru_simulation():
    assert simulate_lru_cache([], 4, 64)["hit_rate"] == 0
    r = simulate_lru_cache([0, 8, 16, 0], cache_lines=2, line_size=64)
    assert r == dict(hits=3, misses=1, hit_rate=0.75)
    evict = simulate_lru_cache([0, 64, 128, 0], cache_lines=2, line_size=64)
    assert evict["hits"] == 0                                          # line 0 was evicted
    with pytest.raises(ValueError):
        simulate_lru_cache([1], 0, 64)


def test_row_major_beats_column_major_in_simulation():
    row = simulate_lru_cache(matrix_addresses(64, "row"), 32, 64)["hit_rate"]
    col = simulate_lru_cache(matrix_addresses(64, "col"), 32, 64)["hit_rate"]
    blk = simulate_lru_cache(blocked_addresses(64, 8), 32, 64)["hit_rate"]
    assert row == pytest.approx(0.875) and col < 0.2 and blk > col
    assert sorted(matrix_addresses(8, "row")) == sorted(matrix_addresses(8, "col")) == sorted(blocked_addresses(8, 4))
    with pytest.raises(ValueError):
        list(matrix_addresses(4, "diag"))


@pytest.mark.parametrize("shape", [(1, 1), (7, 5), (48, 40), (33, 100), (0, 0)])
def test_transposes_correct(shape):
    a = np.arange(shape[0] * shape[1]).reshape(shape)
    for f in (transpose_naive, transpose_blocked, transpose_oblivious):
        assert np.array_equal(f(a), a.T)


def test_traversal_timing_runs():
    r = traversal_timing(200, repeats=1)
    assert r["row_major_s"] > 0 and r["column_major_s"] > 0
