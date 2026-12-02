import math
import random
import pytest
from dsa_lab.backtracking import *
from dsa_lab.approximation import *
from dsa_lab.approximation.vertex_cover import _clean


@pytest.mark.parametrize("n", range(0, 9))
def test_nqueens_counts_and_validity(n):
    sols = solve_n_queens(n)
    assert len(sols) == KNOWN_COUNTS[n] == count_n_queens(n)
    assert all(is_valid_solution(s) for s in sols)
    assert len(set(sols)) == len(sols)


def test_nqueens_limits_and_errors():
    assert len(solve_n_queens(8, max_solutions=3)) == 3
    assert solve_n_queens(2) == [] and solve_n_queens(3) == []
    with pytest.raises(ValueError):
        solve_n_queens(-1)
    assert not is_valid_solution((0, 1)) and not is_valid_solution((0, 0))
    assert render_board((1, 3, 0, 2)).count("Q") == 4


def test_nqueens_pruning_beats_brute_force():
    _, nodes = n_queens_with_stats(8)
    assert nodes < 8 ** 8


def test_hamiltonian_found_and_verified():
    adj = adjacency_from_edges(5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2)])
    cyc = hamiltonian_cycle(adj)
    assert is_hamiltonian_cycle(adj, cyc) and sorted(cyc) == list(range(5))
    assert count_hamiltonian_cycles(adj) == 1


def test_hamiltonian_negative_and_trivial_cases():
    assert hamiltonian_cycle(adjacency_from_edges(6, [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5)])) is None   # star
    assert hamiltonian_cycle(adjacency_from_edges(4, [(0, 1), (1, 2), (2, 3)])) is None                     # path
    assert hamiltonian_cycle([]) is None
    assert hamiltonian_cycle(adjacency_from_edges(1, [])) == [0]
    assert hamiltonian_cycle(adjacency_from_edges(2, [(0, 1)])) is None
    assert hamiltonian_cycle(adjacency_from_edges(4, [(0, 1), (2, 3)])) is None                              # disconnected
    with pytest.raises(ValueError):
        adjacency_from_edges(3, [(0, 5)])


def test_hamiltonian_complete_graphs():
    for n in range(3, 8):
        adj = adjacency_from_edges(n, [(i, j) for i in range(n) for j in range(i + 1, n)])
        assert is_hamiltonian_cycle(adj, hamiltonian_cycle(adj))
        assert count_hamiltonian_cycles(adj) == math.factorial(n - 1) // 2


def _dist(n, seed):
    r = random.Random(seed)
    return distance_matrix([(r.random(), r.random()) for _ in range(n)])


@pytest.mark.parametrize("n,seed", [(5, 1), (6, 2), (7, 3), (8, 4)])
def test_branch_and_bound_equals_brute_force_and_prunes(n, seed):
    d = _dist(n, seed)
    bb = branch_and_bound_tsp(d)
    _, best, nodes = brute_force_tsp(d)
    assert bb["length"] == pytest.approx(best)
    assert tour_length(d, bb["tour"]) == pytest.approx(bb["length"])
    assert sorted(bb["tour"]) == list(range(n))
    assert bb["nodes_explored"] <= nodes


def test_branch_bound_guards_and_trivial():
    assert branch_and_bound_tsp([])["tour"] == []
    assert branch_and_bound_tsp([[0]])["length"] == 0
    with pytest.raises(ValueError):
        brute_force_tsp(_dist(11, 1), max_n=10)
    with pytest.raises(ValueError):
        branch_and_bound_tsp(_dist(15, 1))


# ---------------- vertex cover ----------------
def test_vertex_cover_valid_and_within_factor_two():
    r = random.Random(7)
    for _ in range(40):
        n = r.randint(2, 9)
        edges = [(i, j) for i in range(n) for j in range(i + 1, n) if r.random() < 0.4]
        cover, matching = vertex_cover_2approx(edges)
        assert is_vertex_cover(edges, cover)
        opt = exact_vertex_cover(edges)
        assert is_vertex_cover(edges, opt)
        assert len(cover) <= 2 * max(len(opt), 0)
        assert len(cover) == 2 * len(matching)


def test_vertex_cover_edge_cases():
    assert vertex_cover_2approx([]) == (set(), [])
    assert exact_vertex_cover([]) == set()
    assert vertex_cover_2approx([(1, 1)])[0] == set()     # self-loops ignored
    assert len(vertex_cover_2approx([(0, 1)])[0]) == 2 and len(exact_vertex_cover([(0, 1)])) == 1
    with pytest.raises(ValueError):
        exact_vertex_cover([(i, i + 1) for i in range(30)])
    assert _clean([(1, 1), (1, 2)]) == [(1, 2)]


# ---------------- set cover ----------------
def test_set_cover_greedy_valid_and_within_harmonic_bound():
    r = random.Random(3)
    for _ in range(40):
        universe = set(range(12))
        subsets = [set(r.sample(range(12), r.randint(1, 6))) for _ in range(9)]
        subsets.append(set(range(12)) - subsets[0])  # make sure a cover exists
        subsets.append(subsets[0])
        g = greedy_set_cover(universe, subsets)
        assert is_set_cover(universe, subsets, g)
        opt = exact_set_cover(universe, subsets)
        assert len(g) <= harmonic_bound(max(len(s) for s in subsets)) * len(opt) + 1e-9


def test_set_cover_edge_cases():
    assert greedy_set_cover([], [{1}]) == [] and exact_set_cover([], [{1}]) == []
    with pytest.raises(ValueError):
        greedy_set_cover({1, 2, 3}, [{1}, {2}])
    with pytest.raises(ValueError):
        greedy_set_cover({1}, [])
    with pytest.raises(ValueError):
        exact_set_cover({1, 2}, [{1}])
    with pytest.raises(ValueError):
        exact_set_cover({1}, [{1}] * 30)


def test_set_cover_greedy_can_be_suboptimal():
    u, s = greedy_worst_case_instance(4)
    assert len(exact_set_cover(u, s)) == 2 and len(greedy_set_cover(u, s)) > 2


# ---------------- TSP approximation ----------------
def test_tsp_mst_two_approx_guarantee():
    for seed in range(8):
        r = random.Random(seed)
        pts = [(r.random() * 10, r.random() * 10) for _ in range(7)]
        tour, length = mst_2approx_tsp(pts)
        _, opt = exact_tsp(pts)
        _, w = minimum_spanning_tree(distance_matrix(pts))
        assert sorted(tour) == list(range(7))
        assert opt - 1e-9 <= length <= 2 * w + 1e-9 <= 2 * opt + 1e-9


def test_tsp_trivial_and_guards():
    assert mst_2approx_tsp([]) == ([], 0.0)
    assert mst_2approx_tsp([(0, 0)]) == ([0], 0.0)
    assert nearest_neighbor_tsp([(0, 0), (3, 4)])[1] == pytest.approx(10)
    with pytest.raises(ValueError):
        exact_tsp([(i, i) for i in range(12)], max_n=9)
    assert tours_to_check(10) == 362880
