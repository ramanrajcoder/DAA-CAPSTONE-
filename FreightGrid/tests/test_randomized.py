import random
import pytest
from dsa_lab.randomized import *


@pytest.mark.parametrize("data", [[], [1], [2, 1], [5] * 20, list(range(100)), list(range(100, 0, -1)),
                                  [random.Random(i).randint(-50, 50) for i in range(300)]])
def test_quicksort_matches_sorted(data):
    assert randomized_quicksort(data, seed=1) == sorted(data)


def test_quicksort_does_not_mutate_input_and_is_reproducible():
    data = [3, 1, 2, 3, 0]
    copy = list(data)
    a = randomized_quicksort_stats(data, seed=5)
    b = randomized_quicksort_stats(data, seed=5)
    assert data == copy and a == b


def test_quicksort_sorted_input_is_not_quadratic():
    n = 2000
    _, comps = randomized_quicksort_stats(list(range(n)), seed=3)
    assert comps < 20 * n * 11  # far below n^2 = 4,000,000


def test_quickselect_all_k():
    data = [random.Random(2).randint(0, 30) for _ in range(60)]
    srt = sorted(data)
    for k in range(len(data)):
        assert randomized_quickselect(data, k, seed=k) == srt[k]


def test_quickselect_errors():
    with pytest.raises(IndexError):
        randomized_quickselect([], 0)
    with pytest.raises(IndexError):
        randomized_quickselect([1, 2], 2)
    with pytest.raises(IndexError):
        randomized_quickselect([1, 2], -1)


def test_karger_finds_known_min_cut():
    n, edges = two_cliques_graph(5, 2)
    assert exact_min_cut_bruteforce(n, edges) == 2
    assert karger_min_cut(n, edges, seed=1)["cut_size"] == 2


def test_karger_matches_bruteforce_on_random_graphs():
    for s in range(6):
        edges = random_connected_graph(8, 8, seed=s)
        res = karger_min_cut(8, edges, trials=400, seed=s)
        assert res["cut_size"] == exact_min_cut_bruteforce(8, edges)
        assert len(res["cut_edges"]) == res["cut_size"]


def test_karger_edge_cases():
    assert karger_min_cut(2, [(0, 1), (0, 1), (0, 1)], trials=3, seed=0)["cut_size"] == 3
    assert karger_min_cut(4, [(0, 1), (2, 3)], trials=5, seed=0)["cut_size"] == 0  # disconnected
    with pytest.raises(ValueError):
        karger_single_trial(1, [], random.Random(0))
    assert success_probability_lower_bound(10) == pytest.approx(2 / 90)
    assert trials_for_failure_probability(10, 0.01) >= 1


def test_karger_reproducible():
    e = random_connected_graph(9, 9, 1)
    assert karger_min_cut(9, e, 20, seed=4) == karger_min_cut(9, e, 20, seed=4)


def test_las_vegas_always_correct_monte_carlo_may_fail():
    out = compare_monte_carlo_las_vegas(n=500, trials=3000, k=2, seed=1)
    assert out["las_vegas_error_rate"] == 0
    assert 1.6 < out["las_vegas_mean_probes"] < 2.4
    assert 0.18 < out["monte_carlo_error_rate"] < 0.32  # theory: 0.25
    rng = random.Random(0)
    with pytest.raises(ValueError):
        las_vegas_find_one([0, 0, 0], rng)
    arr = [0, 1, 0, 1]
    i, probes = las_vegas_find_one(arr, rng)
    assert arr[i] == 1 and probes >= 1


def test_miller_rabin():
    primes = [2, 3, 5, 97, 7919, 1_000_000_007, 2 ** 61 - 1]
    composites = [0, 1, 4, 100, 561, 1_000_000_007 * 3, 2 ** 61 + 1]
    assert all(miller_rabin(p, 12, seed=1) for p in primes)
    assert not any(miller_rabin(c, 12, seed=1) for c in composites)


def test_universal_hash_range_and_reproducibility():
    h1, h2 = UniversalHash(17, seed=3), UniversalHash(17, seed=3)
    assert all(0 <= h1(k) < 17 and h1(k) == h2(k) for k in range(1000))
    with pytest.raises(ValueError):
        UniversalHash(0)


def test_universal_pair_collision_probability_near_one_over_m():
    p = empirical_pair_collision_probability(12345, 98765, 16, trials=6000, seed=1)
    assert 0.03 < p < 0.10  # 1/16 = 0.0625
    with pytest.raises(ValueError):
        empirical_pair_collision_probability(1, 1, 8)


def test_universal_hash_table_and_adversarial_keys():
    t = UniversalHashTable(8, seed=1)
    for k in range(100):
        assert t.insert(k)
    assert not t.insert(5) and len(t) == 100 and t.search(99) and not t.search(1000)
    assert t.delete(5) and not t.delete(5) and not t.search(5)
    res = collision_experiment(m=32, n_keys=32, trials=50, seed=2)
    assert res["fixed_hash_max_chain"] == 32 and res["universal_mean_max_chain"] < 10
