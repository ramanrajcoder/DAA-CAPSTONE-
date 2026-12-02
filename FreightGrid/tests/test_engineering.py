import itertools
import random

import pytest

from dsa_lab.engineering import (
    PrefixSums, SparseTable, compare_implementations, duplicate_pairs_after, duplicate_pairs_before,
    fast_read_ints, max_subarray_sum, min_capacity_binary_search_on_answer, profile_callable,
    refactoring_report, subset_sums_bitmask, two_sum_sorted,
)


def test_prefix_sums_and_sparse_table_match_brute_force():
    rng = random.Random(3)
    data = [rng.randint(-50, 50) for _ in range(60)]
    ps, st = PrefixSums(data), SparseTable(data)
    for _ in range(200):
        l = rng.randrange(60); r = rng.randrange(l, 60)
        assert ps.range_sum(l, r) == sum(data[l:r + 1])
        assert st.range_min(l, r) == min(data[l:r + 1])
    with pytest.raises(IndexError):
        ps.range_sum(5, 2)


def test_two_sum_kadane_binary_search_bitmask():
    assert two_sum_sorted([1, 3, 4, 8, 11], 12) in {(0, 4), (2, 3)}
    assert two_sum_sorted([1, 2], 10) is None
    rng = random.Random(5)
    for _ in range(100):
        a = [rng.randint(-9, 9) for _ in range(rng.randint(1, 12))]
        brute = max(sum(a[i:j]) for i in range(len(a)) for j in range(i + 1, len(a) + 1))
        assert max_subarray_sum(a) == brute
    assert min_capacity_binary_search_on_answer([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 5) == 15
    assert sorted(subset_sums_bitmask([1, 2, 4])) == list(range(8))
    with pytest.raises(ValueError):
        subset_sums_bitmask(list(range(21)))
    assert fast_read_ints("3 -4\n 5") == [3, -4, 5]


def test_refactoring_equivalent_and_report():
    rng = random.Random(1)
    for _ in range(50):
        values = [rng.randint(0, 15) for _ in range(rng.randint(0, 40))]
        assert duplicate_pairs_before(values) == duplicate_pairs_after(values) or \
            set(duplicate_pairs_before(values)) == set(duplicate_pairs_after(values))
    report = refactoring_report([rng.randint(0, 2000) for _ in range(1500)])
    assert report["same_set"] and report["before_s"] > 0


def test_profile_callable_real_measurements():
    out = profile_callable(lambda: sum(i * i for i in range(20000)), repeats=2)
    assert out["best_s"] > 0 and out["peak_memory_kb"] >= 0 and out["hot_spots"]
    rows = compare_implementations({"a": lambda d: sum(d), "b": lambda d: sum(x for x in d)},
                                   lambda n: list(range(n)), [100, 200])
    assert len(rows) == 4 and all(r["same_result"] for r in rows)
