import pytest
from dsa_lab.parallel import *


TEXT = "the quick brown fox\njumps over the lazy dog\nThe DOG barks, and the fox runs!"


@pytest.mark.parametrize("workers", [1, 2, 3])
@pytest.mark.parametrize("combiner", [True, False])
def test_word_count_matches_counter(workers, combiner):
    res = word_count_mapreduce(TEXT, workers=workers, use_combiner=combiner)
    assert res == word_count_sequential(TEXT)
    assert res["the"] == 4 and res["dog"] == 2 and res["fox"] == 2


def test_word_count_edge_cases():
    assert word_count_mapreduce("") == {} and word_count_mapreduce([]) == {}
    assert word_count_mapreduce("   \n \n") == {}
    assert word_count_mapreduce(["a"], workers=4) == {"a": 1}          # more workers than records
    assert word_count_mapreduce("It's it's IT'S") == {"it's": 3}
    assert word_count_sequential("") == {}


def test_stages_and_combiner_shrinks_shuffle():
    res, st = word_count_mapreduce(["a a a b", "a b b"], workers=1, use_combiner=False, return_stages=True)
    assert st["shuffle"]["a"] == [1, 1, 1, 1] and res == {"a": 4, "b": 3}
    _, st2 = word_count_mapreduce(["a a a b", "a b b"], workers=2, use_combiner=True, return_stages=True)
    assert sum(len(v) for v in st2["shuffle"].values()) < 7


def test_generic_map_reduce_max():
    res = map_reduce([1, 2, 3, 4, 5, 6], lambda x: [(x % 2, x)], lambda k, vs: max(vs), workers=1)
    assert res == {1: 5, 0: 6}


def test_chunk_list():
    assert chunk_list([], 4) == []
    assert chunk_list(range(5), 2) == [[0, 1, 2], [3, 4]]
    assert chunk_list(range(3), 10) == [[0], [1], [2]]
    flat = [x for c in chunk_list(range(101), 7) for x in c]
    assert flat == list(range(101))
    assert tokenize("Hello, World 42!") == ["hello", "world", "42"]


def test_shipments_generation_has_no_pricing_and_is_reproducible():
    a, b = generate_shipments(50, seed=1), generate_shipments(50, seed=1)
    assert a == b and generate_shipments(0) == []
    banned = ("price", "cost", "charge", "revenue", "profit", "amount", "fee")
    assert not any(any(w in k for w in banned) for k in a[0])
    assert all(r["origin"] != r["destination"] for r in a)


def test_sequential_equals_parallel():
    data = generate_shipments(400, seed=3)
    seq = process_sequential(data, work_factor=2)
    assert process_parallel(data, workers=2, work_factor=2) == seq
    assert process_parallel(data, workers=3, work_factor=2, n_chunks=5) == seq
    assert sum(v["shipments"] for v in seq[0].values()) == 400
    assert process_sequential([]) == ({}, 0) and process_parallel([], 2) == ({}, 0)


def test_compare_reports_identical_and_positive_times():
    r = compare_sequential_parallel(300, workers=2, work_factor=1, seed=1)
    assert r["identical"] and r["sequential_s"] > 0 and r["parallel_s"] > 0


def test_speedup_laws():
    assert amdahl_speedup(0.0, 8) == 1 and amdahl_speedup(1.0, 8) == 8
    assert amdahl_speedup(0.9, 10 ** 6) == pytest.approx(10, rel=1e-3)
    assert gustafson_speedup(0.9, 10) == pytest.approx(9.1)
    assert speedup_with_overhead(0.01, 4, 0.1) < 1 < speedup_with_overhead(10, 4, 0.1)
    for bad in ((1.5, 2), (0.5, 0)):
        with pytest.raises(ValueError):
            amdahl_speedup(*bad)
    assert cpu_count() >= 1 and "Flynn: SIMD" in MODELS
