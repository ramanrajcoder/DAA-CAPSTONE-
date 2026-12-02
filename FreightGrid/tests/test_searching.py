import random

import pytest

from freight_operations.hashing import (
    DivisionHash, HashTable, UniversalHash, build_index, draw_universal_hash, universal_hashing_demo,
)
from freight_operations.searching import (
    binary_search, collect_equal_neighbours, interpolation_search, is_sorted, linear_search,
)

SORTED = [1, 3, 5, 7, 9, 11, 13, 15]


@pytest.mark.parametrize("search", [binary_search, interpolation_search, linear_search])
def test_finds_every_element_and_misses_absent(search):
    for index, value in enumerate(SORTED):
        assert search(SORTED, value).index == index
    for absent in (0, 2, 16, 100):
        assert not search(SORTED, absent).found


@pytest.mark.parametrize("search", [binary_search, interpolation_search, linear_search])
def test_empty_and_single(search):
    assert not search([], 1).found
    assert search([4], 4).index == 0
    assert not search([4], 5).found


def test_interpolation_handles_all_equal_values():
    assert interpolation_search([5, 5, 5, 5], 5).found
    assert not interpolation_search([5, 5, 5, 5], 6).found


def test_interpolation_skewed_data_still_correct():
    data = [2 ** i for i in range(40)]
    for value in data:
        assert data[interpolation_search(data, value).index] == value


def test_random_agreement_with_linear():
    rng = random.Random(3)
    data = sorted(rng.randint(0, 200) for _ in range(150))
    for target in range(-5, 210):
        expected = target in data
        assert binary_search(data, target).found == expected
        assert interpolation_search(data, target).found == expected


def test_binary_search_fails_on_unsorted_data():
    unsorted = [9, 1, 8, 2, 7, 3]
    assert not is_sorted(unsorted)
    assert linear_search(unsorted, 9).found
    assert not binary_search(unsorted, 9).found  # demonstrates the sorted-data requirement


def test_binary_search_is_logarithmic():
    data = list(range(1024))
    assert binary_search(data, 1023).comparisons <= 2 * 11 + 1


def test_collect_equal_neighbours():
    keys = [1, 2, 2, 2, 3]
    assert collect_equal_neighbours(keys, 2) == [1, 2, 3]
    assert collect_equal_neighbours(keys, -1) == []


def test_hash_table_basic_operations():
    table = HashTable(8, seed=1)
    for number in range(100):
        table.put(f"k{number}", number)
    assert len(table) == 100 and table.get("k42") == 42 and table.get("zzz") is None
    table.put("k42", "new")
    assert table.get("k42") == "new" and len(table) == 100
    assert table.delete("k42") and not table.contains("k42") and not table.delete("k42")
    assert len(table) == 99


def test_hash_table_rejects_zero_buckets():
    with pytest.raises(ValueError):
        HashTable(0)


def test_build_index_keeps_duplicates():
    records = [{"p": 1, "n": "a"}, {"p": 2, "n": "b"}, {"p": 1, "n": "c"}]
    index = build_index(records, lambda r: r["p"])
    assert [r["n"] for r in index.get(1)] == ["a", "c"]


def test_universal_hash_range_and_validation():
    h = draw_universal_hash(17, random.Random(0))
    assert all(0 <= h(key) < 17 for key in range(1000))
    assert h("abc") == h("abc")
    with pytest.raises(ValueError):
        UniversalHash(0, 1, 10)


def test_universal_hashing_beats_naive_on_adversarial_keys():
    demo = universal_hashing_demo(num_keys=200, bucket_count=101, trials=30, seed=5)
    assert demo["naive_longest_chain"] == 200
    assert demo["universal_max_longest_chain"] < 40
    assert demo["universal_mean_colliding_pairs"] < demo["naive_colliding_pairs"] / 10
    assert DivisionHash(101)(202) == 0
