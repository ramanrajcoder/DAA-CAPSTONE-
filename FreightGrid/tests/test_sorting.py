import random

import pytest

from freight_operations.sorting import (
    SORT_ALGORITHMS, benchmark_algorithms, counting_sort, heap_sort, is_sorted_by, merge_sort,
    normalise_algorithm_name, quick_sort, radix_sort, sort_records,
)
from conftest import make_shipment

ALL = list(SORT_ALGORITHMS.values())
INT_DATASETS = [
    [], [1], [2, 1], [5, 5, 5, 5], list(range(50)), list(range(50, 0, -1)),
    [3, -1, 0, -7, 3, 2, -1], [random.Random(1).randint(-500, 500) for _ in range(300)],
    [10**12, 5, 10**9, 0, 255, 256, 65536],
]


@pytest.mark.parametrize("algorithm", ALL)
@pytest.mark.parametrize("data", INT_DATASETS)
def test_matches_python_sorted(algorithm, data):
    if algorithm is counting_sort and data and max(data) - min(data) > 1_000_000:
        pytest.skip("Counting Sort deliberately refuses huge key ranges (see test_counting_sort_range_guard)")
    assert algorithm(data) == sorted(data)


@pytest.mark.parametrize("algorithm", ALL)
def test_reverse_and_input_untouched(algorithm):
    data = [4, 2, 9, 2, 7]
    original = list(data)
    assert algorithm(data, reverse=True) == sorted(data, reverse=True)
    assert data == original


@pytest.mark.parametrize("algorithm", [merge_sort, counting_sort, radix_sort])
def test_stable_algorithms_keep_equal_keys_in_order(algorithm):
    records = [(1, "a"), (0, "b"), (1, "c"), (0, "d"), (1, "e")]
    assert algorithm(records, key=lambda r: r[0]) == [(0, "b"), (0, "d"), (1, "a"), (1, "c"), (1, "e")]


def test_counting_sort_range_guard():
    with pytest.raises(ValueError):
        counting_sort([0, 10**9])
    assert counting_sort([0, 5000], max_range=10_000) == [0, 5000]
    with pytest.raises(ValueError):
        counting_sort([0, 5000], max_range=100)


@pytest.mark.parametrize("algorithm", [counting_sort, radix_sort])
def test_integer_only_algorithms_reject_floats(algorithm):
    with pytest.raises(TypeError):
        algorithm([1.5, 2.5])


def test_many_duplicates_quick_sort_is_fast_enough():
    data = [1, 2, 3] * 5000
    assert quick_sort(data) == sorted(data)


@pytest.mark.parametrize("name", ["Merge Sort", "quick", "heap_sort", "COUNTING", "radix-sort"])
def test_algorithm_name_normalisation(name):
    assert normalise_algorithm_name(name) in SORT_ALGORITHMS


def test_unknown_algorithm_and_field():
    with pytest.raises(ValueError):
        normalise_algorithm_name("bubble")
    with pytest.raises(ValueError):
        sort_records([make_shipment()], "merge", "colour")


@pytest.mark.parametrize("algorithm", list(SORT_ALGORITHMS))
@pytest.mark.parametrize("field", ["weight", "priority", "booking_date", "volume"])
def test_sort_records_numeric_and_date_fields(service, algorithm, field):
    data = service.get_shipments()
    result = sort_records(data, algorithm, field)
    assert len(result) == len(data)
    key = {"weight": float, "volume": float, "priority": int}.get(field, str)
    assert is_sorted_by(result, lambda r: key(r[field]))


def test_sort_by_shipment_id_all_but_counting(service):
    data = service.get_shipments()
    expected = sorted(s["shipment_id"] for s in data)
    for algorithm in ("merge", "quick", "heap", "radix"):
        assert [s["shipment_id"] for s in sort_records(data, algorithm, "shipment_id")] == expected
    with pytest.raises(ValueError):
        sort_records(data, "counting", "shipment_id")


def test_descending_sort_records(service):
    result = sort_records(service.get_shipments(), "heap", "weight", reverse=True)
    weights = [s["weight"] for s in result]
    assert weights == sorted(weights, reverse=True)


def test_empty_records():
    for name in SORT_ALGORITHMS:
        assert sort_records([], name, "weight") == []


def test_benchmark_reports_errors_not_fabricated_numbers(service):
    rows = benchmark_algorithms(service.get_shipments(), "shipment_id", repeats=1)
    by_name = {r["algorithm"]: r for r in rows}
    assert by_name["Counting Sort"]["time_ms"] is None and by_name["Counting Sort"]["error"]
    assert by_name["Merge Sort"]["correctly_sorted"] is True and by_name["Merge Sort"]["time_ms"] >= 0
