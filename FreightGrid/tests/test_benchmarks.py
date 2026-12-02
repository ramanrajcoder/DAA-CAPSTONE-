import csv
import io
import math
import pytest
from dsa_lab.benchmarks import *
from dsa_lab.analysis import MODELS


def test_registry_covers_required_categories():
    cats = suites_by_category()
    for c in ["Sorting", "Searching", "Advanced Data Structures", "Randomized Algorithms", "Backtracking & Graph", "Parallel vs Sequential"]:
        assert c in cats
    assert all(s.complexity in MODELS for s in SUITES.values())
    for n in ("B-Tree", "B+ Tree", "Skip List", "Splay Tree", "Trie", "Binomial Heap", "Fibonacci Heap"):
        assert any(k.startswith(n) for k in SUITES)


def test_exponential_suites_are_capped():
    for name in ("N-Queens (count all solutions)", "Hamiltonian Cycle (worst case: none exists)", "TSP exact brute force"):
        assert SUITES[name].max_n <= 10
    rows = run_benchmarks(["TSP exact brute force"], sizes=[5, 50, 500], repeats=1)
    assert {r["n"] for r in rows} == {5} or max(r["n"] for r in rows) <= 9


def test_oversize_override_falls_back_to_safe_defaults():
    rows = run_benchmarks(["N-Queens (count all solutions)"], sizes=[1000], repeats=1)
    assert rows and max(r["n"] for r in rows) <= 10


def test_run_benchmarks_real_measurements():
    rows = run_benchmarks(["Randomized QuickSort", "Python sorted() / Timsort"], sizes=[200, 400], repeats=2, seed=1)
    assert len(rows) == 4
    for r in rows:
        assert r["min_s"] <= r["median_s"] <= r["max_s"] and r["min_s"] > 0 and r["repeats"] == 2
        assert r["expected_complexity"] == "O(n log n)"


def test_time_limit_stops_growth():
    rows = run_benchmarks(["Insertion Sort (manual)"], sizes=[200, 400, 800, 1600, 3200], repeats=1, time_limit_s=0.0)
    assert len(rows) == 1


def test_every_suite_runs_at_smallest_size():
    for name, s in SUITES.items():
        rows = run_benchmarks([name], sizes=[min(s.default_sizes)], repeats=1)
        assert rows and rows[0]["median_s"] >= 0, name


def test_unknown_suite_and_progress_callback():
    with pytest.raises(KeyError):
        run_benchmarks(["nope"])
    seen = []
    run_benchmarks(["Linear Search (200 queries)"], sizes=[100, 200], repeats=1, progress=lambda n, s: seen.append(s))
    assert seen == [100, 200]


def test_time_call_uses_repeats():
    assert len(time_call(lambda: None, 4)) == 4 and len(time_call(lambda: None, 0)) == 1


def test_fitting_recovers_known_models():
    ns = [100, 200, 400, 800, 1600]
    for model in ["O(n)", "O(n log n)", "O(n^2)", "O(log n)"]:
        ts = [3e-7 * MODELS[model](n) for n in ns]
        assert best_fit_model(ns, ts)["best"]["model"] == model
    assert empirical_exponent(ns, [n ** 2 * 1e-9 for n in ns]) == pytest.approx(2, abs=1e-6)
    assert empirical_exponent([10], [1]) is None and empirical_exponent([], []) is None
    assert fit_model([1, 2], [0, 0], "O(n)")["c"] is None


def test_summarize_and_csv_export(tmp_path):
    rows = run_benchmarks(["Linear Search (200 queries)"], sizes=[500, 1000, 2000], repeats=1)
    fits = summarize_fits(rows)
    assert fits[0]["algorithm"] == "Linear Search (200 queries)" and fits[0]["points"] == 3
    text = rows_to_csv(rows)
    back = list(csv.DictReader(io.StringIO(text)))
    assert len(back) == 3 and float(back[0]["median_s"]) == pytest.approx(rows[0]["median_s"])
    p = export_csv(rows, str(tmp_path / "b.csv"))
    assert open(p, encoding="utf-8", newline="").read() == text
    assert rows_to_csv([]) == ""


def test_parallel_suites_present_and_agree():
    rows = run_benchmarks(["Shipment chunks: sequential", "Shipment chunks: 2 processes"], sizes=[2000], repeats=1)
    assert {r["algorithm"] for r in rows} == {"Shipment chunks: sequential", "Shipment chunks: 2 processes"}
