"""Registry of benchmarkable algorithms. Every suite builds its input from (n, seed) and is timed at runtime."""
from __future__ import annotations
import heapq
import random
from dataclasses import dataclass, field
from typing import Any, Callable

from ..data_structures import Trie, BTree, BPlusTree, SkipList, SplayTree, BinomialHeap, FibonacciHeap
from ..randomized import randomized_quicksort, randomized_quickselect, karger_single_trial, UniversalHashTable
from ..randomized.karger import random_connected_graph
from ..backtracking import (count_n_queens, hamiltonian_cycle, adjacency_from_edges, branch_and_bound_tsp,
                            brute_force_tsp, distance_matrix)
from ..approximation import mst_2approx_tsp
from ..divide_conquer import closest_pair, closest_pair_bruteforce, convex_hull_quickhull, convex_hull_monotone, binary_search, linear_search
from ..greedy import encode, activity_selection
from ..parallel import (generate_shipments, process_sequential, process_parallel, word_count_mapreduce,
                        word_count_sequential)


@dataclass
class Suite:
    name: str
    category: str
    complexity: str                       # key of analysis.growth.MODELS
    setup: Callable[[int, int], Any]
    run: Callable[[Any], Any]
    default_sizes: list[int]
    max_n: int                            # hard cap that protects the UI from exponential blow-ups
    note: str = ""


SUITES: dict[str, Suite] = {}


def _reg(name, category, complexity, setup, run, sizes, max_n, note=""):
    SUITES[name] = Suite(name, category, complexity, setup, run, sizes, max_n, note)


# ---------------- helpers ----------------
def _ints(n, seed):
    r = random.Random(seed)
    return [r.randint(0, 10 * n) for _ in range(n)]


def _insertion_sort(a):
    a = list(a)
    for i in range(1, len(a)):
        x, j = a[i], i - 1
        while j >= 0 and a[j] > x:
            a[j + 1] = a[j]; j -= 1
        a[j + 1] = x
    return a


def _merge_sort(a):
    if len(a) <= 1:
        return list(a)
    mid = len(a) // 2
    l, r = _merge_sort(a[:mid]), _merge_sort(a[mid:])
    out, i, j = [], 0, 0
    while i < len(l) and j < len(r):
        if l[i] <= r[j]:
            out.append(l[i]); i += 1
        else:
            out.append(r[j]); j += 1
    out.extend(l[i:]); out.extend(r[j:])
    return out


SORT_SIZES = [500, 1000, 2000, 4000, 8000, 16000]
_reg("Randomized QuickSort", "Sorting", "O(n log n)", _ints, lambda d: randomized_quicksort(d, seed=1), SORT_SIZES, 200_000)
_reg("Merge Sort (manual)", "Sorting", "O(n log n)", _ints, _merge_sort, SORT_SIZES, 200_000)
_reg("Python sorted() / Timsort", "Sorting", "O(n log n)", _ints, sorted, SORT_SIZES, 2_000_000, "C implementation: constants differ, shape matches")
_reg("Insertion Sort (manual)", "Sorting", "O(n^2)", _ints, _insertion_sort, [200, 400, 800, 1600, 3200], 6_000, "capped: quadratic")


# ---------------- searching ----------------
def _search_setup(n, seed):
    r = random.Random(seed)
    data = sorted(r.sample(range(10 * n), n))
    return data, [r.randrange(10 * n) for _ in range(200)]


_reg("Binary Search (200 queries)", "Searching", "O(log n)", _search_setup,
     lambda p: [binary_search(p[0], q) for q in p[1]], [1000, 4000, 16000, 64000, 256000], 1_000_000)
_reg("Linear Search (200 queries)", "Searching", "O(n)", _search_setup,
     lambda p: [linear_search(p[0], q) for q in p[1]], [500, 1000, 2000, 4000, 8000], 50_000)


# ---------------- advanced data structures ----------------
def _ds_suite(name, factory, expected="O(n log n)", key=lambda k: k):
    def run(keys):
        ds = factory()
        for k in keys:
            ds.insert(key(k))
        for k in keys:
            ds.search(key(k))
    _reg(f"{name}: insert + search n keys", "Advanced Data Structures", expected, _ints, run,
         [500, 1000, 2000, 4000, 8000], 50_000)


_ds_suite("B-Tree (t=4)", lambda: BTree(4))
_ds_suite("B+ Tree (max 6 keys)", lambda: BPlusTree(6))
_ds_suite("Skip List", lambda: SkipList(seed=1))
_ds_suite("Splay Tree", SplayTree)
_ds_suite("Trie (string keys)", Trie, "O(n)", key=str)


def _heap_suite(name, factory):
    def run(keys):
        h = factory()
        for k in keys:
            h.insert(k)
        while len(h):
            h.extract_min()
    _reg(f"{name}: insert n + extract all", "Advanced Data Structures", "O(n log n)", _ints, run,
         [500, 1000, 2000, 4000, 8000], 50_000)


_heap_suite("Binomial Heap", BinomialHeap)
_heap_suite("Fibonacci Heap", FibonacciHeap)


def _heapq_run(keys):
    h = []
    for k in keys:
        heapq.heappush(h, k)
    while h:
        heapq.heappop(h)


_reg("heapq (reference): push n + pop all", "Advanced Data Structures", "O(n log n)", _ints, _heapq_run,
     [500, 1000, 2000, 4000, 8000], 200_000, "C-accelerated reference")


# ---------------- randomized ----------------
_reg("Randomized QuickSelect (median)", "Randomized Algorithms", "O(n)", _ints,
     lambda d: randomized_quickselect(d, len(d) // 2, seed=1), [1000, 4000, 16000, 64000, 128000], 500_000)


def _karger_setup(n, seed):
    return n, random_connected_graph(n, 2 * n, seed), random.Random(seed)


_reg("Karger (one contraction trial)", "Randomized Algorithms", "O(n log n)", _karger_setup,
     lambda p: karger_single_trial(p[0], p[1], p[2]), [200, 400, 800, 1600, 3200], 50_000, "graph: m ≈ 3n edges")


def _hash_run(keys):
    t = UniversalHashTable(max(16, len(keys) // 2), seed=1)
    for k in keys:
        t.insert(k)
    for k in keys:
        t.search(k)


_reg("Universal Hash Table: insert + search n", "Randomized Algorithms", "O(n)", _ints, _hash_run,
     [500, 1000, 2000, 4000, 8000], 100_000)


# ---------------- graph / exact / approximation ----------------
_reg("N-Queens (count all solutions)", "Backtracking & Graph", "O(n!)", lambda n, s: n, count_n_queens, [4, 5, 6, 7, 8, 9, 10], 10, "capped at n=10")


def _ham_setup(n, seed):
    # K_{n-1} plus a pendant vertex: NO Hamiltonian cycle -> backtracking must exhaust the search space.
    edges = [(i, j) for i in range(n - 1) for j in range(i + 1, n - 1)] + [(n - 2, n - 1)]
    return adjacency_from_edges(n, edges)


_reg("Hamiltonian Cycle (worst case: none exists)", "Backtracking & Graph", "O(n!)", _ham_setup, hamiltonian_cycle,
     [4, 5, 6, 7, 8, 9, 10], 10, "capped at n=10")


def _pts(n, seed):
    r = random.Random(seed)
    return [(r.random() * 1000, r.random() * 1000) for _ in range(n)]


_reg("TSP exact brute force", "Backtracking & Graph", "O(n!)", lambda n, s: distance_matrix(_pts(n, s)),
     lambda d: brute_force_tsp(d, max_n=9), [4, 5, 6, 7, 8, 9], 9, "capped at n=9")
_reg("TSP Branch & Bound", "Backtracking & Graph", "O(2^n)", lambda n, s: distance_matrix(_pts(n, s)),
     lambda d: branch_and_bound_tsp(d, max_n=14), [6, 8, 10, 12, 14], 14, "capped at n=14; pruning makes it data dependent")
_reg("TSP MST 2-approximation", "Backtracking & Graph", "O(n^2)", _pts, mst_2approx_tsp, [50, 100, 200, 400, 800], 2_000)

# ---------------- divide & conquer / greedy ----------------
_reg("Closest Pair (divide & conquer)", "Divide & Conquer", "O(n log n)", _pts, closest_pair, [500, 1000, 2000, 4000, 8000], 100_000)
_reg("Closest Pair (brute force)", "Divide & Conquer", "O(n^2)", _pts, closest_pair_bruteforce, [100, 200, 400, 800, 1600], 3_000)
_reg("Convex Hull (QuickHull)", "Divide & Conquer", "O(n log n)", _pts, convex_hull_quickhull, [1000, 4000, 16000, 64000], 300_000)
_reg("Convex Hull (monotone chain)", "Divide & Conquer", "O(n log n)", _pts, convex_hull_monotone, [1000, 4000, 16000, 64000], 300_000)


def _text(n, seed):
    r = random.Random(seed)
    return "".join(r.choice("abcdefghij  etaoin") for _ in range(n))


_reg("Huffman encoding", "Greedy", "O(n)", _text, encode, [2000, 8000, 32000, 128000], 500_000)


def _acts(n, seed):
    r = random.Random(seed)
    return [(s, s + r.randint(1, 20)) for s in (r.randint(0, 5 * n) for _ in range(n))]


_reg("Activity Selection", "Greedy", "O(n log n)", _acts, activity_selection, [1000, 4000, 16000, 64000], 500_000)

# ---------------- parallel vs sequential ----------------
WORK_FACTOR = 20
_reg("Shipment chunks: sequential", "Parallel vs Sequential", "O(n)", lambda n, s: generate_shipments(n, s),
     lambda d: process_sequential(d, WORK_FACTOR), [2000, 8000, 32000, 64000], 200_000)
_reg("Shipment chunks: 2 processes", "Parallel vs Sequential", "O(n)", lambda n, s: generate_shipments(n, s),
     lambda d: process_parallel(d, 2, WORK_FACTOR), [2000, 8000, 32000, 64000], 200_000, "includes process start-up overhead")
_reg("Shipment chunks: 4 processes", "Parallel vs Sequential", "O(n)", lambda n, s: generate_shipments(n, s),
     lambda d: process_parallel(d, 4, WORK_FACTOR), [2000, 8000, 32000, 64000], 200_000, "includes process start-up overhead")


def _lines(n, seed):
    r = random.Random(seed)
    vocab = [f"w{i}" for i in range(200)]
    return [" ".join(r.choice(vocab) for _ in range(12)) for _ in range(n)]


_reg("Word count (Counter, sequential)", "Parallel vs Sequential", "O(n)", _lines, word_count_sequential, [1000, 4000, 16000, 32000], 100_000)
_reg("Word count (MapReduce, 1 worker)", "Parallel vs Sequential", "O(n)", _lines, lambda d: word_count_mapreduce(d, workers=1), [1000, 4000, 16000, 32000], 100_000)
_reg("Word count (MapReduce, 2 processes)", "Parallel vs Sequential", "O(n)", _lines, lambda d: word_count_mapreduce(d, workers=2), [1000, 4000, 16000, 32000], 100_000, "includes process start-up overhead")


def suites_by_category() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for s in SUITES.values():
        out.setdefault(s.category, []).append(s.name)
    return out
