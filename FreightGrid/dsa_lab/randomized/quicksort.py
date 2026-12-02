"""Randomized QuickSort and QuickSelect (Las Vegas algorithms: always correct, random running time)."""
from __future__ import annotations
import random


def _rng(seed, rng):
    return rng if rng is not None else random.Random(seed)


def randomized_quicksort(arr, seed=None, rng=None) -> list:
    """Return a sorted copy. Expected comparisons ~ 2 n ln n for ANY input order."""
    return randomized_quicksort_stats(arr, seed, rng)[0]


def randomized_quicksort_stats(arr, seed=None, rng=None):
    """Return (sorted_list, comparisons). Uses 3-way partitioning so duplicates are cheap."""
    r = _rng(seed, rng)
    a = list(arr)
    comparisons = 0
    stack = [(0, len(a) - 1)]
    while stack:
        lo, hi = stack.pop()
        while lo < hi:
            pivot = a[r.randint(lo, hi)]
            lt, i, gt = lo, lo, hi          # Dijkstra three-way partition
            while i <= gt:
                comparisons += 1
                if a[i] < pivot:
                    a[lt], a[i] = a[i], a[lt]; lt += 1; i += 1
                elif a[i] > pivot:
                    a[i], a[gt] = a[gt], a[i]; gt -= 1
                else:
                    i += 1
            # recurse on the smaller side, loop on the larger: stack depth stays O(log n) expected
            if lt - lo < hi - gt:
                stack.append((gt + 1, hi)); hi = lt - 1
            else:
                stack.append((lo, lt - 1)); lo = gt + 1
    return a, comparisons


def randomized_quickselect(arr, k: int, seed=None, rng=None):
    """k-th smallest element (0-indexed) in expected O(n) time."""
    return randomized_quickselect_stats(arr, k, seed, rng)[0]


def randomized_quickselect_stats(arr, k: int, seed=None, rng=None):
    n = len(arr)
    if not 0 <= k < n:
        raise IndexError(f"k={k} out of range for {n} elements")
    r = _rng(seed, rng)
    a, comparisons = list(arr), 0
    while True:
        pivot = a[r.randrange(len(a))]
        less = [x for x in a if x < pivot]
        equal_count = sum(1 for x in a if x == pivot)
        comparisons += 2 * len(a)
        if k < len(less):
            a = less
        elif k < len(less) + equal_count:
            return pivot, comparisons
        else:
            k -= len(less) + equal_count
            a = [x for x in a if x > pivot]
