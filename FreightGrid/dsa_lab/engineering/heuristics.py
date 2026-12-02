"""Competitive-programming heuristics, each hand-written and tested against brute force."""
from __future__ import annotations

import sys
from typing import Callable, List, Sequence

HEURISTIC_CATALOGUE = [
    ("Prefix sums", "O(n) build, O(1) range sum", "Many range-sum queries on a static array."),
    ("Sparse table", "O(n log n) build, O(1) range minimum", "Static range-min queries (idempotent operation)."),
    ("Two pointers", "O(n) on sorted data", "Pair / window problems on sorted or monotone data."),
    ("Kadane scan", "O(n) time, O(1) space", "Maximum contiguous subarray (a DP with one state)."),
    ("Binary search on the answer", "O(n log range)", "Minimise a value when feasibility is monotone."),
    ("Bitmask enumeration", "O(2^n * n)", "Subset problems for n <= ~20."),
    ("Fast input", "O(total input)", "Read all of stdin at once instead of line by line."),
]


class PrefixSums:
    def __init__(self, values: Sequence[float]) -> None:
        self._prefix = [0]
        for v in values:
            self._prefix.append(self._prefix[-1] + v)

    def range_sum(self, left: int, right: int) -> float:
        """Sum of values[left..right] inclusive."""
        if left < 0 or right >= len(self._prefix) - 1 or left > right:
            raise IndexError("invalid range")
        return self._prefix[right + 1] - self._prefix[left]


class SparseTable:
    def __init__(self, values: Sequence[float]) -> None:
        n = len(values)
        self._log = [0] * (n + 2)
        for i in range(2, n + 2):
            self._log[i] = self._log[i // 2] + 1
        self._table = [list(values)]
        k = 1
        while (1 << k) <= n:
            prev = self._table[-1]
            half = 1 << (k - 1)
            self._table.append([min(prev[i], prev[i + half]) for i in range(n - (1 << k) + 1)])
            k += 1

    def range_min(self, left: int, right: int) -> float:
        if left < 0 or right >= len(self._table[0]) or left > right:
            raise IndexError("invalid range")
        k = self._log[right - left + 1]
        return min(self._table[k][left], self._table[k][right - (1 << k) + 1])


def two_sum_sorted(sorted_values: Sequence[float], target: float):
    """Two-pointer scan; returns index pair (i, j), i < j, or None. Input must be sorted ascending."""
    i, j = 0, len(sorted_values) - 1
    while i < j:
        total = sorted_values[i] + sorted_values[j]
        if total == target:
            return i, j
        if total < target:
            i += 1
        else:
            j -= 1
    return None


def max_subarray_sum(values: Sequence[float]) -> float:
    """Kadane's algorithm; the empty subarray is not allowed."""
    if not values:
        raise ValueError("empty input")
    best = current = values[0]
    for v in values[1:]:
        current = max(v, current + v)
        best = max(best, current)
    return best


def min_capacity_binary_search_on_answer(weights: Sequence[int], days: int) -> int:
    """Smallest per-day capacity that ships ``weights`` in order within ``days`` days (classic binary search on answer)."""
    if not weights or days < 1:
        raise ValueError("need weights and days >= 1")
    low, high = max(weights), sum(weights)

    def feasible(capacity: int) -> bool:
        used, load = 1, 0
        for w in weights:
            if load + w > capacity:
                used += 1
                load = 0
            load += w
        return used <= days

    while low < high:
        mid = (low + high) // 2
        if feasible(mid):
            high = mid
        else:
            low = mid + 1
    return low


def subset_sums_bitmask(values: Sequence[int]) -> List[int]:
    """All 2^n subset sums by bitmask enumeration (n <= 20)."""
    n = len(values)
    if n > 20:
        raise ValueError("bitmask enumeration limited to n <= 20")
    sums = []
    for mask in range(1 << n):
        total = 0
        for bit in range(n):
            if mask >> bit & 1:
                total += values[bit]
        sums.append(total)
    return sums


def fast_read_ints(text: str) -> List[int]:
    """Parse every integer in ``text`` in one pass (what ``sys.stdin.read().split()`` does in contests)."""
    return [int(token) for token in text.split()]


def read_all_stdin_ints() -> List[int]:  # pragma: no cover - needs real stdin
    return fast_read_ints(sys.stdin.read())
