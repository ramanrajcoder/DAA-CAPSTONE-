"""0/1 Knapsack: tabulation, memoization and a two-constraint (weight + volume) version.

The one-dimensional versions are the classic educational algorithms; the two-constraint version is
the additional packing logic used for real vehicles (weight AND volume). See ``packing.py`` for how
they are applied to shipments.

=================================  ==================  =================
Algorithm                          Time                Space
=================================  ==================  =================
0/1 Knapsack (tabulation)          O(n * W)            O(n * W)
0/1 Knapsack (memoization)         O(n * W) worst      O(n * W) + stack n
0/1 Knapsack, 2 constraints        O(n * W * V)        O(n * W * V) bools
=================================  ==================  =================
n = items, W = integer weight capacity, V = integer volume capacity.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass
class KnapsackResult:
    best_value: int
    selected_indices: List[int]
    total_weight: int
    subproblems_computed: int
    table: List[List[int]] = field(default_factory=list)


def _validate_knapsack_inputs(weights: Sequence[int], values: Sequence[int], capacity: int) -> None:
    if len(weights) != len(values):
        raise ValueError("weights and values must have the same length")
    if capacity < 0 or int(capacity) != capacity:
        raise ValueError("capacity must be a non-negative integer")
    for name, series in (("weights", weights), ("values", values)):
        for item in series:
            if int(item) != item or item < 0:
                raise ValueError(f"{name} must be non-negative integers (got {item!r})")


# ------------------------- 0/1 Knapsack: tabulation --------------------------
def knapsack_tabulation(
    weights: Sequence[int], values: Sequence[int], capacity: int, keep_table: bool = False
) -> KnapsackResult:
    """Bottom-up 0/1 Knapsack.

    ``table[i][w]`` = best value using the first ``i`` items with capacity ``w``.
    Recurrence: ``table[i][w] = max(table[i-1][w], table[i-1][w-wt] + val)``.
    """
    _validate_knapsack_inputs(weights, values, capacity)
    n = len(weights)
    table = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        weight, value = weights[i - 1], values[i - 1]
        previous, current = table[i - 1], table[i]
        for w in range(capacity + 1):
            best = previous[w]
            if weight <= w and previous[w - weight] + value > best:
                best = previous[w - weight] + value
            current[w] = best
    selected: List[int] = []
    w = capacity
    for i in range(n, 0, -1):
        if table[i][w] != table[i - 1][w]:  # item i-1 was taken
            selected.append(i - 1)
            w -= weights[i - 1]
    selected.reverse()
    return KnapsackResult(
        best_value=table[n][capacity],
        selected_indices=selected,
        total_weight=sum(weights[i] for i in selected),
        subproblems_computed=n * (capacity + 1),
        table=table if keep_table else [],
    )


# ------------------------- 0/1 Knapsack: memoization -------------------------
def knapsack_memoization(weights: Sequence[int], values: Sequence[int], capacity: int) -> KnapsackResult:
    """Top-down 0/1 Knapsack with a dictionary cache.

    Only the sub-problems actually reachable from (n, capacity) are computed,
    which can be far fewer than n * W. Recursion depth is n.
    """
    _validate_knapsack_inputs(weights, values, capacity)
    n = len(weights)
    cache: Dict[Tuple[int, int], int] = {}

    def best(index: int, remaining: int) -> int:
        if index == n:
            return 0
        state = (index, remaining)
        if state in cache:
            return cache[state]
        result = best(index + 1, remaining)  # skip item
        if weights[index] <= remaining:
            result = max(result, values[index] + best(index + 1, remaining - weights[index]))
        cache[state] = result
        return result

    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old_limit, n + 500))
    try:
        best_value = best(0, capacity)
    finally:
        sys.setrecursionlimit(old_limit)

    def lookup(index: int, remaining: int) -> int:
        return 0 if index == n else cache[(index, remaining)]

    selected: List[int] = []
    remaining = capacity
    for index in range(n):  # replay the decisions using the cached sub-problems
        if weights[index] <= remaining:
            take_value = values[index] + lookup(index + 1, remaining - weights[index])
            if take_value > lookup(index + 1, remaining):
                selected.append(index)
                remaining -= weights[index]
    return KnapsackResult(
        best_value=best_value,
        selected_indices=selected,
        total_weight=sum(weights[i] for i in selected),
        subproblems_computed=len(cache),
    )


# --------------------- 0/1 Knapsack with weight AND volume -------------------
def knapsack_two_constraints(
    weights: Sequence[int],
    volumes: Sequence[int],
    values: Sequence[int],
    weight_capacity: int,
    volume_capacity: int,
) -> KnapsackResult:
    """0/1 Knapsack with two integer capacities (weight and volume).

    ``dp[w][v]`` = best value within weight ``w`` and volume ``v``. The inner
    update over the whole (w, v) grid is vectorised with NumPy, but it is the
    same recurrence:

        dp_i[w][v] = max(dp_{i-1}[w][v], dp_{i-1}[w-wt][v-vol] + value)

    A boolean ``take[i][w][v]`` array records decisions for reconstruction.
    """
    if not (len(weights) == len(volumes) == len(values)):
        raise ValueError("weights, volumes and values must have the same length")
    if weight_capacity < 0 or volume_capacity < 0:
        raise ValueError("capacities must be non-negative")
    n = len(weights)
    dp = np.zeros((weight_capacity + 1, volume_capacity + 1), dtype=np.int64)
    take = np.zeros((n, weight_capacity + 1, volume_capacity + 1), dtype=bool)
    for i in range(n):
        wt, vol, val = int(weights[i]), int(volumes[i]), int(values[i])
        if wt > weight_capacity or vol > volume_capacity or val < 0:
            continue
        candidate = dp[: weight_capacity + 1 - wt, : volume_capacity + 1 - vol] + val
        region = dp[wt:, vol:]
        better = candidate > region
        take[i, wt:, vol:] = better
        dp[wt:, vol:] = np.where(better, candidate, region)
    selected: List[int] = []
    w, v = weight_capacity, volume_capacity
    for i in range(n - 1, -1, -1):
        if take[i, w, v]:
            selected.append(i)
            w -= int(weights[i])
            v -= int(volumes[i])
    selected.reverse()
    return KnapsackResult(
        best_value=int(dp[weight_capacity, volume_capacity]),
        selected_indices=selected,
        total_weight=sum(int(weights[i]) for i in selected),
        subproblems_computed=n * (weight_capacity + 1) * (volume_capacity + 1),
    )
