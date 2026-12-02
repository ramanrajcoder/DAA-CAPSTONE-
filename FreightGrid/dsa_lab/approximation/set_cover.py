"""Set Cover: greedy ln(n)-approximation and exact brute force."""
from __future__ import annotations
from shared.algorithms import merge_sort as sorted_manual
import math
from itertools import combinations


def greedy_set_cover(universe, subsets) -> list[int]:
    """Repeatedly choose the subset covering the most still-uncovered elements.
    Approximation ratio H(d) <= ln(d) + 1 where d = size of the largest subset.
    Returns chosen subset indices. Raises ValueError if the universe cannot be covered."""
    uncovered = set(universe)
    sets = [set(s) for s in subsets]
    chosen = []
    while uncovered:
        best = max(range(len(sets)), key=lambda i: len(sets[i] & uncovered), default=None)
        if best is None or not sets[best] & uncovered:
            raise ValueError(f"cannot cover elements: {sorted_manual(uncovered, key=str)}")
        chosen.append(best)
        uncovered -= sets[best]
    return chosen


def is_set_cover(universe, subsets, chosen) -> bool:
    covered = set()
    for i in chosen:
        covered |= set(subsets[i])
    return set(universe) <= covered


def exact_set_cover(universe, subsets, max_subsets: int = 20) -> list[int]:
    if len(subsets) > max_subsets:
        raise ValueError(f"exact search refused for {len(subsets)} subsets (> {max_subsets})")
    universe = set(universe)
    if not universe:
        return []
    for k in range(1, len(subsets) + 1):
        for combo in combinations(range(len(subsets)), k):
            if is_set_cover(universe, subsets, combo):
                return list(combo)
    raise ValueError("universe cannot be covered")


def harmonic_bound(max_subset_size: int) -> float:
    return sum(1 / i for i in range(1, max_subset_size + 1))


def greedy_worst_case_instance(k: int):
    """Classic family where greedy picks ~k sets but OPT = 2. Universe size 2*(2^k - 1)."""
    universe, subsets = [], []
    top, bottom, idx = set(), set(), 0
    for j in range(k):
        block = set(range(idx, idx + 2 ** (j + 1)))
        idx += 2 ** (j + 1)
        half = len(block) // 2
        lst = sorted_manual(block)
        top |= set(lst[:half]); bottom |= set(lst[half:])
        subsets.append(block)
        universe.extend(lst)
    return universe, subsets + [top, bottom]
