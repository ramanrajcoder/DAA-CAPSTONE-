"""Hand-written searching algorithms.

Binary Search and Interpolation Search REQUIRE sorted input
-----------------------------------------------------------
Both algorithms discard part of the array after looking at one element.
Binary Search assumes "everything left of the middle is <= the middle and
everything right is >= it"; Interpolation Search assumes the values grow
roughly in proportion to position. On unsorted data those assumptions are
false, so the discarded half may contain the target and the algorithm
reports "not found" for a value that is actually present. Always sort first
(O(n log n)); after that every query is cheap. Hash search needs no sorting.

=====================  =========  ===========  =========  =======
Algorithm              Best       Average      Worst      Space
=====================  =========  ===========  =========  =======
Linear Search          O(1)       O(n)         O(n)       O(1)
Binary Search          O(1)       O(log n)     O(log n)   O(1)
Interpolation Search   O(1)       O(log log n) O(n)       O(1)
Hash (chaining)        O(1)       O(1)         O(n)       O(n)
=====================  =========  ===========  =========  =======
Interpolation's O(log log n) needs roughly uniformly distributed keys.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Sequence


@dataclass
class SearchResult:
    """Outcome of a search over a key list."""

    index: int          # position of a match, or -1
    comparisons: int    # how many key comparisons / probes were made

    @property
    def found(self) -> bool:
        return self.index >= 0


def is_sorted(keys: Sequence[Any]) -> bool:
    """True if ``keys`` are in ascending order (equal neighbours allowed)."""
    return all(not (keys[i + 1] < keys[i]) for i in range(len(keys) - 1))


def linear_search(keys: Sequence[Any], target: Any) -> SearchResult:
    """Baseline that works on unsorted data. O(n)."""
    comparisons = 0
    for index, value in enumerate(keys):
        comparisons += 1
        if value == target:
            return SearchResult(index, comparisons)
    return SearchResult(-1, comparisons)


def binary_search(keys: Sequence[Any], target: Any) -> SearchResult:
    """Iterative Binary Search on an ascending list. O(log n)."""
    low, high = 0, len(keys) - 1
    comparisons = 0
    while low <= high:
        middle = (low + high) // 2
        comparisons += 1
        if keys[middle] == target:
            return SearchResult(middle, comparisons)
        comparisons += 1
        if keys[middle] < target:
            low = middle + 1
        else:
            high = middle - 1
    return SearchResult(-1, comparisons)


def interpolation_search(keys: Sequence[float], target: float) -> SearchResult:
    """Interpolation Search on an ascending list of numbers.

    Probes at ``low + (target - keys[low]) * (high - low) / (keys[high] - keys[low])``.
    Average O(log log n) for uniform data, O(n) worst case (e.g. exponential
    growth). Handles equal end values (division by zero) explicitly.
    """
    low, high = 0, len(keys) - 1
    comparisons = 0
    while low <= high and keys[low] <= target <= keys[high]:
        comparisons += 1
        if keys[high] == keys[low]:
            if keys[low] == target:
                return SearchResult(low, comparisons)
            break
        position = low + int((target - keys[low]) * (high - low) / (keys[high] - keys[low]))
        position = max(low, min(high, position))
        comparisons += 1
        if keys[position] == target:
            return SearchResult(position, comparisons)
        if keys[position] < target:
            low = position + 1
        else:
            high = position - 1
    return SearchResult(-1, comparisons)


def collect_equal_neighbours(keys: Sequence[Any], index: int) -> List[int]:
    """Indices of all entries equal to ``keys[index]`` in a sorted list.

    Binary / Interpolation Search return one arbitrary match; duplicates are
    adjacent in sorted data, so expand left and right from it.
    """
    if index < 0:
        return []
    left = right = index
    while left > 0 and keys[left - 1] == keys[index]:
        left -= 1
    while right + 1 < len(keys) and keys[right + 1] == keys[index]:
        right += 1
    return list(range(left, right + 1))
