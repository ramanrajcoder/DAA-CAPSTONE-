"""Binary search demonstration (theory comparison: T(n) = T(n/2) + O(1))."""
from __future__ import annotations


def binary_search(arr, target):
    """Iterative. Returns (index or -1, steps)."""
    lo, hi, steps = 0, len(arr) - 1, 0
    while lo <= hi:
        steps += 1
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid, steps
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, steps


def binary_search_recursive(arr, target, lo=0, hi=None):
    hi = len(arr) - 1 if hi is None else hi
    if lo > hi:
        return -1
    mid = (lo + hi) // 2
    if arr[mid] == target:
        return mid
    return binary_search_recursive(arr, target, mid + 1, hi) if arr[mid] < target else binary_search_recursive(arr, target, lo, mid - 1)


def lower_bound(arr, target) -> int:
    """First index i with arr[i] >= target (len(arr) if none)."""
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def linear_search(arr, target):
    """Returns (index or -1, steps)."""
    for i, x in enumerate(arr):
        if x == target:
            return i, i + 1
    return -1, len(arr)
