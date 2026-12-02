"""Closest pair of points by divide and conquer in O(n log n)."""
from __future__ import annotations
from shared.algorithms import merge_sort as sorted_manual
import math


def _merge_by_y(left, right):
    """Linear-time merge of two lists already ordered by (y, x)."""
    merged, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if (right[j][1], right[j][0]) < (left[i][1], left[i][0]):
            merged.append(right[j]); j += 1
        else:
            merged.append(left[i]); i += 1
    return merged + left[i:] + right[j:]


def closest_pair_bruteforce(points):
    if len(points) < 2:
        raise ValueError("need at least 2 points")
    best, pair = math.inf, None
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            d = math.dist(points[i], points[j])
            if d < best:
                best, pair = d, (points[i], points[j])
    return best, pair


def closest_pair(points):
    """Returns (distance, (p, q)). Raises ValueError for fewer than 2 points. Duplicates allowed (d=0)."""
    pts = [tuple(p) for p in points]
    if len(pts) < 2:
        raise ValueError("need at least 2 points")
    px = sorted_manual(pts)
    d, pair, _ = _rec(px)
    return d, pair


def _rec(px):
    n = len(px)
    if n <= 3:
        d, pair = closest_pair_bruteforce(px) if n >= 2 else (math.inf, None)
        return d, pair, sorted_manual(px, key=lambda p: (p[1], p[0]))
    mid = n // 2
    midx = px[mid][0]
    dl, pl, yl = _rec(px[:mid])
    dr, pr, yr = _rec(px[mid:])
    d, pair = (dl, pl) if dl <= dr else (dr, pr)
    ys = _merge_by_y(yl, yr)      # linear-time merge by y
    strip = [p for p in ys if abs(p[0] - midx) < d]
    for i in range(len(strip)):
        j = i + 1
        while j < len(strip) and strip[j][1] - strip[i][1] < d:      # at most ~7 neighbours qualify
            dd = math.dist(strip[i], strip[j])
            if dd < d:
                d, pair = dd, (strip[i], strip[j])
            j += 1
    return d, pair, ys
