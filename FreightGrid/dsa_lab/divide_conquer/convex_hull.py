"""Convex hull: QuickHull (divide & conquer) with Andrew's monotone chain as an independent reference."""
from __future__ import annotations
from shared.algorithms import merge_sort as sorted_manual


def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def convex_hull_monotone(points):
    """Counter-clockwise hull starting at the lexicographically smallest point; collinear points excluded."""
    pts = sorted_manual(set(map(tuple, points)))
    if len(pts) <= 2:
        return pts
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def convex_hull_quickhull(points):
    """Divide & conquer: split by the line through the leftmost and rightmost points, then recursively
    find the point farthest from each edge. Expected O(n log n), worst case O(n^2).
    Output: counter-clockwise, starting at the lexicographically smallest point."""
    pts = sorted_manual(set(map(tuple, points)))
    if len(pts) <= 2:
        return pts
    a, b = pts[0], pts[-1]
    below = [p for p in pts if cross(a, b, p) < 0]
    above = [p for p in pts if cross(b, a, p) < 0]
    if not below and not above:                 # all points collinear
        return [a, b]
    return [a] + _hull(below, a, b) + [b] + _hull(above, b, a)


def _hull(pts, a, b):
    """pts lie strictly to the right of a->b. Returns hull vertices between a and b (exclusive)."""
    if not pts:
        return []
    c = min(pts, key=lambda p: cross(a, b, p))          # farthest to the right
    s1 = [p for p in pts if cross(a, c, p) < 0]
    s2 = [p for p in pts if cross(c, b, p) < 0]
    return _hull(s1, a, c) + [c] + _hull(s2, c, b)
