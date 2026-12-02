"""Branch & Bound demonstration: shortest closed tour (TSP-style) by distance with lower-bound pruning.

Only geometric/graph distance is used - there is no monetary quantity anywhere in this module.
"""
from __future__ import annotations
import math


def distance_matrix(points) -> list[list[float]]:
    return [[math.dist(p, q) for q in points] for p in points]


def tour_length(dist, tour) -> float:
    if len(tour) < 2:
        return 0.0
    return sum(dist[tour[i]][tour[(i + 1) % len(tour)]] for i in range(len(tour)))


def nearest_neighbor_tour(dist, start=0):
    n = len(dist)
    if n == 0:
        return []
    tour, left = [start], set(range(n)) - {start}
    while left:
        nxt = min(left, key=lambda j: dist[tour[-1]][j])
        tour.append(nxt)
        left.remove(nxt)
    return tour


def brute_force_tsp(dist, max_n: int = 10):
    """Exact answer by trying all (n-1)! tours. Returns (tour, length, nodes_explored)."""
    n = len(dist)
    if n > max_n:
        raise ValueError(f"brute force refused for n={n} > {max_n}: {math.factorial(n - 1):,} tours")
    if n <= 1:
        return list(range(n)), 0.0, n
    best, best_t, nodes = math.inf, None, 0
    path, used = [0], [False] * n
    used[0] = True

    def rec(length):
        nonlocal best, best_t, nodes
        nodes += 1
        if len(path) == n:
            total = length + dist[path[-1]][0]
            if total < best:
                best, best_t = total, list(path)
            return
        for j in range(1, n):
            if not used[j]:
                used[j] = True
                path.append(j)
                rec(length + dist[path[-2]][j])
                path.pop()
                used[j] = False

    rec(0.0)
    return best_t, best, nodes


def branch_and_bound_tsp(dist, max_n: int = 13):
    """Depth-first branch & bound.

    Lower bound for a partial tour ending at c with unvisited set U:
        length_so_far + sum over u in (U + {c}) of (cheapest edge leaving u)
    because the rest of the tour must leave every one of those cities exactly once.
    Branches whose bound >= best known tour are pruned.
    Returns dict(tour, length, nodes_explored, nodes_pruned).
    """
    n = len(dist)
    if n > max_n:
        raise ValueError(f"n={n} exceeds safe limit {max_n} for the demonstration")
    if n <= 1:
        return dict(tour=list(range(n)), length=0.0, nodes_explored=n, nodes_pruned=0)
    min_out = [min(dist[i][j] for j in range(n) if j != i) for i in range(n)]
    best_t = nearest_neighbor_tour(dist)             # initial incumbent gives pruning a head start
    best = tour_length(dist, best_t)
    path, used = [0], [False] * n
    used[0] = True
    stats = {"explored": 0, "pruned": 0}

    def rec(length, bound_rest):
        stats["explored"] += 1
        nonlocal best, best_t
        if len(path) == n:
            total = length + dist[path[-1]][0]
            if total < best:
                best, best_t = total, list(path)
            return
        for j in range(1, n):
            if used[j]:
                continue
            c = path[-1]
            new_len = length + dist[c][j]
            new_rest = bound_rest - min_out[c]       # city c is now 'decided'
            if new_len + new_rest >= best - 1e-12:   # admissible bound: cannot beat the incumbent
                stats["pruned"] += 1
                continue
            used[j] = True
            path.append(j)
            rec(new_len, new_rest)
            path.pop()
            used[j] = False

    # bound_rest = sum of min_out over {current city} + unvisited = sum over all cities at the root
    rec(0.0, sum(min_out))
    return dict(tour=best_t, length=best, nodes_explored=stats["explored"], nodes_pruned=stats["pruned"])
