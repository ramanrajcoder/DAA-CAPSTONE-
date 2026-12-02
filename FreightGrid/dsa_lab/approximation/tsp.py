"""Travelling Salesman (distance only): MST 2-approximation, nearest neighbour, exact search."""
from __future__ import annotations
from shared.algorithms import MinHeap, merge_sort as sorted_manual
import math
from ..backtracking.branch_bound import distance_matrix, tour_length, nearest_neighbor_tour, brute_force_tsp


def minimum_spanning_tree(dist):
    """Prim's algorithm. Returns (edges, total_weight)."""
    n = len(dist)
    if n == 0:
        return [], 0.0
    seen, edges, total = {0}, [], 0.0
    heap = [(dist[0][j], 0, j) for j in range(1, n)]
    heap = MinHeap(heap)
    while heap and len(seen) < n:
        w, u, v = heap.pop()
        if v in seen:
            continue
        seen.add(v); edges.append((u, v)); total += w
        for j in range(n):
            if j not in seen:
                heap.push((dist[v][j], v, j))
    return edges, total


def mst_2approx_tsp(points_or_dist, euclidean_points: bool = True):
    """For METRIC instances: tour = preorder walk of an MST (shortcutting repeats).
    tour_length <= 2 * MST weight <= 2 * OPT. Returns (tour, length)."""
    dist = distance_matrix(points_or_dist) if euclidean_points else points_or_dist
    n = len(dist)
    if n == 0:
        return [], 0.0
    edges, _ = minimum_spanning_tree(dist)
    children = {i: [] for i in range(n)}
    for u, v in edges:
        children[u].append(v)
    tour, stack = [], [0]
    while stack:
        u = stack.pop()
        tour.append(u)
        stack.extend(reversed(children[u]))
    return tour, tour_length(dist, tour)


def nearest_neighbor_tsp(points):
    dist = distance_matrix(points)
    t = nearest_neighbor_tour(dist)
    return t, tour_length(dist, t)


def exact_tsp(points, max_n: int = 9):
    dist = distance_matrix(points)
    tour, length, nodes = brute_force_tsp(dist, max_n=max_n)
    return tour, length


def tours_to_check(n: int) -> int:
    """Number of distinct tours an exhaustive search must examine: (n-1)!  (or (n-1)!/2 undirected)."""
    return math.factorial(max(n - 1, 0))
