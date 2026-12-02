"""Travelling Salesperson heuristics and exact solvers, and multi-stop delivery route planning.

A *tour* is a permutation of city indices; ``dist`` is a square matrix (it may be asymmetric because
of one-way roads, and may contain ``inf`` for unreachable pairs). By default tours are closed (return to
the starting city); ``closed=False`` optimises the open path instead.

==========================  ====================  ==========
Algorithm                   Time                  Space
==========================  ====================  ==========
Nearest Neighbour           O(n^2)                O(n)
2-opt (full re-evaluation)  O(passes * n^3)       O(n)
Held-Karp (exact DP)        O(n^2 * 2^n)          O(n * 2^n)   (hard limit n <= 13)
Brute force (reference)     O(n!)                 O(n)         (limit n <= 9)
==========================  ====================  ==========

Nearest Neighbour is a greedy heuristic with no worst-case guarantee; 2-opt repeatedly reverses a tour
segment while that shortens the tour (re-measuring the whole tour, which keeps it correct for asymmetric
distances); Held-Karp is the exact bitmask dynamic programme.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import permutations
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .graph import INF, Graph, Vertex
from .shortest_paths import ShortestPathResult, dijkstra

Matrix = Sequence[Sequence[float]]
HELD_KARP_LIMIT = 13
BRUTE_FORCE_LIMIT = 9


def tour_length(dist: Matrix, tour: Sequence[int], closed: bool = True) -> float:
    """Total distance of the tour (including the return leg when ``closed``). O(n)."""
    total = 0.0
    for a, b in zip(tour, tour[1:]):
        total += dist[a][b]
    if closed and len(tour) > 1:
        total += dist[tour[-1]][tour[0]]
    return total


def nearest_neighbour(dist: Matrix, start: int = 0) -> List[int]:
    """Greedy tour: from the current city always go to the closest unvisited one (ties: lowest index)."""
    n = len(dist)
    if not 0 <= start < n:
        raise ValueError("start index out of range")
    unvisited = [city for city in range(n) if city != start]
    tour = [start]
    current = start
    while unvisited:
        best = unvisited[0]
        for city in unvisited[1:]:
            if dist[current][city] < dist[current][best]:
                best = city
        unvisited.remove(best)
        tour.append(best)
        current = best
    return tour


def two_opt(dist: Matrix, tour: Sequence[int], closed: bool = True) -> Tuple[List[int], float, int, int]:
    """2-opt local search; the first city of ``tour`` stays fixed.

    For every segment tour[i..j] the reversed version is tried; an improving reversal is kept and the
    scan repeats until a full pass finds none. Returns (tour, length, improvements, passes).
    """
    best = list(tour)
    best_length = tour_length(dist, best, closed)
    improvements = passes = 0
    improved = len(best) > 2
    while improved:
        improved = False
        passes += 1
        for i in range(1, len(best) - 1):
            for j in range(i + 1, len(best)):
                candidate = best[:i] + best[i : j + 1][::-1] + best[j + 1 :]
                length = tour_length(dist, candidate, closed)
                if length < best_length - 1e-9:
                    best, best_length = candidate, length
                    improvements += 1
                    improved = True
    return best, best_length, improvements, passes


def held_karp(dist: Matrix, start: int = 0, closed: bool = True) -> Tuple[List[int], float]:
    """Exact TSP by dynamic programming over subsets (Held-Karp).

    ``cost[mask][j]`` = cheapest path that starts at ``start``, visits exactly the cities in ``mask`` and
    ends at city ``j``. Raises ValueError for more than 13 cities. Returns (tour, length).
    """
    n = len(dist)
    if n == 0 or not 0 <= start < n:
        raise ValueError("need at least one city and a valid start index")
    if n > HELD_KARP_LIMIT:
        raise ValueError(f"Held-Karp is limited to {HELD_KARP_LIMIT} cities (got {n})")
    if n == 1:
        return [start], 0.0
    others = [city for city in range(n) if city != start]
    m = len(others)
    full = (1 << m) - 1
    cost = [[INF] * m for _ in range(1 << m)]
    previous: List[List[Optional[int]]] = [[None] * m for _ in range(1 << m)]
    for j in range(m):
        cost[1 << j][j] = dist[start][others[j]]
    for mask in range(1, full + 1):
        for j in range(m):
            if not mask & (1 << j) or cost[mask][j] == INF:
                continue
            for k in range(m):
                if mask & (1 << k):
                    continue
                new_mask = mask | (1 << k)
                candidate = cost[mask][j] + dist[others[j]][others[k]]
                if candidate < cost[new_mask][k]:
                    cost[new_mask][k] = candidate
                    previous[new_mask][k] = j
    best_length, best_end = INF, None
    for j in range(m):
        total = cost[full][j] + (dist[others[j]][start] if closed else 0.0)
        if total < best_length:
            best_length, best_end = total, j
    if best_end is None:  # no finite tour exists
        return [start] + others, INF
    order: List[int] = []
    mask, j = full, best_end
    while j is not None:
        order.append(others[j])
        mask, j = mask & ~(1 << j), previous[mask][j]
    order.append(start)
    order.reverse()
    return order, best_length


def brute_force_tsp(dist: Matrix, start: int = 0, closed: bool = True) -> Tuple[List[int], float]:
    """Try every permutation (reference solver, at most 9 cities). Returns (tour, length)."""
    n = len(dist)
    if n == 0 or not 0 <= start < n:
        raise ValueError("need at least one city and a valid start index")
    if n > BRUTE_FORCE_LIMIT:
        raise ValueError(f"brute force is limited to {BRUTE_FORCE_LIMIT} cities (got {n})")
    others = [city for city in range(n) if city != start]
    best_tour, best_length = [start] + others, INF
    for permutation in permutations(others):
        tour = [start, *permutation]
        length = tour_length(dist, tour, closed)
        if length < best_length:
            best_tour, best_length = tour, length
    if best_length == INF and n == 1:
        return [start], 0.0
    return best_tour, best_length


def _matrix_with_results(graph: Graph, cities: Sequence[Vertex]) -> Tuple[List[List[float]], Dict[Vertex, ShortestPathResult]]:
    for city in cities:
        if city not in graph:
            raise ValueError(f"unknown city {city!r}")
    results = {city: dijkstra(graph, city) for city in cities}
    return [[results[a].dist[b] for b in cities] for a in cities], results


def distance_matrix(graph: Graph, cities: Sequence[Vertex]) -> List[List[float]]:
    """Shortest-path distance between every pair of ``cities`` (Dijkstra from each; inf if unreachable)."""
    return _matrix_with_results(graph, cities)[0]


@dataclass
class RoutePlan:
    """Result of planning a multi-stop delivery route. Orders list city names and start at the depot."""

    depot: Vertex
    stops: List[Vertex]
    unreachable_stops: List[Vertex]
    return_to_depot: bool
    nearest_neighbour: Dict[str, Any]
    two_opt: Dict[str, Any]
    exact: Optional[Dict[str, Any]]
    best_algorithm: str
    final_order: List[Vertex]
    total_distance: float
    full_path: List[Vertex]
    legs: List[Dict[str, Any]]
    timings_ms: Dict[str, float]
    optimality_gap_pct: Optional[float]
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def plan_multi_stop_route(
    graph: Graph,
    depot: Vertex,
    stops: Sequence[Vertex],
    return_to_depot: bool = True,
    exact_limit: int = 10,
) -> RoutePlan:
    """Plan an ordered delivery sequence from ``depot`` through ``stops``.

    1. Shortest-path (Dijkstra) distances between the depot and all stops form the metric.
    2. Nearest Neighbour builds a tour; 2-opt improves it.
    3. When depot + stops <= ``exact_limit`` (and <= 13) Held-Karp gives the exact optimum for comparison.
    4. The route is expanded into the real road path between consecutive stops.

    Stops that cannot be reached from the depot (or are not in the network) are skipped and reported in
    ``unreachable_stops``. If some stop cannot return to the depot (one-way roads) the plan falls back to an
    open path and says so in ``notes``.
    """
    if depot not in graph:
        raise ValueError(f"unknown depot {depot!r}")
    unique_stops: List[Vertex] = []
    for stop in stops:
        if stop != depot and stop not in unique_stops:
            unique_stops.append(stop)
    timings: Dict[str, float] = {}
    notes: List[str] = []

    started = perf_counter()
    from_depot = dijkstra(graph, depot)
    unreachable = [s for s in unique_stops if s not in graph or from_depot.dist[s] == INF]
    reachable = [s for s in unique_stops if s not in unreachable]
    if unreachable:
        notes.append("Skipped unreachable stop(s): " + ", ".join(str(s) for s in unreachable))
    cities = [depot, *reachable]
    matrix, results = _matrix_with_results(graph, cities)
    timings["distance_matrix"] = (perf_counter() - started) * 1000.0

    if not reachable:
        return RoutePlan(depot, [], unreachable, return_to_depot,
                         {"order": [depot], "distance": 0.0}, {"order": [depot], "distance": 0.0, "improvements": 0},
                         None, "None (no reachable stops)", [depot], 0.0, [depot], [], timings, None, notes)

    closed = return_to_depot
    if closed and any(matrix[i][0] == INF for i in range(1, len(cities))):
        closed = False
        notes.append("Some stops cannot return to the depot (one-way roads); planned an open path instead.")

    started = perf_counter()
    nn_tour = nearest_neighbour(matrix, 0)
    timings["nearest_neighbour"] = (perf_counter() - started) * 1000.0
    nn_length = tour_length(matrix, nn_tour, closed)

    started = perf_counter()
    opt_tour, opt_length, improvements, _ = two_opt(matrix, nn_tour, closed)
    timings["two_opt"] = (perf_counter() - started) * 1000.0

    exact: Optional[Dict[str, Any]] = None
    gap: Optional[float] = None
    if len(cities) <= min(exact_limit, HELD_KARP_LIMIT):
        started = perf_counter()
        exact_tour, exact_length = held_karp(matrix, 0, closed)
        timings["exact"] = (perf_counter() - started) * 1000.0
        exact = {"order": [cities[i] for i in exact_tour], "distance": exact_length}
        if exact_length > 0:
            gap = round((opt_length - exact_length) / exact_length * 100.0, 4)
        else:
            gap = 0.0
    else:
        notes.append(f"Exact solver skipped: {len(cities)} cities exceed the limit of {min(exact_limit, HELD_KARP_LIMIT)}.")

    if exact is not None:
        best_name, final_indices, total = "Exact (Held-Karp)", exact_tour, exact_length
    else:
        best_name, final_indices, total = "2-opt", opt_tour, opt_length
    final_order = [cities[i] for i in final_indices]

    legs: List[Dict[str, Any]] = []
    full_path: List[Vertex] = [final_order[0]]
    sequence = list(final_order) + ([final_order[0]] if closed and len(final_order) > 1 else [])
    for a, b in zip(sequence, sequence[1:]):
        path = results[a].path_to(b)
        legs.append({"from": a, "to": b, "distance": results[a].dist[b], "path": path})
        full_path.extend(path[1:])

    return RoutePlan(
        depot=depot,
        stops=reachable,
        unreachable_stops=unreachable,
        return_to_depot=closed,
        nearest_neighbour={"order": [cities[i] for i in nn_tour], "distance": nn_length},
        two_opt={"order": [cities[i] for i in opt_tour], "distance": opt_length, "improvements": improvements},
        exact=exact,
        best_algorithm=best_name,
        final_order=final_order,
        total_distance=total,
        full_path=full_path,
        legs=legs,
        timings_ms=timings,
        optimality_gap_pct=gap,
        notes=notes,
    )
