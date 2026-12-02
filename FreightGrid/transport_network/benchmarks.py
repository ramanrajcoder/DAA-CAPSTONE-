"""Real timing of the graph algorithms on randomly generated connected graphs.

Nothing is pre-recorded: every number comes from running the implementations in this package on the
machine that calls :func:`benchmark_graph_algorithms` (best wall-clock time of ``repeats`` runs).
"""

from __future__ import annotations

import random
from time import perf_counter
from typing import Any, Callable, Dict, List, Sequence

from .graph import Graph
from .mst import kruskal, prim
from .shortest_paths import bellman_ford, dijkstra, floyd_warshall
from .traversal import bfs, dfs, strongly_connected_components

MAX_FLOYD_N = 150        # O(V^3) in pure Python: larger sizes are skipped
MAX_BELLMAN_FORD_N = 400


def random_connected_graph(n: int, seed: int = 1, extra_edges_per_vertex: float = 2.0) -> Graph:
    """Random connected undirected graph on vertices 0..n-1 with integer weights 1..100.

    A random spanning tree guarantees connectivity; extra random edges add cycles."""
    if n < 1:
        raise ValueError("n must be at least 1")
    rng = random.Random(seed)
    graph = Graph()
    graph.add_vertex(0)
    for vertex in range(1, n):
        graph.add_undirected_edge(vertex, rng.randrange(vertex), float(rng.randint(1, 100)))
    for _ in range(int(extra_edges_per_vertex * n)):
        a, b = rng.randrange(n), rng.randrange(n)
        if a != b and not graph.has_edge(a, b):
            graph.add_undirected_edge(a, b, float(rng.randint(1, 100)))
    return graph


def benchmark_graph_algorithms(
    sizes: Sequence[int] = (50, 100, 200), seed: int = 1, repeats: int = 3
) -> List[Dict[str, Any]]:
    """Time BFS, DFS, SCC, Kruskal, Prim, Dijkstra, Bellman-Ford and Floyd-Warshall.

    Rows: {algorithm, n, edges (directed), seconds (best of ``repeats``)}. Floyd-Warshall and
    Bellman-Ford are skipped above MAX_FLOYD_N / MAX_BELLMAN_FORD_N vertices.
    """
    rows: List[Dict[str, Any]] = []
    for n in sizes:
        graph = random_connected_graph(n, seed)
        runners: Dict[str, Callable[[], Any]] = {
            "BFS": lambda: bfs(graph, 0),
            "DFS": lambda: dfs(graph, 0),
            "SCC (Kosaraju)": lambda: strongly_connected_components(graph),
            "Kruskal": lambda: kruskal(graph),
            "Prim": lambda: prim(graph),
            "Dijkstra": lambda: dijkstra(graph, 0),
        }
        if n <= MAX_BELLMAN_FORD_N:
            runners["Bellman-Ford"] = lambda: bellman_ford(graph, 0)
        if n <= MAX_FLOYD_N:
            runners["Floyd-Warshall"] = lambda: floyd_warshall(graph)
        for name, run in runners.items():
            best = None
            for _ in range(max(1, repeats)):
                started = perf_counter()
                run()
                elapsed = perf_counter() - started
                best = elapsed if best is None else min(best, elapsed)
            rows.append({"algorithm": name, "n": n, "edges": graph.edge_count, "seconds": best})
    return rows
