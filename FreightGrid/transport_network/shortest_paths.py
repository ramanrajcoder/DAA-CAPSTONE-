"""Single-source and all-pairs shortest paths.

======================  ===============  ===========  =========================================
Algorithm               Time             Space        Notes
======================  ===============  ===========  =========================================
Dijkstra (binary heap)  O((V + E) logV)  O(V)         non-negative weights only (else ValueError)
Bellman-Ford            O(V * E)         O(V)         negative weights ok; detects negative cycles
Floyd-Warshall          O(V^3)           O(V^2)       all pairs; negative cycles detected on diagonal
======================  ===============  ===========  =========================================

Unreachable vertices have distance ``float("inf")``. Each result carries operation counters
(``relaxations`` = successful distance improvements, ``edges_examined`` = edges looked at) so the UI can
show how much work each algorithm did.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .graph import INF, Graph, Vertex
from .priority_queue import MinHeap


@dataclass
class ShortestPathResult:
    """Distances and predecessor links from one source."""

    algorithm: str
    source: Vertex
    dist: Dict[Vertex, float]
    parent: Dict[Vertex, Optional[Vertex]]
    relaxations: int = 0
    edges_examined: int = 0
    settled_order: List[Vertex] = field(default_factory=list)
    negative_cycle: bool = False
    cycle: List[Vertex] = field(default_factory=list)

    def distance_to(self, vertex: Vertex) -> float:
        if vertex not in self.dist:
            raise ValueError(f"unknown vertex {vertex!r}")
        return self.dist[vertex]

    def path_to(self, vertex: Vertex) -> List[Vertex]:
        """Vertices from the source to ``vertex``; [] when unreachable."""
        if vertex not in self.dist:
            raise ValueError(f"unknown vertex {vertex!r}")
        if self.negative_cycle:
            raise ValueError("paths are undefined: a negative cycle is reachable from the source")
        if self.dist[vertex] == INF:
            return []
        path = [vertex]
        while self.parent[path[-1]] is not None:
            path.append(self.parent[path[-1]])
        path.reverse()
        return path


def _require(graph: Graph, vertex: Vertex) -> None:
    if vertex not in graph:
        raise ValueError(f"unknown vertex {vertex!r}")


def dijkstra(graph: Graph, source: Vertex, target: Optional[Vertex] = None) -> ShortestPathResult:
    """Dijkstra's algorithm with a binary heap and decrease-key.

    With ``target`` the search stops as soon as the target is settled (distances of other vertices
    may then be provisional). Raises ValueError for negative edge weights. O((V + E) log V).
    """
    _require(graph, source)
    if target is not None:
        _require(graph, target)
    for u, v, w in graph.edges():
        if w < 0:
            raise ValueError(f"Dijkstra requires non-negative weights; edge {u!r} -> {v!r} has {w}")
    dist = {vertex: INF for vertex in graph.vertices}
    parent: Dict[Vertex, Optional[Vertex]] = {vertex: None for vertex in graph.vertices}
    dist[source] = 0.0
    heap = MinHeap()
    heap.push(source, 0.0)
    settled: List[Vertex] = []
    relaxations = examined = 0
    while len(heap):
        vertex, distance = heap.pop()
        settled.append(vertex)
        if vertex == target:
            break
        for neighbour, weight in graph.neighbors(vertex):
            examined += 1
            candidate = distance + weight
            if candidate < dist[neighbour]:
                dist[neighbour] = candidate
                parent[neighbour] = vertex
                heap.push(neighbour, candidate)
                relaxations += 1
    return ShortestPathResult("Dijkstra", source, dist, parent, relaxations, examined, settled)


def bellman_ford(graph: Graph, source: Vertex) -> ShortestPathResult:
    """Bellman-Ford: relax every edge up to V-1 times (stops early when nothing changes), then one
    extra pass; any further improvement proves a negative cycle reachable from ``source`` and the cycle
    is returned (closed list following edge directions). O(V * E)."""
    _require(graph, source)
    vertices = graph.vertices
    edges = graph.edges()
    dist = {vertex: INF for vertex in vertices}
    parent: Dict[Vertex, Optional[Vertex]] = {vertex: None for vertex in vertices}
    dist[source] = 0.0
    relaxations = examined = 0
    for _ in range(max(len(vertices) - 1, 0)):
        changed = False
        for u, v, w in edges:
            examined += 1
            if dist[u] != INF and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                parent[v] = u
                relaxations += 1
                changed = True
        if not changed:
            break
    result = ShortestPathResult("Bellman-Ford", source, dist, parent, relaxations, examined)
    for u, v, w in edges:
        examined += 1
        if dist[u] != INF and dist[u] + w < dist[v]:
            parent[v] = u
            result.negative_cycle = True
            result.cycle = _extract_cycle(parent, v, len(vertices))
            break
    result.edges_examined = examined
    return result


def _extract_cycle(parent: Dict[Vertex, Optional[Vertex]], start: Vertex, size: int) -> List[Vertex]:
    inside = start
    for _ in range(size):  # walking back V steps is guaranteed to land inside the cycle
        if parent[inside] is None:
            return []
        inside = parent[inside]
    cycle = [inside]
    current = parent[inside]
    while current is not None and current != inside:
        cycle.append(current)
        current = parent[current]
    cycle.append(inside)
    cycle.reverse()
    return cycle


@dataclass
class FloydWarshallResult:
    """All-pairs distances; vertices are indexed in ``vertices`` order."""

    vertices: List[Vertex]
    dist: List[List[float]]
    next_hop: List[List[Optional[int]]]
    negative_cycle: bool
    operations: int
    updates: int

    def _index(self, vertex: Vertex) -> int:
        try:
            return self.vertices.index(vertex)
        except ValueError as exc:
            raise ValueError(f"unknown vertex {vertex!r}") from exc

    def distance(self, source: Vertex, target: Vertex) -> float:
        return self.dist[self._index(source)][self._index(target)]

    def path(self, source: Vertex, target: Vertex) -> List[Vertex]:
        """Shortest path as vertex names; [] when unreachable."""
        if self.negative_cycle:
            raise ValueError("paths are undefined: the graph contains a negative cycle")
        i, j = self._index(source), self._index(target)
        if i == j:
            return [source]
        if self.next_hop[i][j] is None:
            return []
        path = [source]
        while i != j:
            i = self.next_hop[i][j]
            path.append(self.vertices[i])
        return path


def floyd_warshall(graph: Graph) -> FloydWarshallResult:
    """Floyd-Warshall dynamic programme: ``d[i][j]`` using only intermediate vertices 0..k.

    Recurrence: d_k[i][j] = min(d_{k-1}[i][j], d_{k-1}[i][k] + d_{k-1}[k][j]). O(V^3) time, O(V^2) space.
    A negative value on the diagonal reveals a negative cycle.
    """
    vertices = graph.vertices
    n = len(vertices)
    index = {vertex: i for i, vertex in enumerate(vertices)}
    dist = [[INF] * n for _ in range(n)]
    next_hop: List[List[Optional[int]]] = [[None] * n for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0.0
    for u, v, w in graph.edges():
        i, j = index[u], index[v]
        if w < dist[i][j]:
            dist[i][j] = w
            next_hop[i][j] = j
    operations = updates = 0
    for k in range(n):
        row_k = dist[k]
        for i in range(n):
            d_ik = dist[i][k]
            if d_ik == INF:
                continue
            row_i = dist[i]
            for j in range(n):
                operations += 1
                candidate = d_ik + row_k[j]
                if candidate < row_i[j]:
                    row_i[j] = candidate
                    next_hop[i][j] = next_hop[i][k]
                    updates += 1
    negative = any(dist[i][i] < 0 for i in range(n))
    return FloydWarshallResult(vertices, dist, next_hop, negative, operations, updates)


def shortest_path(
    graph: Graph, source: Vertex, target: Vertex, algorithm: str = "dijkstra"
) -> Tuple[float, List[Vertex]]:
    """(distance, path) between two vertices using the named algorithm
    ('dijkstra', 'bellman_ford' or 'floyd_warshall')."""
    name = algorithm.lower().replace("-", "_").replace(" ", "_")
    if name == "dijkstra":
        result = dijkstra(graph, source, target)
        return result.dist[target], result.path_to(target)
    if name == "bellman_ford":
        result = bellman_ford(graph, source)
        _require(graph, target)
        return result.dist[target], result.path_to(target)
    if name == "floyd_warshall":
        _require(graph, source)
        _require(graph, target)
        all_pairs = floyd_warshall(graph)
        return all_pairs.distance(source, target), all_pairs.path(source, target)
    raise ValueError(f"unknown algorithm {algorithm!r}; use dijkstra, bellman_ford or floyd_warshall")
