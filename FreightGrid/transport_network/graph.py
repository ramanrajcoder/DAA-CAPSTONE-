"""Weighted directed graph (adjacency lists) and the conversion from shared road records.

Representation: ``{vertex: {neighbour: weight}}`` with insertion-ordered dictionaries, so vertex and
neighbour iteration order is deterministic. Space O(V + E). Weights are road distances in km.

=========================  ==============
Operation                  Time
=========================  ==============
add_vertex / add_edge      O(1)
has_edge / weight          O(1)
neighbors(u)               O(deg u)
remove_edge                O(1)
transpose / to_undirected  O(V + E)
adjacency_matrix           O(V^2)
=========================  ==============
"""

from __future__ import annotations

from typing import Any, Dict, Hashable, Iterable, List, Mapping, Optional, Sequence, Tuple

Vertex = Hashable
Edge = Tuple[Vertex, Vertex, float]
INF = float("inf")


class Graph:
    """Directed weighted graph; undirected roads are stored as two opposite edges."""

    def __init__(self) -> None:
        self._adjacency: Dict[Vertex, Dict[Vertex, float]] = {}

    # ----------------------------------------------------------------- building
    def add_vertex(self, vertex: Vertex) -> None:
        """Add an isolated vertex (no effect if it exists). O(1)."""
        self._adjacency.setdefault(vertex, {})

    def add_edge(self, source: Vertex, destination: Vertex, weight: float = 1.0) -> None:
        """Add the directed edge source -> destination, creating missing vertices.

        An existing edge between the same pair is overwritten. O(1)."""
        self.add_vertex(source)
        self.add_vertex(destination)
        self._adjacency[source][destination] = float(weight)

    def add_undirected_edge(self, first: Vertex, second: Vertex, weight: float = 1.0) -> None:
        """Add both directions with the same weight. O(1)."""
        self.add_edge(first, second, weight)
        self.add_edge(second, first, weight)

    def remove_edge(self, source: Vertex, destination: Vertex) -> bool:
        """Delete source -> destination; False if it did not exist. O(1)."""
        if source in self._adjacency and destination in self._adjacency[source]:
            del self._adjacency[source][destination]
            return True
        return False

    # ------------------------------------------------------------------ queries
    def __contains__(self, vertex: Vertex) -> bool:
        return vertex in self._adjacency

    def __len__(self) -> int:
        return len(self._adjacency)

    def has_vertex(self, vertex: Vertex) -> bool:
        return vertex in self._adjacency

    def has_edge(self, source: Vertex, destination: Vertex) -> bool:
        return source in self._adjacency and destination in self._adjacency[source]

    def weight(self, source: Vertex, destination: Vertex) -> float:
        """Weight of source -> destination (ValueError if there is no such edge)."""
        if not self.has_edge(source, destination):
            raise ValueError(f"no edge {source!r} -> {destination!r}")
        return self._adjacency[source][destination]

    def neighbors(self, vertex: Vertex) -> List[Tuple[Vertex, float]]:
        """Outgoing (neighbour, weight) pairs in insertion order. O(deg)."""
        if vertex not in self._adjacency:
            raise ValueError(f"unknown vertex {vertex!r}")
        return list(self._adjacency[vertex].items())

    @property
    def vertices(self) -> List[Vertex]:
        """Vertices in insertion order."""
        return list(self._adjacency)

    @property
    def vertex_count(self) -> int:
        return len(self._adjacency)

    @property
    def edge_count(self) -> int:
        """Number of directed edges."""
        return sum(len(targets) for targets in self._adjacency.values())

    def edges(self) -> List[Edge]:
        """All directed edges (u, v, weight)."""
        return [(u, v, w) for u, targets in self._adjacency.items() for v, w in targets.items()]

    # ---------------------------------------------------------- transformations
    def transpose(self) -> "Graph":
        """Graph with every edge reversed. O(V + E)."""
        reversed_graph = Graph()
        for vertex in self._adjacency:
            reversed_graph.add_vertex(vertex)
        for u, v, w in self.edges():
            reversed_graph.add_edge(v, u, w)
        return reversed_graph

    def to_undirected(self) -> "Graph":
        """Symmetric copy: for u-v the smaller of the two directed weights is used. O(V + E)."""
        undirected = Graph()
        for vertex in self._adjacency:
            undirected.add_vertex(vertex)
        for u, v, w in self.edges():
            if undirected.has_edge(u, v):
                w = min(w, undirected.weight(u, v))
            undirected.add_undirected_edge(u, v, w)
        return undirected

    def copy(self) -> "Graph":
        clone = Graph()
        for vertex in self._adjacency:
            clone.add_vertex(vertex)
        for u, v, w in self.edges():
            clone.add_edge(u, v, w)
        return clone

    def adjacency_matrix(self) -> List[List[float]]:
        """V x V matrix in ``vertices`` order: 0 on the diagonal, weight where an edge exists,
        infinity elsewhere. O(V^2)."""
        order = self.vertices
        index = {vertex: i for i, vertex in enumerate(order)}
        matrix = [[INF] * len(order) for _ in order]
        for i in range(len(order)):
            matrix[i][i] = 0.0
        for u, v, w in self.edges():
            if u != v:
                matrix[index[u]][index[v]] = w
        return matrix


def build_graph(
    roads: Iterable[Mapping[str, Any]],
    locations: Optional[Iterable[Mapping[str, Any]]] = None,
    include_statuses: Sequence[str] = ("Open",),
) -> Graph:
    """Build a Graph from shared road records.

    Only roads whose ``route_status`` is in ``include_statuses`` become edges; bidirectional roads add
    both directions. When ``locations`` is given every ``city_name`` becomes a vertex, so cities
    without usable roads still appear (as isolated vertices). O(V + E).
    """
    graph = Graph()
    for location in locations or []:
        graph.add_vertex(location["city_name"])
    for road in roads:
        if road.get("route_status", "Open") not in include_statuses:
            continue
        source, destination, distance = road["source"], road["destination"], float(road["distance"])
        # keep the shortest of several parallel roads
        if not graph.has_edge(source, destination) or distance < graph.weight(source, destination):
            graph.add_edge(source, destination, distance)
        if road.get("is_bidirectional", True):
            if not graph.has_edge(destination, source) or distance < graph.weight(destination, source):
                graph.add_edge(destination, source, distance)
    return graph
