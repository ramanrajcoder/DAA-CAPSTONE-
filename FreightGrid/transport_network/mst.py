"""Minimum spanning trees: Kruskal (with Union-Find) and Prim (with a binary heap).

Both run on ``graph.to_undirected()`` and return a spanning *forest* when the graph is disconnected.

=====================  =============  =========
Algorithm              Time           Space
=====================  =============  =========
Kruskal                O(E log E)     O(V + E)
Prim (binary heap)     O(E log V)     O(V)
Union-Find operation   O(alpha(V))    O(V)   (path compression + union by rank)
=====================  =============  =========

Kruskal extracts the cheapest edge with the project's own MinHeap (a heap-sort of the edge list),
so no built-in sorting is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Hashable, List, Optional, Tuple

from .graph import Graph, Vertex
from .priority_queue import MinHeap


class UnionFind:
    """Disjoint sets with path compression and union by rank."""

    def __init__(self, items=()) -> None:
        self._parent: Dict[Hashable, Hashable] = {}
        self._rank: Dict[Hashable, int] = {}
        self.set_count = 0
        for item in items:
            self.add(item)

    def add(self, item: Hashable) -> None:
        if item not in self._parent:
            self._parent[item] = item
            self._rank[item] = 0
            self.set_count += 1

    def find(self, item: Hashable) -> Hashable:
        """Representative of ``item``'s set (path compression, iterative)."""
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, first: Hashable, second: Hashable) -> bool:
        """Merge the two sets; False when they were already the same set."""
        a, b = self.find(first), self.find(second)
        if a == b:
            return False
        if self._rank[a] < self._rank[b]:
            a, b = b, a
        self._parent[b] = a
        if self._rank[a] == self._rank[b]:
            self._rank[a] += 1
        self.set_count -= 1
        return True


@dataclass
class MSTResult:
    """Spanning tree / forest produced by Kruskal or Prim."""

    algorithm: str
    edges: List[Tuple[Vertex, Vertex, float]]
    total_weight: float
    is_connected: bool
    components: int
    steps: List[Dict[str, Any]] = field(default_factory=list)


def _undirected_edge_list(undirected: Graph) -> List[Tuple[Vertex, Vertex, float]]:
    index = {vertex: i for i, vertex in enumerate(undirected.vertices)}
    return [(u, v, w) for u, v, w in undirected.edges() if index[u] <= index[v]]


def kruskal(graph: Graph) -> MSTResult:
    """Kruskal's algorithm: take edges in increasing weight, keep an edge when it joins two
    different trees. ``steps`` lists every edge considered with its accept / reject decision."""
    undirected = graph.to_undirected()
    edge_list = _undirected_edge_list(undirected)
    heap = MinHeap()
    for position, (_, _, weight) in enumerate(edge_list):
        heap.push(position, weight)
    union_find = UnionFind(undirected.vertices)
    chosen: List[Tuple[Vertex, Vertex, float]] = []
    steps: List[Dict[str, Any]] = []
    total = 0.0
    while len(heap):
        position, weight = heap.pop()
        u, v, _ = edge_list[position]
        accepted = union_find.union(u, v)
        if accepted:
            chosen.append((u, v, weight))
            total += weight
        steps.append({"edge": (u, v), "weight": weight, "accepted": accepted})
    return MSTResult("Kruskal", chosen, total, union_find.set_count <= 1, union_find.set_count, steps)


def prim(graph: Graph, start: Optional[Vertex] = None) -> MSTResult:
    """Prim's algorithm: grow one tree from ``start`` (default: first vertex), always adding the
    cheapest edge leaving it. Unreached vertices start new trees, giving a forest."""
    undirected = graph.to_undirected()
    if start is not None and start not in undirected:
        raise ValueError(f"unknown start vertex {start!r}")
    roots = list(undirected.vertices)
    if start is not None:
        roots.remove(start)
        roots.insert(0, start)
    in_tree = set()
    chosen: List[Tuple[Vertex, Vertex, float]] = []
    steps: List[Dict[str, Any]] = []
    total = 0.0
    components = 0
    for root in roots:
        if root in in_tree:
            continue
        components += 1
        heap = MinHeap()
        best_parent: Dict[Vertex, Optional[Vertex]] = {root: None}
        heap.push(root, 0.0)
        while len(heap):
            vertex, weight = heap.pop()
            in_tree.add(vertex)
            if best_parent[vertex] is not None:
                chosen.append((best_parent[vertex], vertex, weight))
                total += weight
                steps.append({"edge": (best_parent[vertex], vertex), "weight": weight, "accepted": True})
            for neighbour, edge_weight in undirected.neighbors(vertex):
                if neighbour not in in_tree and heap.push(neighbour, edge_weight):
                    best_parent[neighbour] = vertex
    return MSTResult("Prim", chosen, total, components <= 1, components, steps)
