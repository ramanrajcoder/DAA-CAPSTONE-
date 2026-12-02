"""Graph traversal: BFS, DFS (iterative), connected components and Strongly Connected Components.

=============================  ==========  =======
Algorithm                      Time        Space
=============================  ==========  =======
BFS                            O(V + E)    O(V)
DFS (iterative, explicit stk)  O(V + E)    O(V)
Weakly connected components    O(V + E)    O(V)
SCC (Kosaraju, two passes)     O(V + E)    O(V + E)  (needs the transpose graph)
=============================  ==========  =======

Every DFS here uses an explicit stack of neighbour iterators, so there is no recursion-depth limit.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Set, Tuple

from .graph import Graph, Vertex


def _require(graph: Graph, vertex: Vertex) -> None:
    if vertex not in graph:
        raise ValueError(f"unknown start vertex {vertex!r}")


def bfs(graph: Graph, start: Vertex) -> Tuple[List[Vertex], Dict[Vertex, Optional[Vertex]], Dict[Vertex, int]]:
    """Breadth-first search from ``start``.

    Returns (visit order, parent map, level map) where level = fewest edges from ``start``.
    Only vertices reachable from ``start`` appear. O(V + E).
    """
    _require(graph, start)
    order: List[Vertex] = []
    parent: Dict[Vertex, Optional[Vertex]] = {start: None}
    level: Dict[Vertex, int] = {start: 0}
    queue = deque([start])
    while queue:
        vertex = queue.popleft()
        order.append(vertex)
        for neighbour, _ in graph.neighbors(vertex):
            if neighbour not in level:
                level[neighbour] = level[vertex] + 1
                parent[neighbour] = vertex
                queue.append(neighbour)
    return order, parent, level


def _dfs_visit(
    graph: Graph,
    root: Vertex,
    parent: Dict[Vertex, Optional[Vertex]],
    discovery: Dict[Vertex, int],
    finish: Dict[Vertex, int],
    preorder: List[Vertex],
    postorder: List[Vertex],
    clock: int,
) -> int:
    """Iterative DFS tree rooted at ``root``; returns the updated clock."""
    parent[root] = None
    discovery[root] = clock
    clock += 1
    preorder.append(root)
    stack = [(root, iter(graph.neighbors(root)))]
    while stack:
        vertex, neighbours = stack[-1]
        for neighbour, _ in neighbours:
            if neighbour not in discovery:
                parent[neighbour] = vertex
                discovery[neighbour] = clock
                clock += 1
                preorder.append(neighbour)
                stack.append((neighbour, iter(graph.neighbors(neighbour))))
                break
        else:
            finish[vertex] = clock
            clock += 1
            postorder.append(vertex)
            stack.pop()
    return clock


def dfs(
    graph: Graph, start: Vertex
) -> Tuple[List[Vertex], Dict[Vertex, Optional[Vertex]], Dict[Vertex, int], Dict[Vertex, int]]:
    """Depth-first search from ``start``.

    Returns (preorder, parent, discovery times, finish times) for the vertices reachable from
    ``start``. O(V + E).
    """
    _require(graph, start)
    parent: Dict[Vertex, Optional[Vertex]] = {}
    discovery: Dict[Vertex, int] = {}
    finish: Dict[Vertex, int] = {}
    preorder: List[Vertex] = []
    _dfs_visit(graph, start, parent, discovery, finish, preorder, [], 0)
    return preorder, parent, discovery, finish


def _dfs_forest(graph: Graph):
    parent: Dict[Vertex, Optional[Vertex]] = {}
    discovery: Dict[Vertex, int] = {}
    finish: Dict[Vertex, int] = {}
    preorder: List[Vertex] = []
    postorder: List[Vertex] = []
    clock = 0
    for vertex in graph.vertices:
        if vertex not in discovery:
            clock = _dfs_visit(graph, vertex, parent, discovery, finish, preorder, postorder, clock)
    return preorder, parent, discovery, finish, postorder


def dfs_all(
    graph: Graph,
) -> Tuple[List[Vertex], Dict[Vertex, Optional[Vertex]], Dict[Vertex, int], Dict[Vertex, int]]:
    """DFS over the whole graph (a forest): restarts from every undiscovered vertex in insertion
    order, sharing one clock. Returns (preorder, parent, discovery, finish); roots have parent None.
    O(V + E)."""
    preorder, parent, discovery, finish, _ = _dfs_forest(graph)
    return preorder, parent, discovery, finish


def connected_components(graph: Graph) -> List[List[Vertex]]:
    """Weakly connected components (edge directions ignored), each in BFS order. O(V + E)."""
    undirected = graph.to_undirected()
    seen: Set[Vertex] = set()
    components: List[List[Vertex]] = []
    for vertex in undirected.vertices:
        if vertex in seen:
            continue
        order, _, _ = bfs(undirected, vertex)
        seen.update(order)
        components.append(order)
    return components


def strongly_connected_components(graph: Graph) -> List[List[Vertex]]:
    """Kosaraju's algorithm.

    1. DFS the graph and record the finishing order.
    2. DFS the transpose graph in decreasing finish time; every tree found is one SCC.

    Returns the components (each a list of vertices). O(V + E) time, O(V + E) space.
    """
    _, _, _, _, postorder = _dfs_forest(graph)
    transposed = graph.transpose()
    assigned: Set[Vertex] = set()
    components: List[List[Vertex]] = []
    for root in reversed(postorder):
        if root in assigned:
            continue
        component: List[Vertex] = []
        stack = [root]
        assigned.add(root)
        while stack:
            vertex = stack.pop()
            component.append(vertex)
            for neighbour, _ in transposed.neighbors(vertex):
                if neighbour not in assigned:
                    assigned.add(neighbour)
                    stack.append(neighbour)
        components.append(component)
    return components


def is_strongly_connected(graph: Graph) -> bool:
    """True when every vertex can reach every other (an empty graph counts as connected)."""
    return len(strongly_connected_components(graph)) <= 1


def reachable_from(graph: Graph, start: Vertex) -> Set[Vertex]:
    """Set of vertices reachable from ``start`` (including itself). O(V + E)."""
    order, _, _ = bfs(graph, start)
    return set(order)


def has_path(graph: Graph, source: Vertex, target: Vertex) -> bool:
    """True when ``target`` is reachable from ``source``."""
    _require(graph, source)
    if target not in graph:
        return False
    return target in reachable_from(graph, source)


def condensation_summary(graph: Graph) -> Dict[str, object]:
    """SCC condensation: components, vertex -> component index, and the edges between components.

    The condensation is always a DAG; ``is_strongly_connected`` is True when there is one component.
    """
    components = strongly_connected_components(graph)
    component_of = {vertex: index for index, component in enumerate(components) for vertex in component}
    edges: Set[Tuple[int, int]] = set()
    for u, v, _ in graph.edges():
        if component_of[u] != component_of[v]:
            edges.add((component_of[u], component_of[v]))
    return {
        "components": components,
        "component_of": component_of,
        "edges": [pair for pair in edges],
        "sizes": [len(component) for component in components],
        "is_strongly_connected": len(components) <= 1,
    }
