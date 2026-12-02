"""Hamiltonian Cycle by backtracking."""
from __future__ import annotations
from shared.algorithms import merge_sort as sorted_manual


def adjacency_from_edges(n: int, edges) -> list[set[int]]:
    adj = [set() for _ in range(n)]
    for u, v in edges:
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"edge {(u, v)} outside 0..{n - 1}")
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    return adj


def hamiltonian_cycle(adj, start: int = 0):
    """One Hamiltonian cycle as [start, ..., last] (closing edge last->start implied) or None.
    Trivial cases: 0 vertices -> None, 1 vertex -> [0], 2 vertices -> None (no simple cycle)."""
    return hamiltonian_cycle_with_stats(adj, start)[0]


def hamiltonian_cycle_with_stats(adj, start: int = 0):
    """Returns (cycle_or_None, nodes_explored)."""
    n = len(adj)
    if n == 0:
        return None, 0
    if n == 1:
        return [0], 1
    if n == 2:
        return None, 1
    if not 0 <= start < n:
        raise ValueError("start vertex out of range")
    path, used, nodes = [start], [False] * n, 1
    used[start] = True

    def extend(v):
        nonlocal nodes
        if len(path) == n:
            return start in adj[v]
        for w in sorted_manual(adj[v]):
            if not used[w]:
                nodes += 1
                used[w] = True
                path.append(w)
                if extend(w):
                    return True
                path.pop()
                used[w] = False
        return False

    return (list(path), nodes) if extend(start) else (None, nodes)


def count_hamiltonian_cycles(adj) -> int:
    """Number of distinct undirected cycles (orientation ignored). Keep n <= 11."""
    n = len(adj)
    if n < 3:
        return 0
    total = 0

    def dfs(v, visited, length):
        nonlocal total
        if length == n:
            total += 0 in adj[v]
            return
        for w in adj[v]:
            if not visited >> w & 1:
                dfs(w, visited | 1 << w, length + 1)

    dfs(0, 1, 1)
    return total // 2


def is_hamiltonian_cycle(adj, cycle) -> bool:
    n = len(adj)
    if cycle is None or len(cycle) != n or sorted_manual(cycle) != list(range(n)):
        return False
    if n == 1:
        return True
    return all(cycle[(i + 1) % n] in adj[cycle[i]] for i in range(n))
