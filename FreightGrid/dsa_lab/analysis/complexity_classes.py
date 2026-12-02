"""Complexity classes (P, NP, NP-hard, NP-complete) with TSP and Graph Coloring demonstrations."""
from __future__ import annotations
from shared.algorithms import merge_sort as sorted_manual
import itertools
import math

CLASS_NOTES = {
    "P": "Decision problems solvable in polynomial time (sorting, shortest path, MST, binary search).",
    "NP": "Decision problems whose YES answers can be VERIFIED in polynomial time given a certificate.",
    "NP-hard": "At least as hard as every problem in NP (need not be in NP itself, need not be a decision problem).",
    "NP-complete": "Both in NP and NP-hard. Solve one in polynomial time and P = NP. Examples: SAT, Graph Coloring (k>=3), "
                   "decision-TSP, Vertex Cover, Hamiltonian Cycle.",
    "Open question": "Whether P = NP is unproven. Measured running times cannot settle it; only proofs can.",
}

TABLE = [
    ("Sorting", "P", "Θ(n log n) comparison lower bound"),
    ("Shortest path (Dijkstra)", "P", "O((V+E) log V)"),
    ("Minimum spanning tree", "P", "O(E log V)"),
    ("Graph 2-coloring", "P", "O(V+E) via BFS"),
    ("Graph k-coloring, k >= 3", "NP-complete", "best known exact ~ exponential"),
    ("TSP (decision: tour <= L ?)", "NP-complete", "O(n^2 2^n) Held-Karp, (n-1)! brute force"),
    ("TSP (optimisation)", "NP-hard", "not in NP as stated (no short certificate for optimality)"),
    ("Hamiltonian cycle", "NP-complete", "backtracking, exponential worst case"),
    ("Vertex cover (decision)", "NP-complete", "2-approximation exists"),
]


# ---- Graph colouring -----------------------------------------------------------------------------
def is_proper_coloring(n, edges, colors) -> bool:
    """Polynomial-time VERIFIER (the 'NP' part)."""
    return len(colors) == n and all(colors[u] != colors[v] for u, v in edges if u != v)


def greedy_coloring(n, edges):
    """Polynomial heuristic (not optimal). Returns colour list."""
    adj = [set() for _ in range(n)]
    for u, v in edges:
        if u != v:
            adj[u].add(v); adj[v].add(u)
    colors = [-1] * n
    for v in sorted_manual(range(n), key=lambda x: -len(adj[x])):       # Welsh-Powell ordering
        used = {colors[w] for w in adj[v] if colors[w] >= 0}
        colors[v] = next(c for c in itertools.count() if c not in used)
    return colors


def k_colorable(n, edges, k: int, max_n: int = 18):
    """Exact backtracking search. Returns (colouring or None, nodes_explored). Exponential in the worst case."""
    if n > max_n:
        raise ValueError(f"exact colouring refused for n={n} > {max_n}")
    if n == 0:
        return [], 0
    if k < 1:
        return None, 0
    adj = [set() for _ in range(n)]
    for u, v in edges:
        if u == v:
            return None, 0          # self loop can never be properly coloured
        adj[u].add(v); adj[v].add(u)
    colors, nodes = [-1] * n, 0

    def bt(v):
        nonlocal nodes
        if v == n:
            return True
        for c in range(k):
            if all(colors[w] != c for w in adj[v]):
                nodes += 1
                colors[v] = c
                if bt(v + 1):
                    return True
                colors[v] = -1
        return False

    return (list(colors), nodes) if bt(0) else (None, nodes)


def chromatic_number(n, edges, max_n: int = 14):
    if n == 0:
        return 0
    for k in range(1, n + 1):
        col, _ = k_colorable(n, edges, k, max_n=max_n)
        if col is not None:
            return k
    return n


# ---- TSP decision version -------------------------------------------------------------------------
def verify_tsp_certificate(dist, tour, bound: float) -> bool:
    """Polynomial-time check that `tour` visits every city once and has length <= bound."""
    n = len(dist)
    if sorted_manual(tour) != list(range(n)):
        return False
    length = sum(dist[tour[i]][tour[(i + 1) % n]] for i in range(n)) if n > 1 else 0.0
    return length <= bound + 1e-12


def search_space_size(n: int) -> dict:
    return dict(n=n, tours=math.factorial(max(n - 1, 0)), subsets_2_pow_n=2 ** n, polynomial_n_cubed=n ** 3)
