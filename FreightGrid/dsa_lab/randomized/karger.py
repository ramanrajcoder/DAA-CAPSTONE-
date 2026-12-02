"""Karger's randomized Min-Cut (Monte Carlo)."""
from __future__ import annotations
import itertools
import math
import random


class _DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        self.p[a] = b
        return True


def karger_single_trial(n: int, edges, rng: random.Random):
    """One contraction run. Contracts edges in a random order until 2 super-vertices remain.

    Returns (cut_size, cut_edges). A random edge permutation processed with union-find is
    equivalent to repeatedly contracting a uniformly random remaining edge.
    """
    if n < 2:
        raise ValueError("need at least 2 vertices")
    order = list(edges)
    rng.shuffle(order)
    dsu, comps = _DSU(n), n
    for u, v in order:
        if comps == 2:
            break
        if dsu.union(u, v):
            comps -= 1
    if comps > 2:               # graph disconnected -> min cut is 0
        return 0, []
    cut = [(u, v) for u, v in edges if dsu.find(u) != dsu.find(v)]
    return len(cut), cut


def karger_min_cut(n: int, edges, trials: int | None = None, seed: int | None = None):
    """Repeat trials and keep the best. Default trials = ceil(n^2/2 * ln n) gives failure prob <= 1/n.

    Returns dict(cut_size, cut_edges, trials, cut_sizes_per_trial).
    """
    rng = random.Random(seed)
    if trials is None:
        trials = max(1, math.ceil(n * n / 2 * math.log(max(n, 2))))
    best, best_edges, sizes = None, [], []
    for _ in range(trials):
        size, ce = karger_single_trial(n, edges, rng)
        sizes.append(size)
        if best is None or size < best:
            best, best_edges = size, ce
    return dict(cut_size=best, cut_edges=best_edges, trials=trials, cut_sizes_per_trial=sizes)


def success_probability_lower_bound(n: int) -> float:
    """A single Karger trial finds a fixed min cut with probability >= 2 / (n (n-1))."""
    return 2.0 / (n * (n - 1)) if n >= 2 else 1.0


def trials_for_failure_probability(n: int, delta: float) -> int:
    p = success_probability_lower_bound(n)
    return math.ceil(math.log(1 / delta) / p)


def exact_min_cut_bruteforce(n: int, edges) -> int:
    """Reference answer by enumerating all vertex bipartitions (n <= 16)."""
    if n > 16:
        raise ValueError("brute force limited to n <= 16")
    best = math.inf
    for mask in range(1, 2 ** (n - 1)):          # vertex n-1 always on the 'other' side
        c = sum(1 for u, v in edges if ((mask >> u) & 1) != ((mask >> v) & 1))
        best = min(best, c)
    return 0 if n < 2 else int(best)


def random_connected_graph(n: int, extra_edges: int, seed=None):
    """Random spanning tree plus `extra_edges` more random edges (multigraph allowed)."""
    rng = random.Random(seed)
    edges = [(i, rng.randrange(i)) for i in range(1, n)]
    for _ in range(extra_edges):
        u, v = rng.sample(range(n), 2)
        edges.append((u, v))
    return edges


def two_cliques_graph(k: int, bridges: int = 2):
    """Two K_k cliques joined by `bridges` edges: min cut = bridges (nice demo graph)."""
    e = list(itertools.combinations(range(k), 2)) + list(itertools.combinations(range(k, 2 * k), 2))
    e += [(i, k + i) for i in range(bridges)]
    return 2 * k, e
