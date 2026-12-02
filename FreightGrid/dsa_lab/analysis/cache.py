"""Cache-aware thinking: LRU cache simulation, traversal-order experiments, blocked / cache-oblivious transpose."""
from __future__ import annotations
import time
from collections import OrderedDict
import numpy as np

MEMORY_HIERARCHY = [
    ("CPU registers", "~0.3 ns", "< 1 KB"),
    ("L1 cache", "~1 ns", "32-64 KB"),
    ("L2 cache", "~4 ns", "256 KB - 2 MB"),
    ("L3 cache", "~15 ns", "4 - 64 MB"),
    ("Main memory (DRAM)", "~80 ns", "GBs"),
    ("SSD", "~100 µs", "100s of GB"),
    ("Hard disk", "~5 ms", "TBs"),
]


def simulate_lru_cache(addresses, cache_lines: int = 64, line_size: int = 64) -> dict:
    """Fully-associative LRU cache. `addresses` are byte addresses. Returns hit/miss statistics."""
    if cache_lines < 1 or line_size < 1:
        raise ValueError("cache_lines and line_size must be >= 1")
    cache, hits, misses = OrderedDict(), 0, 0
    for a in addresses:
        line = a // line_size
        if line in cache:
            hits += 1
            cache.move_to_end(line)
        else:
            misses += 1
            cache[line] = True
            if len(cache) > cache_lines:
                cache.popitem(last=False)
    total = hits + misses
    return dict(hits=hits, misses=misses, hit_rate=hits / total if total else 0.0)


def matrix_addresses(n: int, order: str = "row", elem_size: int = 8):
    """Byte addresses touched when summing an n x n row-major matrix in 'row' or 'col' order."""
    if order == "row":
        return (r * n * elem_size + c * elem_size for r in range(n) for c in range(n))
    if order == "col":
        return (r * n * elem_size + c * elem_size for c in range(n) for r in range(n))
    raise ValueError("order must be 'row' or 'col'")


def blocked_addresses(n: int, block: int, elem_size: int = 8):
    for br in range(0, n, block):
        for bc in range(0, n, block):
            for r in range(br, min(br + block, n)):
                for c in range(bc, min(bc + block, n)):
                    yield r * n * elem_size + c * elem_size


def traversal_timing(n: int = 2000, repeats: int = 3, seed: int | None = 0) -> dict:
    """Measure summing a C-ordered array by rows vs by columns (real timings, perf_counter)."""
    a = np.random.default_rng(seed).random((n, n))
    def run(fn):
        best = float("inf")
        for _ in range(repeats):
            t = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t)
        return best
    row = run(lambda: sum(a[i, :].sum() for i in range(n)))
    col = run(lambda: sum(a[:, j].sum() for j in range(n)))
    return dict(n=n, row_major_s=row, column_major_s=col, ratio=col / row if row else float("inf"))


def transpose_naive(a: np.ndarray) -> np.ndarray:
    n, m = a.shape
    out = np.empty((m, n), dtype=a.dtype)
    for i in range(n):
        for j in range(m):
            out[j, i] = a[i, j]
    return out


def transpose_blocked(a: np.ndarray, block: int = 32) -> np.ndarray:
    """Cache-AWARE: tile size is tuned to the cache."""
    n, m = a.shape
    out = np.empty((m, n), dtype=a.dtype)
    for i in range(0, n, block):
        for j in range(0, m, block):
            out[j:j + block, i:i + block] = a[i:i + block, j:j + block].T
    return out


def transpose_oblivious(a: np.ndarray, base: int = 16) -> np.ndarray:
    """Cache-OBLIVIOUS: recursively halve the larger dimension; needs no knowledge of the cache size."""
    n, m = a.shape
    out = np.empty((m, n), dtype=a.dtype)

    def rec(r0, r1, c0, c1):
        dr, dc = r1 - r0, c1 - c0
        if dr <= base and dc <= base:
            out[c0:c1, r0:r1] = a[r0:r1, c0:c1].T
        elif dr >= dc:
            mid = (r0 + r1) // 2
            rec(r0, mid, c0, c1); rec(mid, r1, c0, c1)
        else:
            mid = (c0 + c1) // 2
            rec(r0, r1, c0, mid); rec(r0, r1, mid, c1)

    if n and m:
        rec(0, n, 0, m)
    return out
