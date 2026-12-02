"""Growth of functions and asymptotic notation helpers."""
from __future__ import annotations
import math

MODELS = {
    "O(1)": lambda n: 1.0,
    "O(log n)": lambda n: math.log2(n) if n > 1 else 1.0,
    "O(n)": lambda n: float(n),
    "O(n log n)": lambda n: n * math.log2(n) if n > 1 else 1.0,
    "O(n^2)": lambda n: float(n) ** 2,
    "O(n^3)": lambda n: float(n) ** 3,
    "O(2^n)": lambda n: 2.0 ** n if n < 1000 else float("inf"),
    "O(n!)": lambda n: float(math.factorial(n)) if n < 170 else float("inf"),
}


def growth_table(ns, names=None) -> dict[str, list[float]]:
    names = names or list(MODELS)
    return {name: [MODELS[name](n) for n in ns] for name in names}


def ops_to_time(ops: float, ops_per_second: float = 1e9) -> str:
    """Human-readable duration for an abstract operation count at a nominal 1e9 simple ops/second."""
    if math.isinf(ops):
        return "astronomical"
    s = ops / ops_per_second
    for unit, size in (("years", 3.15e7), ("days", 86400), ("hours", 3600), ("min", 60), ("s", 1),
                       ("ms", 1e-3), ("µs", 1e-6), ("ns", 1e-9)):
        if s >= size:
            return f"{s / size:,.3g} {unit}"
    return "<1 ns"


def check_big_o(f, g, c: float, n0: int, n_max: int = 10_000) -> bool:
    """Empirical check of f(n) <= c*g(n) for n0 <= n <= n_max (evidence, not a proof)."""
    return all(f(n) <= c * g(n) for n in range(n0, n_max + 1))


def check_big_omega(f, g, c: float, n0: int, n_max: int = 10_000) -> bool:
    return all(f(n) >= c * g(n) for n in range(n0, n_max + 1))


def check_big_theta(f, g, c1: float, c2: float, n0: int, n_max: int = 10_000) -> bool:
    return check_big_omega(f, g, c1, n0, n_max) and check_big_o(f, g, c2, n0, n_max)


NOTATIONS = {
    "Big-O": "f(n) = O(g(n)) : there exist c>0, n0 such that f(n) <= c*g(n) for all n >= n0 (asymptotic UPPER bound).",
    "Big-Omega": "f(n) = Ω(g(n)) : there exist c>0, n0 such that f(n) >= c*g(n) for all n >= n0 (asymptotic LOWER bound).",
    "Big-Theta": "f(n) = Θ(g(n)) : f is both O(g) and Ω(g) (TIGHT bound).",
    "Little-o": "f(n) = o(g(n)) : f grows strictly slower than g (limit f/g = 0).",
    "Little-omega": "f(n) = ω(g(n)) : f grows strictly faster than g (limit f/g = ∞).",
}
