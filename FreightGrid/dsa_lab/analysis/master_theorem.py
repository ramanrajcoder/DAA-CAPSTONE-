"""Master theorem, recursion trees and the substitution method for T(n) = a T(n/b) + f(n)."""
from __future__ import annotations
import math
from dataclasses import dataclass


@dataclass
class MasterResult:
    case: str
    theta: str
    critical_exponent: float
    explanation: str


def solve_master(a: float, b: float, c: float, k: float = 0) -> MasterResult:
    """T(n) = a*T(n/b) + Θ(n^c * log^k n), a >= 1, b > 1.

    Compare c with the critical exponent log_b(a):
      c < log_b a  -> Case 1: Θ(n^{log_b a})
      c = log_b a  -> Case 2: Θ(n^c log^{k+1} n)   (k > -1;  k = -1 -> Θ(n^c log log n);  k < -1 -> Θ(n^c))
      c > log_b a  -> Case 3: Θ(n^c log^k n)       (regularity condition assumed to hold for polynomial f)
    """
    if a < 1 or b <= 1:
        raise ValueError("require a >= 1 and b > 1")
    crit = math.log(a, b)

    def fmt(c_, k_):
        parts = []
        if c_:
            parts.append("n" if math.isclose(c_, 1) else f"n^{c_:g}")
        if k_:
            parts.append("log n" if math.isclose(k_, 1) else f"log^{k_:g} n")
        return " ".join(parts) or "1"

    if math.isclose(c, crit, abs_tol=1e-9):
        if k > -1:
            return MasterResult("Case 2", f"Θ({fmt(c, k + 1)})", crit,
                                f"f(n) matches n^log_b(a) = n^{crit:g}; every level does about the same work, so multiply by one extra log factor.")
        if math.isclose(k, -1):
            return MasterResult("Case 2 (k = -1)", f"Θ({fmt(c, 0)} log log n)", crit, "Extended master theorem: log log n factor.")
        return MasterResult("Case 2 (k < -1)", f"Θ({fmt(c, 0)})", crit, "Extended master theorem: the leaves dominate.")
    if c < crit:
        return MasterResult("Case 1", f"Θ({fmt(crit, 0)})", crit,
                            f"f(n) = n^{c:g} is polynomially smaller than n^{crit:g}: the leaves dominate.")
    return MasterResult("Case 3", f"Θ({fmt(c, k)})", crit,
                        f"f(n) = n^{c:g} is polynomially larger than n^{crit:g}: the root dominates.")


EXAMPLES = {
    "Binary search: T(n) = T(n/2) + 1": (1, 2, 0, 0),
    "Merge sort: T(n) = 2T(n/2) + n": (2, 2, 1, 0),
    "Karatsuba: T(n) = 3T(n/2) + n": (3, 2, 1, 0),
    "Strassen: T(n) = 7T(n/2) + n^2": (7, 2, 2, 0),
    "T(n) = 4T(n/2) + n^3": (4, 2, 3, 0),
    "T(n) = 2T(n/2) + n log n": (2, 2, 1, 1),
    "Quickselect (avg): T(n) = T(n/2) + n": (1, 2, 1, 0),
    "Closest pair: T(n) = 2T(n/2) + n": (2, 2, 1, 0),
}


def recursion_tree(a: int, b: int, c: float, n: int, k: float = 0):
    """Per-level breakdown for T(n) = a T(n/b) + n^c log^k n down to size 1.
    Returns (rows, total) with rows = dicts(level, nodes, size, work_per_node, work_level)."""
    if a < 1 or b <= 1 or n < 1:
        raise ValueError("invalid parameters")
    rows, level, size, total = [], 0, float(n), 0.0
    while True:
        nodes = a ** level
        logterm = math.log2(size) ** k if k and size > 1 else (1.0 if not k else 0.0)
        wnode = size ** c * logterm if size > 1 else 1.0
        rows.append(dict(level=level, nodes=nodes, size=size, work_per_node=wnode, work_level=nodes * wnode))
        total += nodes * wnode
        if size <= 1:
            break
        size /= b
        level += 1
        if level > 60:
            break
    return rows, total


def evaluate_recurrence(a: int, b: int, f, n: int, base: float = 1.0) -> float:
    """Exact T(n) for integer n using floor(n/b), with T(n<=1) = base (memoised)."""
    memo = {}

    def T(m):
        if m <= 1:
            return base
        if m not in memo:
            memo[m] = a * T(m // b) + f(m)
        return memo[m]

    return T(n)


def verify_substitution(a: int, b: int, f, guess, c: float, n0: int = 2, n_max: int = 5000):
    """Numerically test the guess T(n) <= c*guess(n) (the inductive hypothesis of the substitution
    method). Returns (holds_everywhere, first_counterexample_or_None). Evidence, not a proof."""
    for n in range(n0, n_max + 1):
        if evaluate_recurrence(a, b, f, n) > c * guess(n) + 1e-9:
            return False, n
    return True, None


SUBSTITUTION_EXAMPLE = """\
Claim: T(n) = 2T(n/2) + n  is  O(n log n).
Hypothesis: T(m) <= c·m·log2(m) for all m < n.
Step:  T(n) = 2T(n/2) + n
            <= 2·c·(n/2)·log2(n/2) + n
             = c·n·(log2 n - 1) + n
             = c·n·log2 n - c·n + n
            <= c·n·log2 n       whenever c >= 1.
Base case: choose n0 = 2 and a large enough c so T(2), T(3) <= c·n·log2 n.   ∎"""
