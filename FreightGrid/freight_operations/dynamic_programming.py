"""Dynamic programming demonstrations: Matrix Chain Multiplication and Longest Common Subsequence.

The Knapsack algorithms live in ``knapsack.py``. Matrix Chain Multiplication and LCS are standalone
DSA demonstrations and are intentionally NOT wired into freight operations.

=================================  ==================  =================
Algorithm                          Time                Space
=================================  ==================  =================
Matrix Chain Multiplication        O(n^3)              O(n^2)
Longest Common Subsequence         O(m * n)            O(m * n)
=================================  ==================  =================
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Sequence


# --------------------------- Matrix Chain Multiplication ---------------------
@dataclass
class MatrixChainResult:
    minimum_multiplications: int
    parenthesization: str
    cost_table: List[List[int]]
    split_table: List[List[int]]


def matrix_chain_order(dimensions: Sequence[int]) -> MatrixChainResult:
    """Minimum scalar multiplications to multiply a chain of matrices.

    Matrix ``A_i`` has shape ``dimensions[i-1] x dimensions[i]``, so a chain of
    n matrices needs n + 1 dimensions. O(n^3) time, O(n^2) space.
    """
    if len(dimensions) < 2:
        raise ValueError("need at least two dimensions (one matrix)")
    if any(int(d) != d or d <= 0 for d in dimensions):
        raise ValueError("every dimension must be a positive integer")
    n = len(dimensions) - 1
    cost = [[0] * (n + 1) for _ in range(n + 1)]
    split = [[0] * (n + 1) for _ in range(n + 1)]
    for chain_length in range(2, n + 1):
        for i in range(1, n - chain_length + 2):
            j = i + chain_length - 1
            cost[i][j] = float("inf")  # type: ignore[assignment]
            for k in range(i, j):
                total = cost[i][k] + cost[k + 1][j] + dimensions[i - 1] * dimensions[k] * dimensions[j]
                if total < cost[i][j]:
                    cost[i][j] = total
                    split[i][j] = k

    def render(i: int, j: int) -> str:
        if i == j:
            return f"A{i}"
        return f"({render(i, split[i][j])} x {render(split[i][j] + 1, j)})"

    return MatrixChainResult(int(cost[1][n]), render(1, n), cost, split)


# ------------------------- Longest Common Subsequence ------------------------
@dataclass
class LcsResult:
    length: int
    subsequence: Any  # str when both inputs are str, otherwise list
    table: List[List[int]]


def longest_common_subsequence(first: Sequence[Any], second: Sequence[Any]) -> LcsResult:
    """Classic LCS. O(m * n) time and space.

    ``table[i][j]`` is the LCS length of ``first[:i]`` and ``second[:j]``.
    Works for strings or lists (e.g. lists of city names).
    """
    m, n = len(first), len(second)
    table = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if first[i - 1] == second[j - 1]:
                table[i][j] = table[i - 1][j - 1] + 1
            else:
                table[i][j] = max(table[i - 1][j], table[i][j - 1])
    picked: List[Any] = []
    i, j = m, n
    while i > 0 and j > 0:
        if first[i - 1] == second[j - 1]:
            picked.append(first[i - 1])
            i -= 1
            j -= 1
        elif table[i - 1][j] >= table[i][j - 1]:
            i -= 1
        else:
            j -= 1
    picked.reverse()
    subsequence: Any = "".join(picked) if isinstance(first, str) and isinstance(second, str) else picked
    return LcsResult(table[m][n], subsequence, table)
