"""N-Queens by backtracking with bitmask pruning."""
from __future__ import annotations
from shared.algorithms import merge_sort as sorted_manual


def solve_n_queens(n: int, max_solutions: int | None = None) -> list[tuple[int, ...]]:
    """All solutions as tuples where board[row] = column. n=0 has exactly one (empty) solution."""
    return n_queens_with_stats(n, max_solutions)[0]


def n_queens_with_stats(n: int, max_solutions: int | None = None):
    """Returns (solutions, nodes_explored). A 'node' is one queen placement attempt that survived pruning."""
    if n < 0:
        raise ValueError("n must be >= 0")
    if n == 0:
        return [()], 1
    full = (1 << n) - 1
    sols: list[tuple[int, ...]] = []
    cols = [0] * n
    nodes = 0

    def place(row, cm, d1, d2):
        nonlocal nodes
        if row == n:
            sols.append(tuple(cols))
            return max_solutions is not None and len(sols) >= max_solutions
        free = full & ~(cm | d1 | d2)
        while free:
            bit = free & -free
            free ^= bit
            nodes += 1
            cols[row] = bit.bit_length() - 1
            if place(row + 1, cm | bit, ((d1 | bit) << 1) & full, (d2 | bit) >> 1):
                return True
        return False

    place(0, 0, 0, 0)
    return sols, nodes


def count_n_queens(n: int) -> int:
    return len(solve_n_queens(n))


def is_valid_solution(board) -> bool:
    n = len(board)
    if sorted_manual(board) != list(range(n)):
        return False
    return all(abs(board[i] - board[j]) != j - i for i in range(n) for j in range(i + 1, n))


def render_board(board) -> str:
    n = len(board)
    return "\n".join(" ".join("Q" if board[r] == c else "." for c in range(n)) for r in range(n))


KNOWN_COUNTS = {0: 1, 1: 1, 2: 0, 3: 0, 4: 2, 5: 10, 6: 4, 7: 40, 8: 92, 9: 352, 10: 724, 11: 2680, 12: 14200}
