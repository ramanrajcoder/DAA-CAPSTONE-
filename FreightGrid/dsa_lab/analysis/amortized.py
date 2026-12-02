"""Dynamic array with exact work accounting and the three amortized-analysis methods.

'Work' = number of elementary element writes (1 per insertion + 1 per element copied during a resize).
"""
from __future__ import annotations
import math


class DynamicArray:
    def __init__(self, initial_capacity: int = 1, growth_factor: float = 2.0, additive: int | None = None,
                 shrink: bool = False):
        if initial_capacity < 1:
            raise ValueError("initial_capacity must be >= 1")
        if additive is None and growth_factor <= 1:
            raise ValueError("growth_factor must be > 1")
        self._data = [None] * initial_capacity
        self._n = 0
        self.growth_factor, self.additive, self.shrink = growth_factor, additive, shrink
        self.work_log: list[int] = []        # work per operation (append / pop)
        self.resizes: list[tuple[int, int, int]] = []  # (operation index, old capacity, new capacity)

    def __len__(self):
        return self._n

    @property
    def capacity(self):
        return len(self._data)

    def __getitem__(self, i):
        if not -self._n <= i < self._n:
            raise IndexError(i)
        return self._data[i % self._n]

    def to_list(self):
        return self._data[: self._n]

    def _resize(self, new_cap):
        self.resizes.append((len(self.work_log), self.capacity, new_cap))
        new = [None] * new_cap
        new[: self._n] = self._data[: self._n]
        self._data = new
        return self._n  # copies performed

    def append(self, x):
        work = 1
        if self._n == self.capacity:
            new_cap = self.capacity + self.additive if self.additive else max(self.capacity + 1, math.ceil(self.capacity * self.growth_factor))
            work += self._resize(new_cap)
        self._data[self._n] = x
        self._n += 1
        self.work_log.append(work)

    def pop(self):
        if self._n == 0:
            raise IndexError("pop from empty array")
        work = 1
        self._n -= 1
        x, self._data[self._n] = self._data[self._n], None
        if self.shrink and self.capacity > 1 and self._n <= self.capacity // 4:
            work += self._resize(max(1, self.capacity // 2))
        self.work_log.append(work)
        return x


def aggregate_analysis(n: int, growth_factor: float = 2.0, additive: int | None = None) -> dict:
    """Aggregate method: total work of n appends divided by n."""
    a = DynamicArray(growth_factor=growth_factor, additive=additive)
    for i in range(n):
        a.append(i)
    total = sum(a.work_log)
    return dict(n=n, total_work=total, amortized_per_op=total / n if n else 0.0, work_log=a.work_log,
                resizes=a.resizes, max_single_op=max(a.work_log, default=0))


def accounting_method(n: int, charge: int = 3) -> dict:
    """Charge each append `charge` credits. Pay the real work from the charge, bank the remainder.
    Valid iff the bank never goes negative. For doubling, charge = 3 suffices:
    1 pays for the insertion, 1 pays to copy the new element at the next resize, 1 pays to copy an old one."""
    a = DynamicArray()
    bank, banks, ok = 0, [], True
    for i in range(n):
        a.append(i)
        bank += charge - a.work_log[-1]
        banks.append(bank)
        ok &= bank >= 0
    return dict(charge=charge, bank_history=banks, always_nonnegative=ok, min_bank=min(banks, default=0))


def potential_method(n: int) -> dict:
    """Potential Φ = 2·size - capacity (doubling). Amortized work = actual + Φ_after - Φ_before."""
    a = DynamicArray()
    phi_prev = 2 * len(a) - a.capacity
    rows, amort = [], []
    for i in range(n):
        a.append(i)
        phi = 2 * len(a) - a.capacity
        am = a.work_log[-1] + phi - phi_prev
        rows.append(dict(op=i + 1, actual=a.work_log[-1], phi_before=phi_prev, phi_after=phi, amortized=am))
        amort.append(am)
        phi_prev = phi
    return dict(rows=rows, amortized=amort, max_amortized=max(amort, default=0),
                phi_final_ge_initial=(phi_prev >= (2 * 0 - 1)))


def compare_growth_strategies(n: int) -> dict:
    """Total work for n appends: doubling vs +10 additive growth (the latter is Θ(n²))."""
    d = aggregate_analysis(n)
    add = aggregate_analysis(n, additive=10)
    return dict(n=n, doubling_total=d["total_work"], additive_total=add["total_work"],
                doubling_per_op=d["amortized_per_op"], additive_per_op=add["amortized_per_op"])
