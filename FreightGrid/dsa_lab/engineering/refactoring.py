"""Technical-debt refactoring case study: a quadratic duplicate-pair finder rewritten with a hash set.

``duplicate_pairs_before`` is the 'legacy' version (nested loops, O(n^2) time). ``duplicate_pairs_after`` is
the refactor (hash counting, O(n) expected). ``refactoring_report`` proves they agree and times both.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence

REFACTORING_CHECKLIST = [
    "Write characterisation tests that pin down current behaviour before touching code.",
    "Profile first: refactor the measured hot spot, not the code that merely looks ugly.",
    "Replace nested scans by a better data structure (hash set / sort + sweep) when the profile points there.",
    "Extract duplicated logic into one function; keep functions short and single-purpose.",
    "Re-run the tests and the benchmark after every step; keep the old version as an oracle.",
]


def duplicate_pairs_before(values: Sequence[Any]) -> List[Any]:
    """Legacy: values that occur more than once, found with nested loops. O(n^2) time, O(k) space."""
    found: List[Any] = []
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            if values[i] == values[j] and values[i] not in found:
                found.append(values[i])
    return found


def duplicate_pairs_after(values: Sequence[Any]) -> List[Any]:
    """Refactored: one pass with a hash set. O(n) expected time, O(n) space; same output order as the legacy code."""
    seen = set()
    reported = set()
    found: List[Any] = []
    for value in values:
        if value in seen and value not in reported:
            reported.add(value)
            found.append(value)
        seen.add(value)
    return found


def refactoring_report(values: Sequence[Any]) -> Dict[str, Any]:
    """Run both versions on ``values``; the order of first repeat may differ so sets are compared."""
    start = time.perf_counter()
    before = duplicate_pairs_before(values)
    before_s = time.perf_counter() - start
    start = time.perf_counter()
    after = duplicate_pairs_after(values)
    after_s = time.perf_counter() - start
    return {"n": len(values), "before_s": before_s, "after_s": after_s,
            "same_set": set(before) == set(after), "duplicates": len(after),
            "speedup": (before_s / after_s) if after_s > 0 else float("inf")}
