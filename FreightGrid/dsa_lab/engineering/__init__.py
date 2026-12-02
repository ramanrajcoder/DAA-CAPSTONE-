"""Algorithm engineering: profiling, technical-debt refactoring, competitive-programming heuristics."""
from .profiling import profile_callable, compare_implementations
from .refactoring import (
    duplicate_pairs_before, duplicate_pairs_after, refactoring_report, REFACTORING_CHECKLIST,
)
from .heuristics import (
    PrefixSums, SparseTable, two_sum_sorted, max_subarray_sum, min_capacity_binary_search_on_answer,
    subset_sums_bitmask, fast_read_ints, HEURISTIC_CATALOGUE,
)

__all__ = [
    "profile_callable", "compare_implementations", "duplicate_pairs_before", "duplicate_pairs_after",
    "refactoring_report", "REFACTORING_CHECKLIST", "PrefixSums", "SparseTable", "two_sum_sorted",
    "max_subarray_sum", "min_capacity_binary_search_on_answer", "subset_sums_bitmask", "fast_read_ints",
    "HEURISTIC_CATALOGUE",
]
