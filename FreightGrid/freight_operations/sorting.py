"""Hand-written sorting algorithms (no ``sorted`` / ``list.sort`` inside).

Every algorithm has the signature ``algo(items, key=None, reverse=False)``
and returns a NEW list; the input is never modified.

=============  ==========  ==========  ==========  =========  ======
Algorithm      Best        Average     Worst       Space      Stable
=============  ==========  ==========  ==========  =========  ======
Merge Sort     O(n log n)  O(n log n)  O(n log n)  O(n)       yes
Quick Sort     O(n log n)  O(n log n)  O(n^2)*     O(log n)†  no
Heap Sort      O(n log n)  O(n log n)  O(n log n)  O(1)‡      no
Counting Sort  O(n + k)    O(n + k)    O(n + k)    O(n + k)   yes
Radix Sort     O(d(n+b))   O(d(n+b))   O(d(n+b))   O(n + b)   yes
=============  ==========  ==========  ==========  =========  ======

* median-of-three + three-way partitioning make the worst case unlikely.
† plus O(n) for the (key, item) pair list built by every algorithm here.
‡ in-place heap over that pair list.
k = key range (max - min + 1), d = number of base-b digits, b = 256.

``reverse=True`` simply reverses the ascending result, so for equal keys the
original relative order is reversed as well (stability applies to ascending).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from shared.schemas import parse_date

KeyFunc = Callable[[Any], Any]
Pair = Tuple[Any, Any]  # (key, original item)

MAX_COUNTING_RANGE = 1_000_000


def _identity(value: Any) -> Any:
    return value


def _to_pairs(items: Sequence[Any], key: Optional[KeyFunc]) -> List[Pair]:
    extract = key or _identity
    return [(extract(item), item) for item in items]


def _finish(pairs: List[Pair], reverse: bool) -> List[Any]:
    result = [item for _, item in pairs]
    if reverse:
        result.reverse()
    return result


# ------------------------------- Merge Sort --------------------------------
def _merge_sort_pairs(pairs: List[Pair]) -> List[Pair]:
    if len(pairs) <= 1:
        return pairs
    middle = len(pairs) // 2
    left = _merge_sort_pairs(pairs[:middle])
    right = _merge_sort_pairs(pairs[middle:])
    merged: List[Pair] = []
    i = j = 0
    while i < len(left) and j < len(right):
        # strict '<' on the right element keeps equal keys in original order
        if right[j][0] < left[i][0]:
            merged.append(right[j])
            j += 1
        else:
            merged.append(left[i])
            i += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


def merge_sort(items: Sequence[Any], key: Optional[KeyFunc] = None, reverse: bool = False) -> List[Any]:
    """Stable top-down Merge Sort. O(n log n) time, O(n) extra space."""
    return _finish(_merge_sort_pairs(_to_pairs(items, key)), reverse)


# ------------------------------- Quick Sort --------------------------------
def quick_sort(items: Sequence[Any], key: Optional[KeyFunc] = None, reverse: bool = False) -> List[Any]:
    """Iterative Quick Sort with median-of-three pivot and 3-way partitioning.

    Average O(n log n); worst O(n^2) (rare with this pivot rule); not stable.
    The 3-way (Dutch national flag) partition keeps many-duplicates inputs
    such as priority 1-5 fast.
    """
    pairs = _to_pairs(items, key)
    stack: List[Tuple[int, int]] = [(0, len(pairs) - 1)]
    while stack:
        low, high = stack.pop()
        if low >= high:
            continue
        mid = (low + high) // 2
        first, middle, last = pairs[low][0], pairs[mid][0], pairs[high][0]
        # median of three keys
        if first < middle:
            pivot = middle if middle < last else (last if first < last else first)
        else:
            pivot = first if first < last else (last if middle < last else middle)
        lt, i, gt = low, low, high
        while i <= gt:
            current = pairs[i][0]
            if current < pivot:
                pairs[lt], pairs[i] = pairs[i], pairs[lt]
                lt += 1
                i += 1
            elif pivot < current:
                pairs[i], pairs[gt] = pairs[gt], pairs[i]
                gt -= 1
            else:
                i += 1
        stack.append((low, lt - 1))
        stack.append((gt + 1, high))
    return _finish(pairs, reverse)


# -------------------------------- Heap Sort --------------------------------
def _sift_down(pairs: List[Pair], root: int, end: int) -> None:
    while True:
        child = 2 * root + 1
        if child >= end:
            return
        if child + 1 < end and pairs[child][0] < pairs[child + 1][0]:
            child += 1
        if pairs[root][0] < pairs[child][0]:
            pairs[root], pairs[child] = pairs[child], pairs[root]
            root = child
        else:
            return


def heap_sort(items: Sequence[Any], key: Optional[KeyFunc] = None, reverse: bool = False) -> List[Any]:
    """In-place max-heap Heap Sort. O(n log n) always; not stable."""
    pairs = _to_pairs(items, key)
    size = len(pairs)
    for start in range(size // 2 - 1, -1, -1):  # build max-heap in O(n)
        _sift_down(pairs, start, size)
    for end in range(size - 1, 0, -1):
        pairs[0], pairs[end] = pairs[end], pairs[0]
        _sift_down(pairs, 0, end)
    return _finish(pairs, reverse)


# ------------------------------ Counting Sort ------------------------------
def _require_int_keys(pairs: List[Pair], algorithm: str) -> None:
    for key_value, _ in pairs:
        if isinstance(key_value, bool) or not isinstance(key_value, int):
            raise TypeError(
                f"{algorithm} needs integer keys, got {type(key_value).__name__} ({key_value!r})"
            )


def counting_sort(
    items: Sequence[Any],
    key: Optional[KeyFunc] = None,
    reverse: bool = False,
    max_range: int = MAX_COUNTING_RANGE,
) -> List[Any]:
    """Stable Counting Sort for integer keys.

    O(n + k) time and space where k = max_key - min_key + 1. Raises
    ``ValueError`` when k exceeds ``max_range`` because the count array would
    be enormous - the classic limitation of Counting Sort.
    """
    pairs = _to_pairs(items, key)
    if not pairs:
        return []
    _require_int_keys(pairs, "Counting Sort")
    smallest = min(k for k, _ in pairs)
    largest = max(k for k, _ in pairs)
    key_range = largest - smallest + 1
    if key_range > max_range:
        raise ValueError(
            f"Counting Sort key range is {key_range:,} which exceeds the limit of "
            f"{max_range:,}; use Radix Sort or a comparison sort for this field."
        )
    counts = [0] * key_range
    for k, _ in pairs:
        counts[k - smallest] += 1
    for index in range(1, key_range):  # prefix sums -> final positions
        counts[index] += counts[index - 1]
    output: List[Optional[Pair]] = [None] * len(pairs)
    for pair in reversed(pairs):  # walk backwards to stay stable
        counts[pair[0] - smallest] -= 1
        output[counts[pair[0] - smallest]] = pair
    return _finish([p for p in output if p is not None], reverse)


# -------------------------------- Radix Sort --------------------------------
def radix_sort(items: Sequence[Any], key: Optional[KeyFunc] = None, reverse: bool = False) -> List[Any]:
    """LSD Radix Sort (base 256, one byte per pass) for integer keys.

    Each pass is a stable counting sort on one byte. O(d * (n + 256)) with
    d = number of bytes in the largest (key - min_key). Negative keys are
    handled by shifting with the minimum.
    """
    pairs = _to_pairs(items, key)
    if not pairs:
        return []
    _require_int_keys(pairs, "Radix Sort")
    smallest = min(k for k, _ in pairs)
    shifted: List[Tuple[int, Pair]] = [(k - smallest, (k, item)) for k, item in pairs]
    largest = max(s for s, _ in shifted)
    shift = 0
    while True:
        counts = [0] * 257
        for value, _ in shifted:
            counts[((value >> shift) & 255) + 1] += 1
        for digit in range(256):
            counts[digit + 1] += counts[digit]
        output: List[Optional[Tuple[int, Pair]]] = [None] * len(shifted)
        for entry in shifted:
            digit = (entry[0] >> shift) & 255
            output[counts[digit]] = entry
            counts[digit] += 1
        shifted = [e for e in output if e is not None]
        shift += 8
        if (largest >> shift) == 0:
            break
    return _finish([pair for _, pair in shifted], reverse)


# ------------------------------ Algorithm registry --------------------------
SORT_ALGORITHMS: Dict[str, Callable[..., List[Any]]] = {
    "Merge Sort": merge_sort,
    "Quick Sort": quick_sort,
    "Heap Sort": heap_sort,
    "Counting Sort": counting_sort,
    "Radix Sort": radix_sort,
}

ALGORITHM_COMPLEXITY: List[Dict[str, str]] = [
    {"algorithm": "Merge Sort", "best": "O(n log n)", "average": "O(n log n)", "worst": "O(n log n)", "space": "O(n)", "stable": "Yes"},
    {"algorithm": "Quick Sort", "best": "O(n log n)", "average": "O(n log n)", "worst": "O(n²)", "space": "O(log n) stack", "stable": "No"},
    {"algorithm": "Heap Sort", "best": "O(n log n)", "average": "O(n log n)", "worst": "O(n log n)", "space": "O(1) extra", "stable": "No"},
    {"algorithm": "Counting Sort", "best": "O(n + k)", "average": "O(n + k)", "worst": "O(n + k)", "space": "O(n + k)", "stable": "Yes"},
    {"algorithm": "Radix Sort", "best": "O(d(n + b))", "average": "O(d(n + b))", "worst": "O(d(n + b))", "space": "O(n + b)", "stable": "Yes"},
]


def normalise_algorithm_name(name: str) -> str:
    """Accept 'merge', 'merge_sort', 'Merge Sort', 'MERGE-SORT' ..."""
    cleaned = str(name).strip().lower().replace("-", " ").replace("_", " ")
    if not cleaned.endswith("sort"):
        cleaned += " sort"
    for official in SORT_ALGORITHMS:
        if official.lower() == cleaned:
            return official
    raise ValueError(f"unknown sorting algorithm {name!r}; choose from {list(SORT_ALGORITHMS)}")


# --------------------------------- Field keys -------------------------------
SORTABLE_FIELDS = (
    "shipment_id",
    "weight",
    "volume",
    "priority",
    "booking_date",
    "expected_delivery_date",
    "origin",
    "destination",
    "company_name",
    "status",
)
_NUMERIC_FIELDS = {"weight", "volume"}
_DATE_FIELDS = {"booking_date", "expected_delivery_date"}
TEXT_KEY_BYTES = 32


def encode_text(text: str, width: int = TEXT_KEY_BYTES) -> int:
    """Map text to an integer preserving lexicographic order.

    Uses the first ``width`` UTF-8 bytes padded with zero bytes, so integer
    comparison equals string comparison for strings that differ inside the
    first ``width`` bytes (longer strings tie beyond that).
    """
    return int.from_bytes(text.encode("utf-8")[:width].ljust(width, b"\x00"), "big")


def comparison_key(field: str) -> KeyFunc:
    """Natural key (float / int / date ordinal / str) for comparison sorts."""
    if field not in SORTABLE_FIELDS:
        raise ValueError(f"cannot sort by {field!r}; choose from {list(SORTABLE_FIELDS)}")
    if field in _NUMERIC_FIELDS:
        return lambda record: float(record[field])
    if field == "priority":
        return lambda record: int(record[field])
    if field in _DATE_FIELDS:
        return lambda record: parse_date(record[field]).toordinal()
    return lambda record: str(record[field])


def integer_key(field: str) -> KeyFunc:
    """Integer key for Counting / Radix Sort.

    weight and volume are scaled by 100 (two decimals); dates become ordinal
    day numbers; text fields use :func:`encode_text` (huge range, so Counting
    Sort will refuse them while Radix Sort handles them).
    """
    if field not in SORTABLE_FIELDS:
        raise ValueError(f"cannot sort by {field!r}; choose from {list(SORTABLE_FIELDS)}")
    if field in _NUMERIC_FIELDS:
        return lambda record: int(round(float(record[field]) * 100))
    if field == "priority":
        return lambda record: int(record[field])
    if field in _DATE_FIELDS:
        return lambda record: parse_date(record[field]).toordinal()
    return lambda record: encode_text(str(record[field]))


def sort_records(
    records: Sequence[Any], algorithm: str, field: str, reverse: bool = False
) -> List[Any]:
    """Sort shipment-like dicts by ``field`` with the named algorithm."""
    official = normalise_algorithm_name(algorithm)
    needs_integers = official in ("Counting Sort", "Radix Sort")
    key = integer_key(field) if needs_integers else comparison_key(field)
    return SORT_ALGORITHMS[official](list(records), key=key, reverse=reverse)


def is_sorted_by(items: Sequence[Any], key: Optional[KeyFunc] = None, reverse: bool = False) -> bool:
    """True if ``items`` are in (non-strict) ascending / descending order."""
    extract = key or _identity
    for left, right in zip(items, items[1:]):
        if reverse and extract(left) < extract(right):
            return False
        if not reverse and extract(right) < extract(left):
            return False
    return True


def benchmark_algorithms(
    records: Sequence[Any],
    field: str,
    algorithms: Optional[Sequence[str]] = None,
    repeats: int = 3,
    reverse: bool = False,
) -> List[Dict[str, Any]]:
    """Time each algorithm on the supplied data (real measurements only).

    Each row has the best wall-clock time over ``repeats`` runs in
    milliseconds, whether the output was correctly ordered, or the error text
    when an algorithm cannot handle the field (e.g. Counting Sort on text).
    Timings depend on the machine and the data; nothing is hard-coded.
    """
    from time import perf_counter

    rows: List[Dict[str, Any]] = []
    for name in algorithms or list(SORT_ALGORITHMS):
        official = normalise_algorithm_name(name)
        best_ms = None
        ordered = None
        error = ""
        try:
            for _ in range(max(1, repeats)):
                started = perf_counter()
                result = sort_records(records, official, field, reverse)
                elapsed = (perf_counter() - started) * 1000.0
                best_ms = elapsed if best_ms is None else min(best_ms, elapsed)
            check_key = comparison_key(field)
            ordered = is_sorted_by(result, check_key, reverse)
        except (ValueError, TypeError) as exc:
            error = str(exc)
        rows.append(
            {
                "algorithm": official,
                "time_ms": None if best_ms is None else round(best_ms, 4),
                "correctly_sorted": ordered,
                "records": len(records),
                "error": error,
            }
        )
    return rows
