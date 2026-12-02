"""Small hand-written building blocks shared by every module (no built-in sort / heapq).

* ``merge_sort`` - stable, O(n log n) time, O(n) extra space.
* ``MinHeap``    - binary min-heap of comparable items, O(log n) push/pop, O(n) heapify.
They exist so algorithm cores never fall back on ``sorted()`` or ``heapq``.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, List, Optional, Sequence


def merge_sort(items: Iterable[Any], key: Optional[Callable[[Any], Any]] = None, reverse: bool = False) -> List[Any]:
    """Stable merge sort returning a new list (same contract as ``sorted``)."""
    data = list(items)
    if len(data) < 2:
        return data
    keyed = [(key(x) if key else x, x) for x in data]

    def before(a: Any, b: Any) -> bool:  # True when a must come strictly before b
        return a > b if reverse else a < b

    def sort(part: List[Any]) -> List[Any]:
        if len(part) < 2:
            return part
        middle = len(part) // 2
        left, right = sort(part[:middle]), sort(part[middle:])
        merged: List[Any] = []
        i = j = 0
        while i < len(left) and j < len(right):
            if before(right[j][0], left[i][0]):  # take right only if strictly earlier -> stable
                merged.append(right[j])
                j += 1
            else:
                merged.append(left[i])
                i += 1
        merged.extend(left[i:])
        merged.extend(right[j:])
        return merged

    return [pair[1] for pair in sort(keyed)]


class MinHeap:
    """Binary min-heap; items are compared with ``<`` (use tuples for priorities)."""

    def __init__(self, items: Optional[Sequence[Any]] = None) -> None:
        self._data: List[Any] = list(items or [])
        for index in range(len(self._data) // 2 - 1, -1, -1):
            self._sift_down(index)

    def __len__(self) -> int:
        return len(self._data)

    def __bool__(self) -> bool:
        return bool(self._data)

    def push(self, item: Any) -> None:
        self._data.append(item)
        self._sift_up(len(self._data) - 1)

    def pop(self) -> Any:
        if not self._data:
            raise IndexError("pop from empty heap")
        top = self._data[0]
        last = self._data.pop()
        if self._data:
            self._data[0] = last
            self._sift_down(0)
        return top

    def peek(self) -> Any:
        if not self._data:
            raise IndexError("peek at empty heap")
        return self._data[0]

    def _sift_up(self, index: int) -> None:
        data = self._data
        while index > 0:
            parent = (index - 1) // 2
            if data[index] < data[parent]:
                data[index], data[parent] = data[parent], data[index]
                index = parent
            else:
                break

    def _sift_down(self, index: int) -> None:
        data, size = self._data, len(self._data)
        while True:
            smallest, left, right = index, 2 * index + 1, 2 * index + 2
            if left < size and data[left] < data[smallest]:
                smallest = left
            if right < size and data[right] < data[smallest]:
                smallest = right
            if smallest == index:
                return
            data[index], data[smallest] = data[smallest], data[index]
            index = smallest
