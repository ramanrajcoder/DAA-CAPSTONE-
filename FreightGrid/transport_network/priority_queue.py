"""Hand-written binary min-heap with decrease-key (index map), used by Dijkstra, Prim and Kruskal.

Complexities (n = items in the heap):

=============  ============  =========
Operation      Time          Space
=============  ============  =========
push           O(log n)      O(1)
decrease_key   O(log n)      O(1)
pop            O(log n)      O(1)
peek           O(1)          O(1)
whole heap     -             O(n)
=============  ============  =========

Items must be hashable and unique; priorities must be mutually comparable. Equal priorities are
served in insertion order (a running sequence number breaks ties), which keeps results deterministic.
"""

from __future__ import annotations

from typing import Any, Dict, Hashable, List, Tuple


class MinHeap:
    """Binary min-heap keyed by priority, one entry per distinct item."""

    def __init__(self) -> None:
        self._entries: List[List[Any]] = []  # [priority, sequence, item]
        self._position: Dict[Hashable, int] = {}
        self._sequence = 0

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, item: Hashable) -> bool:
        return item in self._position

    def priority_of(self, item: Hashable) -> Any:
        """Current priority of ``item`` (KeyError if absent)."""
        return self._entries[self._position[item]][0]

    def push(self, item: Hashable, priority: Any) -> bool:
        """Insert ``item``, or lower its priority if it is already present with a larger one.

        Returns True when the heap changed, False when the item exists with a priority that is
        already as small (nothing to do). O(log n).
        """
        if item in self._position:
            if priority < self.priority_of(item):
                self.decrease_key(item, priority)
                return True
            return False
        self._entries.append([priority, self._sequence, item])
        self._sequence += 1
        self._position[item] = len(self._entries) - 1
        self._sift_up(len(self._entries) - 1)
        return True

    def decrease_key(self, item: Hashable, new_priority: Any) -> None:
        """Lower the priority of an item already in the heap. O(log n)."""
        if item not in self._position:
            raise KeyError(f"{item!r} is not in the heap")
        index = self._position[item]
        if new_priority > self._entries[index][0]:
            raise ValueError("decrease_key cannot increase a priority")
        self._entries[index][0] = new_priority
        self._sift_up(index)

    def peek(self) -> Tuple[Hashable, Any]:
        """(item, priority) with the smallest priority without removing it. O(1)."""
        if not self._entries:
            raise IndexError("peek from an empty heap")
        priority, _, item = self._entries[0]
        return item, priority

    def pop(self) -> Tuple[Hashable, Any]:
        """Remove and return (item, priority) with the smallest priority. O(log n)."""
        if not self._entries:
            raise IndexError("pop from an empty heap")
        priority, _, item = self._entries[0]
        last = self._entries.pop()
        del self._position[item]
        if self._entries:
            self._entries[0] = last
            self._position[last[2]] = 0
            self._sift_down(0)
        return item, priority

    # ------------------------------------------------------------------ internals
    def _less(self, i: int, j: int) -> bool:
        a, b = self._entries[i], self._entries[j]
        return (a[0], a[1]) < (b[0], b[1])

    def _swap(self, i: int, j: int) -> None:
        self._entries[i], self._entries[j] = self._entries[j], self._entries[i]
        self._position[self._entries[i][2]] = i
        self._position[self._entries[j][2]] = j

    def _sift_up(self, index: int) -> None:
        while index > 0:
            parent = (index - 1) // 2
            if self._less(index, parent):
                self._swap(index, parent)
                index = parent
            else:
                return

    def _sift_down(self, index: int) -> None:
        size = len(self._entries)
        while True:
            smallest = index
            for child in (2 * index + 1, 2 * index + 2):
                if child < size and self._less(child, smallest):
                    smallest = child
            if smallest == index:
                return
            self._swap(index, smallest)
            index = smallest
