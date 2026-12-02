"""Fibonacci Heap (min-heap) - circular doubly linked lists, lazy consolidation, cascading cuts."""
from __future__ import annotations
from shared.algorithms import merge_sort as sorted_manual


class FibNode:
    """Public handle returned by insert()."""
    __slots__ = ("key", "value", "degree", "parent", "child", "left", "right", "mark")

    def __init__(self, key, value=None):
        self.key, self.value = key, value
        self.degree, self.parent, self.child, self.mark = 0, None, None, False
        self.left = self.right = self

    def __repr__(self):
        return f"FibNode({self.key!r})"


def _iter_list(head):
    if head is None:
        return
    node = head
    while True:
        nxt = node.right
        yield node
        node = nxt
        if node is head:
            break


def _splice(anchor, node):
    """Insert standalone `node` to the right of `anchor` in a circular list."""
    node.left, node.right = anchor, anchor.right
    anchor.right.left = node
    anchor.right = node


class FibonacciHeap:
    """insert / find_min / merge / decrease_key: O(1) (amortized); extract_min / delete: O(log n) amortized."""

    def __init__(self):
        self.min: FibNode | None = None
        self._size = 0

    def __len__(self):
        return self._size

    def is_empty(self):
        return self._size == 0

    def insert(self, key, value=None) -> FibNode:
        node = FibNode(key, value)
        if self.min is None:
            self.min = node
        else:
            _splice(self.min, node)
            if node.key < self.min.key:
                self.min = node
        self._size += 1
        return node

    def find_min(self):
        if self.min is None:
            raise IndexError("find_min on empty heap")
        return self.min.key

    def merge(self, other: "FibonacciHeap"):
        """Concatenate the two root lists in O(1); `other` becomes empty."""
        if other.min is not None:
            if self.min is None:
                self.min = other.min
            else:
                a, b = self.min, other.min
                a_r, b_l = a.right, b.left
                a.right, b.left = b, a
                b_l.right, a_r.left = a_r, b_l
                if b.key < a.key:
                    self.min = b
        self._size += other._size
        other.min, other._size = None, 0

    def extract_min(self):
        z = self.min
        if z is None:
            raise IndexError("extract_min on empty heap")
        roots = [r for r in _iter_list(z) if r is not z]
        if z.child is not None:
            kids = list(_iter_list(z.child))
            for c in kids:
                c.parent = None
            roots.extend(kids)
            z.child = None
        self._size -= 1
        self.min = None
        if roots:
            self._consolidate(roots)
        return z.key, z.value

    def _consolidate(self, roots):
        table: dict[int, FibNode] = {}
        for w in roots:
            x, d = w, w.degree
            while d in table:
                y = table.pop(d)
                if y.key < x.key:
                    x, y = y, x
                self._link(y, x)
                d = x.degree
            table[d] = x
        self.min = None
        for node in table.values():
            node.left = node.right = node
            node.parent = None
            if self.min is None:
                self.min = node
            else:
                _splice(self.min, node)
                if node.key < self.min.key:
                    self.min = node

    @staticmethod
    def _link(y, x):
        """Make y a child of x (both are roots of equal degree)."""
        y.parent, y.mark = x, False
        if x.child is None:
            x.child = y
            y.left = y.right = y
        else:
            _splice(x.child, y)
        x.degree += 1

    def decrease_key(self, node: FibNode, new_key):
        if new_key > node.key:
            raise ValueError("new key is greater than current key")
        node.key = new_key
        p = node.parent
        if p is not None and node.key < p.key:
            self._cut(node, p)
            self._cascading_cut(p)
        if node.key < self.min.key:
            self.min = node

    def _cut(self, x, y):
        if x.right is x:
            y.child = None
        else:
            x.left.right, x.right.left = x.right, x.left
            if y.child is x:
                y.child = x.right
        y.degree -= 1
        x.parent, x.mark = None, False
        x.left = x.right = x
        _splice(self.min, x)

    def _cascading_cut(self, y):
        while y.parent is not None:
            if not y.mark:
                y.mark = True
                return
            z = y.parent
            self._cut(y, z)
            y = z

    def delete(self, node: FibNode):
        """Cut the node to the root list, force it to be the minimum, extract it."""
        p = node.parent
        if p is not None:
            self._cut(node, p)
            self._cascading_cut(p)
        self.min = node
        self.extract_min()

    def _all_nodes(self):
        stack = list(_iter_list(self.min))
        while stack:
            n = stack.pop()
            yield n
            if n.child is not None:
                stack.extend(_iter_list(n.child))

    def search(self, key) -> bool:
        """O(n): heaps are not built for searching."""
        return any(n.key == key for n in self._all_nodes())

    def traversal(self) -> list:
        return sorted_manual(n.key for n in self._all_nodes())

    def display(self) -> str:
        if self.min is None:
            return "(empty)"
        lines = []
        for r in _iter_list(self.min):
            stack = [(r, 0)]
            while stack:
                n, d = stack.pop()
                tag = ("  <-- min" if n is self.min else "") + (" (marked)" if n.mark else "")
                lines.append("  " * d + ("root " if d == 0 else "") + f"{n.key} [deg {n.degree}]{tag}")
                for c in reversed(list(_iter_list(n.child))):
                    stack.append((c, d + 1))
        return "\n".join(lines)

    def validate(self) -> bool:
        if self.min is None:
            assert self._size == 0
            return True
        count = 0
        for r in _iter_list(self.min):
            assert r.parent is None and r.key >= self.min.key
        for n in self._all_nodes():
            count += 1
            assert n.right.left is n and n.left.right is n
            kids = list(_iter_list(n.child))
            assert len(kids) == n.degree
            for c in kids:
                assert c.parent is n and c.key >= n.key
        assert count == self._size
        return True
