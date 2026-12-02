"""Binomial Heap (min-heap) - manual implementation with handles for decrease-key / delete."""
from __future__ import annotations
from shared.algorithms import merge_sort as sorted_manual


class _Entry:
    """Public handle returned by insert()."""
    __slots__ = ("key", "value", "node")

    def __init__(self, key, value):
        self.key, self.value, self.node = key, value, None

    def __repr__(self):
        return f"Entry({self.key!r})"


class _BNode:
    __slots__ = ("entry", "children", "parent")

    def __init__(self, entry):
        self.entry, self.children, self.parent = entry, [], None


class BinomialHeap:
    """A forest of binomial trees B_k (one per set bit of n). All main operations O(log n)."""

    def __init__(self):
        self._roots: list[_BNode] = []
        self._size = 0

    def __len__(self):
        return self._size

    def is_empty(self):
        return self._size == 0

    @staticmethod
    def _link(a, b):
        if b.entry.key < a.entry.key:
            a, b = b, a
        a.children.append(b)
        b.parent = a
        return a

    def _add_roots(self, nodes):
        table = {}
        for r in self._roots + nodes:
            r.parent = None
            d = len(r.children)
            while d in table:
                r = self._link(table.pop(d), r)
                d = len(r.children)
            table[d] = r
        self._roots = sorted_manual(table.values(), key=lambda r: len(r.children))

    def insert(self, key, value=None) -> _Entry:
        e = _Entry(key, value)
        n = _BNode(e)
        e.node = n
        self._add_roots([n])
        self._size += 1
        return e

    def find_min(self):
        if not self._roots:
            raise IndexError("find_min on empty heap")
        return min(self._roots, key=lambda r: r.entry.key).entry.key

    def _remove_root(self, root):
        self._roots.remove(root)
        kids, root.children = root.children, []
        self._size -= 1
        self._add_roots(kids)

    def extract_min(self):
        if not self._roots:
            raise IndexError("extract_min on empty heap")
        root = min(self._roots, key=lambda r: r.entry.key)
        entry = root.entry
        self._remove_root(root)
        return entry.key, entry.value

    @staticmethod
    def _swap_up(node):
        p = node.parent
        node.entry, p.entry = p.entry, node.entry
        node.entry.node, p.entry.node = node, p
        return p

    def decrease_key(self, entry, new_key):
        if new_key > entry.key:
            raise ValueError("new key is greater than current key")
        entry.key = new_key
        node = entry.node
        while node.parent is not None and node.entry.key < node.parent.entry.key:
            node = self._swap_up(node)

    def delete(self, entry):
        """Bubble the entry to its tree's root unconditionally, then remove that root."""
        node = entry.node
        while node.parent is not None:
            node = self._swap_up(node)
        self._remove_root(node)

    def merge(self, other: "BinomialHeap"):
        """Union in O(log n); `other` becomes empty."""
        self._add_roots(other._roots)
        self._size += other._size
        other._roots, other._size = [], 0

    def _all_nodes(self):
        stack = list(self._roots)
        while stack:
            n = stack.pop()
            yield n
            stack.extend(n.children)

    def search(self, key) -> bool:
        """O(n): heaps are not built for searching."""
        return any(n.entry.key == key for n in self._all_nodes())

    def traversal(self) -> list:
        """All keys in sorted order (non-destructive)."""
        return sorted_manual(n.entry.key for n in self._all_nodes())

    def tree_orders(self) -> list[int]:
        return [len(r.children) for r in self._roots]

    def display(self) -> str:
        lines = []
        for r in self._roots:
            lines.append(f"B{len(r.children)}:")
            stack = [(r, 1)]
            while stack:
                n, d = stack.pop()
                lines.append("  " * d + str(n.entry.key))
                for c in reversed(n.children):
                    stack.append((c, d + 1))
        return "\n".join(lines) if lines else "(empty)"

    def validate(self) -> bool:
        orders = self.tree_orders()
        assert len(orders) == len(set(orders)), "two trees of the same order"
        assert sum(1 << k for k in orders) == self._size, "size != sum of 2^k"
        for n in self._all_nodes():
            assert n.entry.node is n
            for c in n.children:
                assert c.parent is n and c.entry.key >= n.entry.key, "heap order"
            ks = sorted_manual(len(c.children) for c in n.children)
            assert ks == list(range(len(ks))), "children are not B0..B(k-1)"
        return True
