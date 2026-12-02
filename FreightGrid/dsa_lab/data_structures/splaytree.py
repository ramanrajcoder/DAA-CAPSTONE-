"""Splay Tree - self-adjusting BST using Sleator-Tarjan top-down splaying (amortized O(log n))."""
from __future__ import annotations


class _SNode:
    __slots__ = ("key", "left", "right")

    def __init__(self, key):
        self.key, self.left, self.right = key, None, None


class SplayTree:
    def __init__(self):
        self.root: _SNode | None = None
        self._size = 0

    def __len__(self):
        return self._size

    def __contains__(self, key):
        return self.search(key)

    @staticmethod
    def _splay(t, key):
        if t is None:
            return None
        header = _SNode(None)
        left = right = header
        while True:
            if key < t.key:
                if t.left is None:
                    break
                if key < t.left.key:            # zig-zig: rotate right
                    y = t.left
                    t.left, y.right = y.right, t
                    t = y
                    if t.left is None:
                        break
                right.left = t                  # link right
                right, t = t, t.left
            elif key > t.key:
                if t.right is None:
                    break
                if key > t.right.key:           # zig-zig: rotate left
                    y = t.right
                    t.right, y.left = y.left, t
                    t = y
                    if t.right is None:
                        break
                left.right = t                  # link left
                left, t = t, t.right
            else:
                break
        left.right, right.left = t.left, t.right
        t.left, t.right = header.right, header.left
        return t

    def search(self, key) -> bool:
        """Searching restructures the tree: the accessed key (or its neighbour) becomes the root."""
        if self.root is None:
            return False
        self.root = self._splay(self.root, key)
        return self.root.key == key

    def insert(self, key) -> bool:
        if self.root is None:
            self.root, self._size = _SNode(key), 1
            return True
        self.root = self._splay(self.root, key)
        if self.root.key == key:
            return False
        n = _SNode(key)
        if key < self.root.key:
            n.left, n.right = self.root.left, self.root
            self.root.left = None
        else:
            n.right, n.left = self.root.right, self.root
            self.root.right = None
        self.root = n
        self._size += 1
        return True

    def delete(self, key) -> bool:
        if self.root is None:
            return False
        self.root = self._splay(self.root, key)
        if self.root.key != key:
            return False
        if self.root.left is None:
            self.root = self.root.right
        else:
            right = self.root.right
            self.root = self._splay(self.root.left, key)  # max of left subtree becomes root
            self.root.right = right
        self._size -= 1
        return True

    def traversal(self) -> list:
        out, stack, node = [], [], self.root
        while stack or node is not None:
            while node is not None:
                stack.append(node)
                node = node.left
            node = stack.pop()
            out.append(node.key)
            node = node.right
        return out

    def height(self) -> int:
        best, stack = 0, [(self.root, 1)] if self.root else []
        while stack:
            n, d = stack.pop()
            best = max(best, d)
            for c in (n.left, n.right):
                if c:
                    stack.append((c, d + 1))
        return best

    def root_key(self):
        return None if self.root is None else self.root.key

    def display(self) -> str:
        if self.root is None:
            return "(empty)"
        lines, stack = [], [(self.root, 0, "root")]
        while stack:
            n, d, tag = stack.pop()
            lines.append("    " * d + f"[{tag}] {n.key}")
            if n.right:
                stack.append((n.right, d + 1, "R"))
            if n.left:
                stack.append((n.left, d + 1, "L"))
        return "\n".join(lines)

    def validate(self) -> bool:
        t = self.traversal()
        assert t == sorted(t) and len(set(t)) == len(t) == self._size
        return True
