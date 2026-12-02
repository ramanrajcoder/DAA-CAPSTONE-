"""B+ Tree - manual implementation (values live only in linked leaves)."""
from __future__ import annotations
from bisect import bisect_left, bisect_right, insort


class BPlusNode:
    __slots__ = ("keys", "children", "leaf", "next")

    def __init__(self, leaf=True):
        self.keys: list = []
        self.children: list["BPlusNode"] = []
        self.leaf = leaf
        self.next: "BPlusNode | None" = None


class BPlusTree:
    """max_keys = maximum keys per node (>=3). Non-root nodes keep >= max_keys//2 keys."""

    def __init__(self, max_keys: int = 4):
        if max_keys < 3:
            raise ValueError("max_keys must be >= 3")
        self.max_keys = max_keys
        self.min_keys = max_keys // 2
        self.root = BPlusNode()
        self._size = 0

    def __len__(self):
        return self._size

    def __contains__(self, key):
        return self.search(key)

    def _find_leaf(self, key):
        node = self.root
        while not node.leaf:
            node = node.children[bisect_right(node.keys, key)]
        return node

    def search(self, key) -> bool:
        leaf = self._find_leaf(key)
        i = bisect_left(leaf.keys, key)
        return i < len(leaf.keys) and leaf.keys[i] == key

    # ---- insert -------------------------------------------------------
    def insert(self, key) -> bool:
        if self.search(key):
            return False
        res = self._insert(self.root, key)
        if res:
            sep, right = res
            new_root = BPlusNode(leaf=False)
            new_root.keys = [sep]
            new_root.children = [self.root, right]
            self.root = new_root
        self._size += 1
        return True

    def _insert(self, node, key):
        if node.leaf:
            insort(node.keys, key)
            if len(node.keys) <= self.max_keys:
                return None
            cut = len(node.keys) // 2
            right = BPlusNode(leaf=True)
            right.keys = node.keys[cut:]
            node.keys = node.keys[:cut]
            right.next, node.next = node.next, right
            return right.keys[0], right
        i = bisect_right(node.keys, key)
        res = self._insert(node.children[i], key)
        if not res:
            return None
        sep, right_child = res
        node.keys.insert(i, sep)
        node.children.insert(i + 1, right_child)
        if len(node.keys) <= self.max_keys:
            return None
        mid = len(node.keys) // 2
        right = BPlusNode(leaf=False)
        up = node.keys[mid]
        right.keys = node.keys[mid + 1:]
        right.children = node.children[mid + 1:]
        node.keys = node.keys[:mid]
        node.children = node.children[: mid + 1]
        return up, right

    # ---- delete -------------------------------------------------------
    def delete(self, key) -> bool:
        if not self.search(key):
            return False
        self._delete(self.root, key)
        if not self.root.leaf and len(self.root.children) == 1:
            self.root = self.root.children[0]
        self._size -= 1
        return True

    def _delete(self, node, key):
        if node.leaf:
            node.keys.remove(key)
            return
        i = bisect_right(node.keys, key)
        child = node.children[i]
        self._delete(child, key)
        if len(child.keys) < self.min_keys:
            self._rebalance(node, i)

    def _rebalance(self, parent, i):
        child = parent.children[i]
        left = parent.children[i - 1] if i > 0 else None
        right = parent.children[i + 1] if i + 1 < len(parent.children) else None
        mn = self.min_keys
        if left is not None and len(left.keys) > mn:             # borrow from left
            if child.leaf:
                child.keys.insert(0, left.keys.pop())
                parent.keys[i - 1] = child.keys[0]
            else:
                child.keys.insert(0, parent.keys[i - 1])
                parent.keys[i - 1] = left.keys.pop()
                child.children.insert(0, left.children.pop())
        elif right is not None and len(right.keys) > mn:         # borrow from right
            if child.leaf:
                child.keys.append(right.keys.pop(0))
                parent.keys[i] = right.keys[0]
            else:
                child.keys.append(parent.keys[i])
                parent.keys[i] = right.keys.pop(0)
                child.children.append(right.children.pop(0))
        elif left is not None:                                   # merge child into left
            if child.leaf:
                left.keys.extend(child.keys)
                left.next = child.next
            else:
                left.keys.append(parent.keys[i - 1])
                left.keys.extend(child.keys)
                left.children.extend(child.children)
            parent.keys.pop(i - 1)
            parent.children.pop(i)
        else:                                                    # merge right into child
            if child.leaf:
                child.keys.extend(right.keys)
                child.next = right.next
            else:
                child.keys.append(parent.keys[i])
                child.keys.extend(right.keys)
                child.children.extend(right.children)
            parent.keys.pop(i)
            parent.children.pop(i + 1)

    # ---- traversal ----------------------------------------------------
    def _first_leaf(self):
        n = self.root
        while not n.leaf:
            n = n.children[0]
        return n

    def traversal(self) -> list:
        out, leaf = [], self._first_leaf()
        while leaf is not None:
            out.extend(leaf.keys)
            leaf = leaf.next
        return out

    def range_query(self, lo, hi) -> list:
        """All keys with lo <= key <= hi, found by walking the leaf chain: O(log n + k)."""
        out, leaf = [], self._find_leaf(lo)
        while leaf is not None:
            for k in leaf.keys:
                if k > hi:
                    return out
                if k >= lo:
                    out.append(k)
            leaf = leaf.next
        return out

    def height(self) -> int:
        h, n = 1, self.root
        while not n.leaf:
            n, h = n.children[0], h + 1
        return h

    def levels(self):
        lv, cur = [], [self.root]
        while cur:
            lv.append([list(n.keys) for n in cur])
            cur = [c for n in cur for c in n.children]
        return lv

    def display(self) -> str:
        lines = [f"Level {i}: " + "  ".join(str(k) for k in lvl) for i, lvl in enumerate(self.levels())]
        lines.append("Leaf chain: " + " -> ".join(str(l) for l in self._leaf_lists()))
        return "\n".join(lines)

    def _leaf_lists(self):
        out, leaf = [], self._first_leaf()
        while leaf is not None:
            out.append(list(leaf.keys))
            leaf = leaf.next
        return out

    def validate(self) -> bool:
        depths = set()

        def walk(n, depth, lo, hi, is_root):
            assert n.keys == sorted(n.keys)
            assert len(n.keys) <= self.max_keys
            if not is_root:
                assert len(n.keys) >= self.min_keys, "underfull"
            for k in n.keys:
                assert (lo is None or k >= lo) and (hi is None or k < hi), "range"
            if n.leaf:
                depths.add(depth)
                return
            assert len(n.children) == len(n.keys) + 1
            b = [lo] + n.keys + [hi]
            for idx, c in enumerate(n.children):
                walk(c, depth + 1, b[idx], b[idx + 1], False)

        walk(self.root, 0, None, None, True)
        assert len(depths) == 1
        t = self.traversal()
        assert t == sorted(t) and len(t) == self._size
        return True
