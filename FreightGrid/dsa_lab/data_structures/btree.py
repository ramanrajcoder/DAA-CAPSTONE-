"""B-Tree (CLRS formulation, minimum degree t) - manual implementation with full delete."""
from __future__ import annotations
from bisect import bisect_left, insort


class BTreeNode:
    __slots__ = ("keys", "children", "leaf")

    def __init__(self, leaf=True):
        self.keys: list = []
        self.children: list["BTreeNode"] = []
        self.leaf = leaf


class BTree:
    """Every node except the root holds t-1 .. 2t-1 keys. Operations are O(t log_t n)."""

    def __init__(self, t: int = 3):
        if t < 2:
            raise ValueError("minimum degree t must be >= 2")
        self.t = t
        self.root = BTreeNode()
        self._size = 0

    def __len__(self):
        return self._size

    def __contains__(self, key):
        return self.search(key)

    def search(self, key) -> bool:
        node = self.root
        while True:
            i = bisect_left(node.keys, key)
            if i < len(node.keys) and node.keys[i] == key:
                return True
            if node.leaf:
                return False
            node = node.children[i]

    # ---- insert -------------------------------------------------------
    def insert(self, key) -> bool:
        if self.search(key):
            return False
        r = self.root
        if len(r.keys) == 2 * self.t - 1:
            s = BTreeNode(leaf=False)
            s.children = [r]
            self.root = s
            self._split_child(s, 0)
            self._insert_nonfull(s, key)
        else:
            self._insert_nonfull(r, key)
        self._size += 1
        return True

    def _split_child(self, x, i):
        t = self.t
        y = x.children[i]
        z = BTreeNode(leaf=y.leaf)
        mid = y.keys[t - 1]
        z.keys = y.keys[t:]
        y.keys = y.keys[: t - 1]
        if not y.leaf:
            z.children = y.children[t:]
            y.children = y.children[:t]
        x.keys.insert(i, mid)
        x.children.insert(i + 1, z)

    def _insert_nonfull(self, x, key):
        while not x.leaf:
            i = bisect_left(x.keys, key)
            if len(x.children[i].keys) == 2 * self.t - 1:
                self._split_child(x, i)
                if key > x.keys[i]:
                    i += 1
            x = x.children[i]
        insort(x.keys, key)

    # ---- delete -------------------------------------------------------
    def delete(self, key) -> bool:
        if not self.search(key):
            return False
        self._delete(self.root, key)
        if not self.root.keys and not self.root.leaf:
            self.root = self.root.children[0]
        self._size -= 1
        return True

    @staticmethod
    def _max(x):
        while not x.leaf:
            x = x.children[-1]
        return x.keys[-1]

    @staticmethod
    def _min(x):
        while not x.leaf:
            x = x.children[0]
        return x.keys[0]

    def _delete(self, x, key):
        t = self.t
        i = bisect_left(x.keys, key)
        if i < len(x.keys) and x.keys[i] == key:
            if x.leaf:
                x.keys.pop(i)
            elif len(x.children[i].keys) >= t:
                pred = self._max(x.children[i])
                x.keys[i] = pred
                self._delete(x.children[i], pred)
            elif len(x.children[i + 1].keys) >= t:
                succ = self._min(x.children[i + 1])
                x.keys[i] = succ
                self._delete(x.children[i + 1], succ)
            else:
                self._merge(x, i)
                self._delete(x.children[i], key)
        else:
            if x.leaf:
                return
            if len(x.children[i].keys) < t:
                i = self._fill(x, i)
            self._delete(x.children[i], key)

    def _fill(self, x, i):
        t = self.t
        if i > 0 and len(x.children[i - 1].keys) >= t:          # borrow from left sibling
            c, s = x.children[i], x.children[i - 1]
            c.keys.insert(0, x.keys[i - 1])
            x.keys[i - 1] = s.keys.pop()
            if not c.leaf:
                c.children.insert(0, s.children.pop())
            return i
        if i < len(x.children) - 1 and len(x.children[i + 1].keys) >= t:  # borrow from right
            c, s = x.children[i], x.children[i + 1]
            c.keys.append(x.keys[i])
            x.keys[i] = s.keys.pop(0)
            if not c.leaf:
                c.children.append(s.children.pop(0))
            return i
        if i < len(x.children) - 1:
            self._merge(x, i)
            return i
        self._merge(x, i - 1)
        return i - 1

    @staticmethod
    def _merge(x, i):
        c, s = x.children[i], x.children[i + 1]
        c.keys.append(x.keys.pop(i))
        c.keys.extend(s.keys)
        c.children.extend(s.children)
        x.children.pop(i + 1)

    # ---- traversal / display -----------------------------------------
    def traversal(self) -> list:
        """Sorted in-order traversal (explicit stack, no recursion)."""
        out, stack = [], [(self.root, 0)]
        while stack:
            node, i = stack.pop()
            if node.leaf:
                out.extend(node.keys)
                continue
            if i > 0:
                out.append(node.keys[i - 1])
            if i < len(node.children):
                if i < len(node.children) - 1:
                    stack.append((node, i + 1))
                stack.append((node.children[i], 0))
        return out

    def height(self) -> int:
        h, n = 1, self.root
        while not n.leaf:
            n, h = n.children[0], h + 1
        return h

    def levels(self) -> list[list[list]]:
        lv, cur = [], [self.root]
        while cur:
            lv.append([list(n.keys) for n in cur])
            cur = [c for n in cur for c in n.children]
        return lv

    def display(self) -> str:
        return "\n".join(f"Level {i}: " + "  ".join(str(k) for k in lvl)
                         for i, lvl in enumerate(self.levels()))

    def validate(self) -> bool:
        t = self.t
        leaf_depths = set()

        def walk(n, depth, lo, hi, is_root):
            assert n.keys == sorted(n.keys), "keys unsorted"
            assert len(n.keys) <= 2 * t - 1, "overfull"
            if not is_root:
                assert len(n.keys) >= t - 1, "underfull"
            for k in n.keys:
                assert (lo is None or k > lo) and (hi is None or k < hi), "range"
            if n.leaf:
                leaf_depths.add(depth)
                return
            assert len(n.children) == len(n.keys) + 1, "child count"
            bounds = [lo] + n.keys + [hi]
            for idx, c in enumerate(n.children):
                walk(c, depth + 1, bounds[idx], bounds[idx + 1], False)

        walk(self.root, 0, None, None, True)
        assert len(leaf_depths) == 1, "leaves at different depths"
        assert len(self.traversal()) == self._size
        return True
