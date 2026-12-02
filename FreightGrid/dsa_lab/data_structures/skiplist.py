"""Skip List - probabilistic ordered set (expected O(log n))."""
from __future__ import annotations
import random


class _SLNode:
    __slots__ = ("key", "forward")

    def __init__(self, key, level):
        self.key = key
        self.forward = [None] * level


class SkipList:
    def __init__(self, max_level: int = 16, p: float = 0.5, seed: int | None = None):
        if not 0 < p < 1:
            raise ValueError("p must be in (0, 1)")
        self.max_level, self.p = max_level, p
        self.rng = random.Random(seed)
        self.head = _SLNode(None, max_level)
        self.level = 1
        self._size = 0

    def __len__(self):
        return self._size

    def __contains__(self, key):
        return self.search(key)

    def _random_level(self):
        lvl = 1
        while lvl < self.max_level and self.rng.random() < self.p:
            lvl += 1
        return lvl

    def _predecessors(self, key):
        update, x = [self.head] * self.max_level, self.head
        for i in range(self.level - 1, -1, -1):
            while x.forward[i] is not None and x.forward[i].key < key:
                x = x.forward[i]
            update[i] = x
        return update

    def search(self, key) -> bool:
        x = self.head
        for i in range(self.level - 1, -1, -1):
            while x.forward[i] is not None and x.forward[i].key < key:
                x = x.forward[i]
        x = x.forward[0]
        return x is not None and x.key == key

    def insert(self, key) -> bool:
        update = self._predecessors(key)
        nxt = update[0].forward[0]
        if nxt is not None and nxt.key == key:
            return False
        lvl = self._random_level()
        if lvl > self.level:
            for i in range(self.level, lvl):
                update[i] = self.head
            self.level = lvl
        node = _SLNode(key, lvl)
        for i in range(lvl):
            node.forward[i] = update[i].forward[i]
            update[i].forward[i] = node
        self._size += 1
        return True

    def delete(self, key) -> bool:
        update = self._predecessors(key)
        target = update[0].forward[0]
        if target is None or target.key != key:
            return False
        for i in range(self.level):
            if update[i].forward[i] is not target:
                break
            update[i].forward[i] = target.forward[i]
        while self.level > 1 and self.head.forward[self.level - 1] is None:
            self.level -= 1
        self._size -= 1
        return True

    def traversal(self) -> list:
        out, x = [], self.head.forward[0]
        while x is not None:
            out.append(x.key)
            x = x.forward[0]
        return out

    def display(self) -> str:
        lines = []
        for i in range(self.level - 1, -1, -1):
            keys, x = [], self.head.forward[i]
            while x is not None:
                keys.append(str(x.key))
                x = x.forward[i]
            lines.append(f"Level {i}: HEAD -> " + " -> ".join(keys) + " -> NIL")
        return "\n".join(lines)

    def validate(self) -> bool:
        t = self.traversal()
        assert t == sorted(t) and len(set(t)) == len(t) == self._size
        for i in range(1, self.level):  # every upper-level key must exist at level 0
            x = self.head.forward[i]
            while x is not None:
                assert self.search(x.key)
                x = x.forward[i]
        return True
