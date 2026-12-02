"""Trie (prefix tree) - manual implementation."""
from __future__ import annotations
from shared.algorithms import merge_sort as sorted_manual


class TrieNode:
    __slots__ = ("children", "terminal", "count")

    def __init__(self):
        self.children: dict[str, "TrieNode"] = {}
        self.terminal = False
        self.count = 0  # number of stored words in this node's subtree


class Trie:
    """Insert/Search/Delete are O(L) for a word of length L."""

    def __init__(self, words=None):
        self.root = TrieNode()
        for w in words or []:
            self.insert(w)

    def __len__(self):
        return self.root.count

    def __contains__(self, word):
        return self.search(word)

    def _find(self, s):
        node = self.root
        for ch in s:
            node = node.children.get(ch)
            if node is None:
                return None
        return node

    def insert(self, word: str) -> bool:
        if self.search(word):
            return False
        node = self.root
        node.count += 1
        for ch in word:
            node = node.children.setdefault(ch, TrieNode())
            node.count += 1
        node.terminal = True
        return True

    def search(self, word: str) -> bool:
        n = self._find(word)
        return bool(n and n.terminal)

    def starts_with(self, prefix: str) -> bool:
        n = self._find(prefix)
        return bool(n and n.count > 0)

    def delete(self, word: str) -> bool:
        if not self.search(word):
            return False
        node = self.root
        node.count -= 1
        for ch in word:
            child = node.children[ch]
            child.count -= 1
            if child.count == 0:  # nothing else lives below: prune the whole branch
                del node.children[ch]
                return True
            node = child
        node.terminal = False
        return True

    def autocomplete(self, prefix: str = "", limit: int | None = None) -> list[str]:
        start = self._find(prefix)
        if start is None:
            return []
        out, stack = [], [(start, prefix)]
        while stack:
            node, s = stack.pop()
            if node.terminal:
                out.append(s)
                if limit is not None and len(out) >= limit:
                    break
            for ch in sorted_manual(node.children, reverse=True):
                stack.append((node.children[ch], s + ch))
        return out

    def traversal(self) -> list[str]:
        return self.autocomplete("")

    def height(self) -> int:
        best, stack = 0, [(self.root, 0)]
        while stack:
            n, d = stack.pop()
            best = max(best, d)
            stack.extend((c, d + 1) for c in n.children.values())
        return best

    def display(self) -> str:
        """Indented tree; '*' marks the end of a stored word."""
        lines = ["(root)" + ("*" if self.root.terminal else "")]
        stack = [(self.root.children[ch], ch, 1) for ch in sorted_manual(self.root.children, reverse=True)]
        while stack:
            node, ch, depth = stack.pop()
            lines.append("  " * depth + ch + ("*" if node.terminal else ""))
            for c2 in sorted_manual(node.children, reverse=True):
                stack.append((node.children[c2], c2, depth + 1))
        return "\n".join(lines)

    def validate(self) -> bool:
        def rec(n):
            tot = int(n.terminal) + sum(rec(c) for c in n.children.values())
            assert tot == n.count, "count mismatch"
            return tot
        rec(self.root)
        return True
