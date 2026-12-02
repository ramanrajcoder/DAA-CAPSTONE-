"""Huffman coding: tree construction, encoding, decoding, layout for plotting."""
from __future__ import annotations
from shared.algorithms import MinHeap, merge_sort as sorted_manual
import math
from collections import Counter
from dataclasses import dataclass


@dataclass
class HuffmanNode:
    freq: int
    char: str | None = None
    left: "HuffmanNode | None" = None
    right: "HuffmanNode | None" = None

    @property
    def is_leaf(self):
        return self.left is None and self.right is None


def build_huffman_tree(text_or_freqs):
    """Accepts a string or a {symbol: frequency} mapping. Returns the root (None for empty input).
    Deterministic: ties are broken by insertion order."""
    freqs = Counter(text_or_freqs) if isinstance(text_or_freqs, str) else dict(text_or_freqs)
    freqs = {k: v for k, v in freqs.items() if v > 0}
    if not freqs:
        return None
    heap = [(f, i, HuffmanNode(f, c)) for i, (c, f) in enumerate(sorted_manual(freqs.items(), key=lambda kv: (kv[1], str(kv[0]))))]
    heap = MinHeap(heap)
    counter = len(heap)
    while len(heap) > 1:
        f1, _, a = heap.pop()
        f2, _, b = heap.pop()
        heap.push((f1 + f2, counter, HuffmanNode(f1 + f2, None, a, b)))
        counter += 1
    return heap.peek()[2]


def build_codes(root) -> dict[str, str]:
    if root is None:
        return {}
    if root.is_leaf:                       # a single distinct symbol still needs one bit
        return {root.char: "0"}
    codes, stack = {}, [(root, "")]
    while stack:
        node, prefix = stack.pop()
        if node.is_leaf:
            codes[node.char] = prefix
        else:
            stack.append((node.right, prefix + "1"))
            stack.append((node.left, prefix + "0"))
    return codes


def encode(text: str):
    """Returns (bitstring, codes, root)."""
    root = build_huffman_tree(text)
    codes = build_codes(root)
    return "".join(codes[c] for c in text), codes, root


def decode(bits: str, codes: dict[str, str]) -> str:
    """Decode using the code table (codes are prefix-free so greedy matching is unambiguous)."""
    if not bits:
        return ""
    rev = {v: k for k, v in codes.items()}
    out, cur = [], ""
    for b in bits:
        if b not in "01":
            raise ValueError("bitstring may only contain 0 and 1")
        cur += b
        if cur in rev:
            out.append(rev[cur])
            cur = ""
    if cur:
        raise ValueError("bitstring ends in the middle of a code word")
    return "".join(out)


def decode_with_tree(bits: str, root) -> str:
    if not bits:
        return ""
    if root is None:
        raise ValueError("cannot decode with an empty tree")
    if root.is_leaf:
        return root.char * len(bits)
    out, node = [], root
    for b in bits:
        node = node.left if b == "0" else node.right
        if node is None:
            raise ValueError("invalid bit path")
        if node.is_leaf:
            out.append(node.char)
            node = root
    if node is not root:
        raise ValueError("bitstring ends in the middle of a code word")
    return "".join(out)


def compression_stats(text: str, bits: str, codes: dict) -> dict:
    original = 8 * len(text)
    freq = Counter(text)
    n = len(text)
    entropy = -sum(c / n * math.log2(c / n) for c in freq.values()) if n else 0.0
    return dict(original_bits=original, encoded_bits=len(bits),
                ratio=(len(bits) / original) if original else 0.0,
                avg_code_length=(len(bits) / n) if n else 0.0, entropy_bits_per_symbol=entropy)


def tree_layout(root):
    """Return (nodes, edges) for plotting: nodes = [(x, y, label, is_leaf)], edges = [(x1,y1,x2,y2,bit)].
    Leaves are placed left-to-right in order; parents are centred above their children."""
    if root is None:
        return [], []
    pos, leaf_x = {}, [0]

    def place(node, depth):
        stack, order = [(node, depth, False)], []
        # iterative post-order
        while stack:
            n, d, visited = stack.pop()
            if visited:
                if n.is_leaf:
                    pos[id(n)] = (leaf_x[0], -d); leaf_x[0] += 1
                else:
                    pos[id(n)] = ((pos[id(n.left)][0] + pos[id(n.right)][0]) / 2, -d)
                continue
            stack.append((n, d, True))
            if not n.is_leaf:
                stack.append((n.right, d + 1, False))
                stack.append((n.left, d + 1, False))

    place(root, 0)
    nodes, edges, stack = [], [], [root]
    while stack:
        n = stack.pop()
        x, y = pos[id(n)]
        label = f"{n.char!r}\n{n.freq}" if n.is_leaf else str(n.freq)
        nodes.append((x, y, label, n.is_leaf))
        if not n.is_leaf:
            for child, bit in ((n.left, "0"), (n.right, "1")):
                cx, cy = pos[id(child)]
                edges.append((x, y, cx, cy, bit))
                stack.append(child)
    return nodes, edges
