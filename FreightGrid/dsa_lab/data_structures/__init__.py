"""Advanced data structures (all manually implemented)."""
from .trie import Trie
from .btree import BTree
from .bplustree import BPlusTree
from .skiplist import SkipList
from .splaytree import SplayTree
from .binomial_heap import BinomialHeap
from .fibonacci_heap import FibonacciHeap

COMPLEXITY = {
    "Trie": dict(insert="O(L)", search="O(L)", delete="O(L)", space="O(N·L) worst case (alphabet-size pointers per node)",
                 notes="L = key length. Running time is independent of the number of stored keys."),
    "B-Tree": dict(insert="O(t·log_t n)", search="O(t·log_t n)", delete="O(t·log_t n)", space="O(n)",
                   notes="Wide nodes keep the tree shallow: designed to minimise block/disk reads."),
    "B+ Tree": dict(insert="O(log n)", search="O(log n)", delete="O(log n)", space="O(n)",
                    notes="All keys live in linked leaves, so range queries take O(log n + k)."),
    "Skip List": dict(insert="O(log n) expected", search="O(log n) expected", delete="O(log n) expected",
                      space="O(n) expected (~2n pointers for p=1/2)", notes="Worst case O(n) but with vanishing probability."),
    "Splay Tree": dict(insert="O(log n) amortized", search="O(log n) amortized", delete="O(log n) amortized",
                       space="O(n)", notes="Single operations can be O(n); recently used keys migrate to the root."),
    "Binomial Heap": dict(insert="O(log n) worst, O(1) amortized", search="O(n)", delete="O(log n)", space="O(n)",
                          notes="find-min O(log n), extract-min O(log n), merge O(log n), decrease-key O(log n)."),
    "Fibonacci Heap": dict(insert="O(1)", search="O(n)", delete="O(log n) amortized", space="O(n)",
                           notes="find-min O(1), merge O(1), decrease-key O(1) amortized, extract-min O(log n) amortized."),
}

__all__ = ["Trie", "BTree", "BPlusTree", "SkipList", "SplayTree", "BinomialHeap", "FibonacciHeap", "COMPLEXITY"]
