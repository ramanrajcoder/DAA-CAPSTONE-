import random
import pytest
from dsa_lab.data_structures import (Trie, BTree, BPlusTree, SkipList, SplayTree, BinomialHeap, FibonacciHeap)


def make_set_structs():
    return [BTree(2), BTree(3), BTree(5), BPlusTree(3), BPlusTree(4), BPlusTree(7), SkipList(seed=1), SplayTree()]


@pytest.mark.parametrize("ds", make_set_structs(), ids=lambda d: type(d).__name__)
def test_set_structure_random_ops_match_python_set(ds):
    rng = random.Random(42)
    ref = set()
    for step in range(3000):
        k = rng.randint(0, 300)
        op = rng.random()
        if op < 0.55:
            assert ds.insert(k) == (k not in ref)
            ref.add(k)
        elif op < 0.85:
            assert ds.delete(k) == (k in ref)
            ref.discard(k)
        else:
            assert ds.search(k) == (k in ref)
        if step % 200 == 0:
            ds.validate()
    ds.validate()
    assert ds.traversal() == sorted(ref)
    assert len(ds) == len(ref)
    assert isinstance(ds.display(), str)


@pytest.mark.parametrize("ds", make_set_structs(), ids=lambda d: type(d).__name__)
def test_set_structure_edge_cases(ds):
    assert len(ds) == 0 and ds.traversal() == []
    assert ds.search(1) is False and ds.delete(1) is False
    assert ds.insert(1) and not ds.insert(1)
    assert ds.delete(1) and len(ds) == 0
    for k in range(200):           # ascending inserts then drain
        ds.insert(k)
    ds.validate()
    for k in range(200):
        assert ds.delete(k)
    ds.validate()
    assert ds.traversal() == []


def test_btree_height_is_logarithmic_and_bad_t():
    t = BTree(4)
    for k in range(10000):
        t.insert(k)
    import math
    assert t.height() <= 2 + math.log((10000 + 1) / 2, 4)  # CLRS bound h <= log_t((n+1)/2)
    with pytest.raises(ValueError):
        BTree(1)


def test_bplus_range_query_and_leaf_chain():
    t = BPlusTree(4)
    for k in random.Random(3).sample(range(1000), 300):
        t.insert(k)
    ref = sorted(t.traversal())
    assert t.range_query(100, 400) == [k for k in ref if 100 <= k <= 400]
    assert t.range_query(5000, 6000) == []
    with pytest.raises(ValueError):
        BPlusTree(2)


def test_splay_moves_accessed_key_to_root():
    t = SplayTree()
    for k in [5, 3, 8, 1, 4]:
        t.insert(k)
    assert t.search(1) and t.root_key() == 1
    assert t.search(8) and t.root_key() == 8
    t.validate()


def test_skiplist_seed_reproducible():
    a, b = SkipList(seed=7), SkipList(seed=7)
    for k in range(100):
        a.insert(k); b.insert(k)
    assert a.display() == b.display()


def test_trie_operations():
    t = Trie(["car", "card", "care", "cat", "dog", ""])
    assert len(t) == 6 and t.search("car") and not t.search("ca")
    assert t.starts_with("ca") and not t.starts_with("x")
    assert t.autocomplete("car") == ["car", "card", "care"]
    assert t.autocomplete("car", limit=2) == ["car", "card"]
    assert t.autocomplete("zzz") == []
    assert t.delete("car") and not t.search("car") and t.search("card")
    assert t.delete("dog") and not t.starts_with("d")
    assert not t.delete("dog")
    assert t.delete("") and "" not in t
    t.validate()
    assert t.traversal() == ["card", "care", "cat"]
    assert "d*" in t.display()
    empty = Trie()
    assert len(empty) == 0 and empty.traversal() == [] and not empty.search("a")


def test_trie_random_against_set():
    rng = random.Random(5)
    t, ref = Trie(), set()
    for _ in range(2000):
        w = "".join(rng.choice("abc") for _ in range(rng.randint(0, 5)))
        if rng.random() < 0.6:
            assert t.insert(w) == (w not in ref); ref.add(w)
        else:
            assert t.delete(w) == (w in ref); ref.discard(w)
    t.validate()
    assert t.traversal() == sorted(ref)


@pytest.mark.parametrize("Heap", [BinomialHeap, FibonacciHeap])
def test_heap_sorts_and_edge_cases(Heap):
    h = Heap()
    assert len(h) == 0 and h.is_empty()
    with pytest.raises(IndexError):
        h.find_min()
    with pytest.raises(IndexError):
        h.extract_min()
    data = random.Random(1).sample(range(1000), 200)
    for x in data:
        h.insert(x, f"v{x}")
    h.validate()
    assert h.find_min() == min(data)
    assert h.traversal() == sorted(data)
    out = []
    while len(h):
        k, v = h.extract_min()
        assert v == f"v{k}"
        out.append(k)
        if len(out) % 37 == 0:
            h.validate()
    assert out == sorted(data)


@pytest.mark.parametrize("Heap", [BinomialHeap, FibonacciHeap])
def test_heap_decrease_key_delete_merge(Heap):
    rng = random.Random(9)
    h, handles, ref = Heap(), {}, {}
    for i in range(150):
        handles[i] = h.insert(rng.randint(100, 10_000), i)
        ref[i] = handles[i].key if hasattr(handles[i], "key") else None
    h.extract_min()  # force a consolidation so trees have structure
    live = {i: handles[i] for i in handles if h.search(handles[i].key)}
    for i in list(live)[:40]:
        nk = live[i].key - rng.randint(1, 50)
        h.decrease_key(live[i], nk)
    h.validate()
    for i in list(live)[40:60]:
        h.delete(live[i])
        live.pop(i)
    h.validate()
    expected = sorted(hd.key for i, hd in live.items() if i in live)
    got = h.traversal()
    assert len(got) == len(h)
    popped = [h.extract_min()[0] for _ in range(len(h))]
    assert popped == got
    with pytest.raises(ValueError):
        h2 = Heap(); e = h2.insert(5); h2.decrease_key(e, 9)
    a, b = Heap(), Heap()
    for x in [5, 1, 9]: a.insert(x)
    for x in [4, 0, 7]: b.insert(x)
    a.merge(b)
    a.validate()
    assert len(b) == 0 and a.traversal() == [0, 1, 4, 5, 7, 9] and a.find_min() == 0
    c = Heap(); c.merge(Heap()); assert len(c) == 0
    a.merge(c); assert len(a) == 6


def test_binomial_structure_matches_binary_representation():
    h = BinomialHeap()
    for i in range(13):
        h.insert(i)
    assert h.tree_orders() == [0, 2, 3]  # 13 = 1101b
