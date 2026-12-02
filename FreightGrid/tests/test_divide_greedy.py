import random
import pytest
from dsa_lab.divide_conquer import *
from dsa_lab.divide_conquer.convex_hull import cross
from dsa_lab.greedy import *


# ---------------- closest pair ----------------
@pytest.mark.parametrize("seed", range(12))
def test_closest_pair_matches_bruteforce(seed):
    r = random.Random(seed)
    pts = [(r.randint(0, 25), r.randint(0, 25)) for _ in range(r.randint(2, 120))]  # heavy duplicates / ties
    assert closest_pair(pts)[0] == pytest.approx(closest_pair_bruteforce(pts)[0])


def test_closest_pair_float_points_and_pair_distance():
    r = random.Random(1)
    pts = [(r.random(), r.random()) for _ in range(500)]
    d, (p, q) = closest_pair(pts)
    import math
    assert d == pytest.approx(math.dist(p, q)) and d == pytest.approx(closest_pair_bruteforce(pts)[0])


def test_closest_pair_edge_cases():
    assert closest_pair([(0, 0), (3, 4)])[0] == 5
    assert closest_pair([(1, 1), (1, 1), (5, 5)])[0] == 0
    assert closest_pair([(i, 0) for i in range(10)])[0] == 1          # collinear
    for bad in ([], [(0, 0)]):
        with pytest.raises(ValueError):
            closest_pair(bad)
        with pytest.raises(ValueError):
            closest_pair_bruteforce(bad)


# ---------------- convex hull ----------------
@pytest.mark.parametrize("seed", range(15))
def test_quickhull_equals_monotone_chain(seed):
    r = random.Random(seed)
    pts = [(r.randint(0, 20), r.randint(0, 20)) for _ in range(r.randint(0, 80))]
    assert convex_hull_quickhull(pts) == convex_hull_monotone(pts)


def test_hull_is_convex_ccw_and_contains_all_points():
    r = random.Random(4)
    pts = [(r.random(), r.random()) for _ in range(300)]
    h = convex_hull_quickhull(pts)
    m = len(h)
    assert all(cross(h[i], h[(i + 1) % m], h[(i + 2) % m]) > 0 for i in range(m))
    assert all(cross(h[i], h[(i + 1) % m], p) >= -1e-12 for i in range(m) for p in pts)


def test_hull_edge_cases():
    assert convex_hull_quickhull([]) == []
    assert convex_hull_quickhull([(1, 1)]) == [(1, 1)]
    assert convex_hull_quickhull([(1, 1), (1, 1)]) == [(1, 1)]
    assert convex_hull_quickhull([(0, 0), (2, 2)]) == [(0, 0), (2, 2)]
    assert convex_hull_quickhull([(0, 0), (1, 1), (2, 2), (3, 3)]) == [(0, 0), (3, 3)]          # collinear
    assert convex_hull_quickhull([(0, 0), (4, 0), (4, 4), (0, 4), (2, 2), (2, 0)]) == [(0, 0), (4, 0), (4, 4), (0, 4)]


# ---------------- binary search ----------------
def test_binary_search_variants():
    arr = list(range(0, 100, 2))
    for t in range(-1, 101):
        i, steps = binary_search(arr, t)
        assert (i == arr.index(t)) if t in arr else i == -1
        assert binary_search_recursive(arr, t) == i
        import bisect
        assert lower_bound(arr, t) == bisect.bisect_left(arr, t)
    assert binary_search([], 1) == (-1, 0) and binary_search_recursive([], 1) == -1 and lower_bound([], 1) == 0
    assert binary_search(arr, 98)[1] <= 7 and linear_search(arr, 98)[1] == 50 and linear_search([], 1) == (-1, 0)


# ---------------- Huffman ----------------
@pytest.mark.parametrize("text", ["", "a", "aaaa", "ab", "abracadabra", "the quick brown fox jumps over the lazy dog",
                                  "ünïcödé ✓ text 😀", "a" * 50 + "b" * 3 + "c"])
def test_huffman_round_trip(text):
    bits, codes, root = encode(text)
    assert decode(bits, codes) == text
    assert decode_with_tree(bits, root) == text
    assert set(bits) <= {"0", "1"}


def test_huffman_properties():
    text = "abracadabra"
    bits, codes, root = encode(text)
    cs = list(codes.values())
    assert not any(a != b and b.startswith(a) for a in cs for b in cs), "codes must be prefix free"
    assert len(codes["a"]) <= min(len(v) for k, v in codes.items() if k != "a")   # most frequent symbol is shortest
    assert len(bits) == 23                                                         # known optimum for 'abracadabra'
    stats = compression_stats(text, bits, codes)
    assert stats["entropy_bits_per_symbol"] <= stats["avg_code_length"] < stats["entropy_bits_per_symbol"] + 1


def test_huffman_edge_cases_and_errors():
    assert encode("") == ("", {}, None)
    assert build_huffman_tree({}) is None and build_codes(None) == {}
    assert encode("aaa")[1] == {"a": "0"}
    assert build_codes(build_huffman_tree({"x": 5, "y": 0})) == {"x": "0"}      # zero-frequency symbols ignored
    _, codes, root = encode("abc")
    with pytest.raises(ValueError):
        decode("2", codes)
    long_code = max(codes.values(), key=len)
    with pytest.raises(ValueError):
        decode(long_code[:-1], codes) if len(long_code) > 1 else (_ for _ in ()).throw(ValueError())
    assert decode("", codes) == "" and decode_with_tree("", None) == ""
    with pytest.raises(ValueError):
        decode_with_tree("0", None)
    assert tree_layout(None) == ([], [])
    nodes, edges = tree_layout(root)
    assert len(nodes) == 5 and len(edges) == 4


def test_huffman_deterministic():
    assert encode("mississippi river")[0] == encode("mississippi river")[0]


# ---------------- activity selection ----------------
@pytest.mark.parametrize("seed", range(15))
def test_activity_selection_is_optimal(seed):
    r = random.Random(seed)
    acts = [(s, s + r.randint(0, 6)) for s in (r.randint(0, 20) for _ in range(r.randint(0, 12)))]
    chosen = activity_selection(acts)
    assert is_compatible_set(acts, chosen)
    assert len(chosen) == max_activities_bruteforce(acts)


def test_activity_selection_examples_and_errors():
    assert activity_selection([]) == []
    assert activity_selection([(1, 4), (3, 5), (0, 6), (5, 7), (3, 9), (5, 9), (6, 10), (8, 11), (8, 12), (2, 14), (12, 16)]) == [0, 3, 7, 10]
    assert activity_selection([(0, 5), (5, 10)]) == [0, 1]   # touching endpoints are compatible
    assert activity_selection([(2, 2), (2, 2)]) == [0, 1] or len(activity_selection([(2, 2), (2, 2)])) >= 1
    with pytest.raises(ValueError):
        activity_selection([(5, 1)])
    with pytest.raises(ValueError):
        max_activities_bruteforce([(0, 1)] * 20)
