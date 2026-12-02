"""Vertex Cover: 2-approximation via maximal matching, plus exact brute force for comparison."""
from __future__ import annotations
from shared.algorithms import merge_sort as sorted_manual
from itertools import combinations


def _clean(edges):
    return [tuple(e) for e in edges if e[0] != e[1]]


def vertex_cover_2approx(edges):
    """Pick any uncovered edge, add BOTH endpoints, repeat. Returns (cover_set, matching_edges).

    The chosen edges form a matching M, any cover needs >= |M| vertices (one per matched edge) and we
    use 2|M|, hence |cover| <= 2 * OPT.
    """
    cover, matching = set(), []
    for u, v in _clean(edges):
        if u not in cover and v not in cover:
            cover.update((u, v))
            matching.append((u, v))
    return cover, matching


def is_vertex_cover(edges, cover) -> bool:
    return all(u in cover or v in cover for u, v in _clean(edges))


def exact_vertex_cover(edges, max_vertices: int = 18):
    """Smallest cover by trying subsets of increasing size (exponential: guarded)."""
    edges = _clean(edges)
    verts = sorted_manual({x for e in edges for x in e})
    if len(verts) > max_vertices:
        raise ValueError(f"exact search refused for {len(verts)} vertices (> {max_vertices})")
    for k in range(len(verts) + 1):
        for subset in combinations(verts, k):
            s = set(subset)
            if is_vertex_cover(edges, s):
                return s
    return set(verts)
