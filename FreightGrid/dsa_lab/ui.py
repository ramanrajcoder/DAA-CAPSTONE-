"""Streamlit interface for the DSA Laboratory. Exposes render_dsa_lab(); contains NO st.set_page_config and
NO separate app entry point, so the host FreightGrid app stays in control of the page."""
from __future__ import annotations

import math
import random
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from .data_structures import (Trie, BTree, BPlusTree, SkipList, SplayTree, BinomialHeap, FibonacciHeap, COMPLEXITY)
from . import randomized as rnd
from . import backtracking as bt
from . import approximation as apx
from . import divide_conquer as dc
from . import greedy as gr
from . import parallel as par
from . import analysis as an
from . import benchmarks as bm
from . import engineering as eng

SECTIONS = [
    "Advanced Data Structures", "Randomized Algorithms", "Backtracking", "Branch & Bound",
    "Approximation Algorithms", "Divide & Conquer", "Greedy Algorithms", "Huffman Encoding",
    "Parallel Processing", "MapReduce", "Complexity Analysis", "Amortized Analysis",
    "Cache-aware Algorithms", "Benchmark Dashboard", "Algorithm Engineering", "Real-World Use Cases (Theory)",
]


# ============================================================================ helpers
def _show(fig):
    st.pyplot(fig)
    plt.close(fig)


def _parse_ints(text: str) -> list[int]:
    return [int(x) for x in re.findall(r"-?\d+", text)]


def _parse_edges(text: str) -> list[tuple[int, int]]:
    return [(int(a), int(b)) for a, b in re.findall(r"(\d+)\s*[-,\s]\s*(\d+)", text.replace(";", "\n"))]


def _seed_widget(key: str, default: int = 42):
    c1, c2 = st.columns([1, 2])
    use = c1.checkbox("Fix random seed", value=True, key=f"{key}_use", help="Same seed => identical, reproducible experiment")
    val = c2.number_input("Seed", min_value=0, max_value=10**9, value=default, step=1, key=f"{key}_val", disabled=not use)
    return int(val) if use else None


def _random_points(n, seed, scale=100):
    r = random.Random(seed)
    return [(round(r.uniform(0, scale), 2), round(r.uniform(0, scale), 2)) for _ in range(n)]


def _line_chart_loglog(series: dict, xlabel="n", ylabel="seconds", title=""):
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, (xs, ys) in series.items():
        ax.plot(xs, ys, marker="o", label=label)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    return fig


def _draw_tour(points, tour, title=""):
    fig, ax = plt.subplots(figsize=(5, 5))
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    ax.scatter(xs, ys, s=60, zorder=3)
    for i, (x, y) in enumerate(points):
        ax.annotate(str(i), (x, y), textcoords="offset points", xytext=(5, 5))
    if tour and len(tour) > 1:
        order = list(tour) + [tour[0]]
        ax.plot([points[i][0] for i in order], [points[i][1] for i in order], "r-", alpha=0.7)
    ax.set_title(title); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    return fig


def _draw_graph(n, edges, cycle=None, highlight=None, title=""):
    ang = [2 * math.pi * i / max(n, 1) for i in range(n)]
    pos = [(math.cos(a), math.sin(a)) for a in ang]
    fig, ax = plt.subplots(figsize=(5, 5))
    for u, v in edges:
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="lightgray", zorder=1)
    for u, v in (highlight or []):
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="orange", lw=3, zorder=2)
    if cycle:
        order = list(cycle) + [cycle[0]]
        for a, b in zip(order, order[1:]):
            ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color="crimson", lw=2.5, zorder=2)
    ax.scatter([p[0] for p in pos], [p[1] for p in pos], s=350, color="white", edgecolor="black", zorder=3)
    for i, p in enumerate(pos):
        ax.text(p[0], p[1], str(i), ha="center", va="center", zorder=4)
    ax.set_title(title); ax.axis("off"); ax.set_aspect("equal")
    return fig


# ============================================================================ 1. data structures
_EXAMPLES = {
    "Trie": "car, card, care, cart, cat, dog, dot, dove",
    "B-Tree": "50, 20, 70, 10, 30, 60, 80, 25, 35, 65, 5, 15, 90, 95, 1, 2, 3",
    "B+ Tree": "50, 20, 70, 10, 30, 60, 80, 25, 35, 65, 5, 15, 90, 95, 1, 2, 3",
    "Skip List": "3, 6, 7, 9, 12, 17, 19, 21, 25, 26",
    "Splay Tree": "50, 20, 70, 10, 30, 60, 80",
    "Binomial Heap": "12, 7, 25, 3, 18, 9, 31, 4, 15, 22, 1",
    "Fibonacci Heap": "12, 7, 25, 3, 18, 9, 31, 4, 15, 22, 1",
}


def _build_ds(name: str, text: str, params: dict):
    handles = {}
    if name == "Trie":
        ds = Trie()
        for w in re.split(r"[,\s]+", text.strip()):
            if w:
                ds.insert(w)
        return ds, handles
    keys = _parse_ints(text)
    if name == "B-Tree":
        ds = BTree(params["t"])
    elif name == "B+ Tree":
        ds = BPlusTree(params["max_keys"])
    elif name == "Skip List":
        ds = SkipList(seed=params["seed"])
    elif name == "Splay Tree":
        ds = SplayTree()
    elif name == "Binomial Heap":
        ds = BinomialHeap()
    else:
        ds = FibonacciHeap()
    for k in keys:
        if name.endswith("Heap"):
            handles.setdefault(k, ds.insert(k, f"item-{k}"))  # handle of the first copy of k
        else:
            ds.insert(k)
    return ds, handles


def section_data_structures():
    st.header("Advanced Data Structures")
    st.caption("All seven structures are hand-written. Edit the dataset, search, or delete a key and the structure is rebuilt live.")
    name = st.selectbox("Structure", list(COMPLEXITY), key="dsa_ds_name")
    params = {}
    c1, c2 = st.columns(2)
    if name == "B-Tree":
        params["t"] = c1.slider("Minimum degree t (node holds t-1 … 2t-1 keys)", 2, 6, 2, key="dsa_ds_t")
    if name == "B+ Tree":
        params["max_keys"] = c1.slider("Max keys per node", 3, 8, 3, key="dsa_ds_mk")
    if name == "Skip List":
        params["seed"] = c1.number_input("Random seed (levels are random)", 0, 10**6, 7, key="dsa_ds_seed")
    text = st.text_input("Dataset (comma separated)", value=_EXAMPLES[name], key=f"dsa_ds_text_{name}")
    ds, handles = _build_ds(name, text, params)
    is_trie, is_heap = name == "Trie", name.endswith("Heap")
    parse = (lambda s: s.strip()) if is_trie else (lambda s: int(s.strip()))

    st.subheader("Display")
    st.code(ds.display(), language="text")
    st.write(f"**Traversal (sorted):** `{ds.traversal()}`   •   **size:** {len(ds)}")
    if name in ("B-Tree", "B+ Tree", "Splay Tree") or is_trie:
        st.write(f"**Height:** {ds.height()}")
    if name == "B+ Tree" and len(ds):
        lo, hi = st.slider("Range query (walks the leaf chain)", 0, 100, (20, 60), key="dsa_ds_range")
        st.write(f"`range_query({lo}, {hi})` → {ds.range_query(lo, hi)}")
    if is_trie:
        pre = st.text_input("Autocomplete prefix", "ca", key="dsa_ds_prefix")
        st.write(f"Words starting with **{pre}**: {ds.autocomplete(pre)}")
    if is_heap and len(ds):
        st.write(f"**find_min:** {ds.find_min()}")

    st.subheader("Operations")
    q1, q2 = st.columns(2)
    sk = q1.text_input("Search key", key=f"dsa_ds_search_{name}")
    if sk.strip():
        try:
            if name == "Splay Tree":
                before = ds.root_key()
            found = ds.search(parse(sk))
            msg = f"search({sk}) → **{found}**"
            if name == "Splay Tree":
                msg += f"  (root was {before}, is now {ds.root_key()}: the accessed node is splayed to the top)"
            st.info(msg)
        except ValueError:
            st.warning("Enter an integer key.")
    dk = q2.text_input("Delete key", key=f"dsa_ds_delete_{name}")
    if dk.strip():
        try:
            k = parse(dk)
            if is_heap:
                ok = k in handles
                if ok:
                    ds.delete(handles[k])
            else:
                ok = ds.delete(k)
            st.info(f"delete({dk}) → **{ok}**")
            if ok:
                st.code(ds.display(), language="text")
        except ValueError:
            st.warning("Enter an integer key.")

    st.subheader("Complexity")
    row = COMPLEXITY[name]
    st.table(pd.DataFrame({"Operation": ["Insert", "Search", "Delete", "Space"],
                           "Complexity": [row["insert"], row["search"], row["delete"], row["space"]]}).set_index("Operation"))
    st.caption(row["notes"])

    st.subheader("Performance comparison (measured now)")
    n = st.select_slider("Keys per run", [500, 1000, 2000, 4000, 8000], value=2000, key="dsa_ds_perf_n")
    if st.button("Run comparison of all structures", key="dsa_ds_perf_btn"):
        names = [s for s in bm.SUITES if bm.SUITES[s].category == "Advanced Data Structures"]
        rows = bm.run_benchmarks(names, sizes=[n], repeats=3, seed=1)
        df = pd.DataFrame(rows)[["algorithm", "n", "median_s", "min_s", "max_s"]].sort_values("median_s")
        st.dataframe(df, hide_index=True)
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.barh(df["algorithm"], df["median_s"] * 1000)
        ax.set_xlabel("median ms"); ax.invert_yaxis()
        _show(fig)
        st.caption("Pure-Python structures are compared with each other; heapq is C-accelerated, so its constant factor is not comparable.")


# ============================================================================ 2. randomized
def section_randomized():
    st.header("Randomized Algorithms")
    seed = _seed_widget("dsa_rnd")
    t1, t2, t3, t4 = st.tabs(["QuickSort / QuickSelect", "Karger Min-Cut", "Monte Carlo vs Las Vegas", "Universal Hashing"])

    with t1:
        st.markdown("""**Randomness:** the pivot is chosen uniformly at random, so no fixed input is a worst case.
**Expected runtime:** ~2·n·ln n comparisons (QuickSort), ≤ 4n comparisons (QuickSelect); worst case O(n²) happens with vanishing probability.
**Type:** *Las Vegas* - the output is always correct, only the running time is random.""")
        n = st.slider("n", 100, 5000, 1000, step=100, key="dsa_rq_n")
        kind = st.selectbox("Input order", ["random", "already sorted", "reverse sorted", "many duplicates"], key="dsa_rq_kind")
        r = random.Random(seed)
        data = {"random": lambda: [r.randint(0, 10 * n) for _ in range(n)], "already sorted": lambda: list(range(n)),
                "reverse sorted": lambda: list(range(n, 0, -1)), "many duplicates": lambda: [r.randint(0, 9) for _ in range(n)]}[kind]()
        runs = [rnd.randomized_quicksort_stats(data, seed=(seed or 0) + i)[1] for i in range(40)]
        ok = rnd.randomized_quicksort(data, seed=seed) == sorted(data)
        c = st.columns(4)
        c[0].metric("Correct?", "yes" if ok else "NO")
        c[1].metric("Mean comparisons", f"{np.mean(runs):,.0f}")
        c[2].metric("Min / max", f"{min(runs):,} / {max(runs):,}")
        c[3].metric("2 n ln n", f"{2 * n * math.log(n):,.0f}")
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.hist(runs, bins=12); ax.set_xlabel("comparisons over 40 runs"); ax.set_ylabel("runs")
        _show(fig)
        k = st.slider("QuickSelect: k-th smallest (0-indexed)", 0, n - 1, n // 2, key="dsa_rq_k")
        val, cmp_ = rnd.randomized_quickselect_stats(data, k, seed=seed)
        st.write(f"QuickSelect → **{val}** using {cmp_:,} comparisons (matches sorted(data)[k]: **{val == sorted(data)[k]}**)")

    with t2:
        st.markdown("""**Karger's algorithm** contracts random edges until two super-vertices remain; the edges between them form a cut.
One trial finds a *specific* minimum cut with probability **≥ 2/(n(n-1))**, so it is a *Monte Carlo* algorithm (may return a non-minimum cut).
Repeating ⌈n²/2·ln n⌉ trials makes the failure probability ≤ 1/n.""")
        g = st.selectbox("Graph", ["Two cliques joined by 2 bridges", "Random connected graph"], key="dsa_k_graph")
        if g.startswith("Two"):
            k = st.slider("Clique size", 3, 7, 5, key="dsa_k_size")
            n, edges = rnd.two_cliques_graph(k, 2)
        else:
            n = st.slider("Vertices", 4, 14, 10, key="dsa_k_n")
            edges = rnd.random_connected_graph(n, n, seed)
        exact = rnd.exact_min_cut_bruteforce(n, edges) if n <= 16 else None
        trials = st.slider("Trials per Karger run", 1, 200, 30, key="dsa_k_trials")
        res = rnd.karger_min_cut(n, edges, trials=trials, seed=seed)
        c = st.columns(3)
        c[0].metric("Karger best cut", res["cut_size"])
        c[1].metric("Exact min cut (brute force)", exact)
        c[2].metric("Success prob. / trial ≥", f"{rnd.success_probability_lower_bound(n):.4f}")
        _show(_draw_graph(n, edges, highlight=res["cut_edges"], title="Orange edges = cut found"))
        sizes = res["cut_sizes_per_trial"]
        emp = sum(1 for s in sizes if s == exact) / len(sizes) if exact is not None else None
        st.write(f"Fraction of the {len(sizes)} trials that hit the true minimum: **{emp:.2f}**" if emp is not None else "")
        st.caption(f"Trials needed for failure probability 1%: {rnd.trials_for_failure_probability(n, 0.01):,}")

    with t3:
        st.markdown("""|  | Monte Carlo | Las Vegas |
|---|---|---|
| Answer | may be **wrong** | always **correct** |
| Running time | fixed / bounded | **random** |
| Example here | k probes, may fail | probe until success |
| Other examples | Karger, Miller-Rabin | randomized QuickSort/QuickSelect |""")
        k = st.slider("Monte Carlo probes k", 1, 8, 3, key="dsa_mc_k")
        out = rnd.compare_monte_carlo_las_vegas(n=1000, trials=2000, k=k, seed=seed)
        c = st.columns(4)
        c[0].metric("MC error rate (measured)", f"{out['monte_carlo_error_rate']:.3f}")
        c[1].metric("MC error (theory 0.5^k)", f"{out['monte_carlo_theoretical_error']:.3f}")
        c[2].metric("LV mean probes", f"{out['las_vegas_mean_probes']:.2f}")
        c[3].metric("LV expected (theory)", "2.00")
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.hist(out["las_vegas_probe_samples"], bins=range(1, 16)); ax.set_xlabel("Las Vegas probes needed"); ax.set_ylabel("runs")
        _show(fig)
        raw = st.text_input("Miller-Rabin (Monte Carlo primality): test n =", "1000000007", key="dsa_mr_n")
        rounds = st.slider("Rounds", 1, 20, 8, key="dsa_mr_r")
        if raw.strip().isdigit():
            n_test = int(raw)
            st.write(f"`miller_rabin({n_test}, rounds={rounds})` → **{'probably prime' if rnd.miller_rabin(n_test, rounds, seed) else 'composite (certain)'}**; "
                     f"error probability for a 'prime' answer ≤ 4^-{rounds} = {4.0 ** -rounds:.2e}")
        else:
            st.warning("Enter a non-negative integer.")

    with t4:
        st.markdown("""**Universal hashing:** pick h(x) = ((a·x + b) mod p) mod m with random a, b. For **any** two distinct keys
Pr[h(x) = h(y)] ≤ 1/m, so no adversary can pre-compute a bad key set. Expected chain length is n/m.""")
        m = st.slider("Buckets m", 8, 128, 64, step=8, key="dsa_uh_m")
        res = rnd.collision_experiment(m=m, n_keys=m, trials=200, seed=seed)
        c = st.columns(3)
        c[0].metric("Fixed hash x mod m: longest chain", res["fixed_hash_max_chain"])
        c[1].metric("Universal: mean longest chain", f"{res['universal_mean_max_chain']:.2f}")
        c[2].metric("Universal: worst seen", res["universal_worst_max_chain"])
        st.caption("Keys are all multiples of m (adversarial for x mod m).")
        pc = rnd.empirical_pair_collision_probability(12345, 98765, m, trials=5000, seed=seed)
        st.write(f"Empirical Pr[h(12345) = h(98765)] = **{pc:.4f}** vs bound 1/m = **{1 / m:.4f}**")


# ============================================================================ 3. backtracking
def _draw_board(board):
    n = len(board)
    fig, ax = plt.subplots(figsize=(4, 4))
    grid = np.add.outer(range(n), range(n)) % 2
    ax.imshow(grid, cmap="Greys", alpha=0.25)
    ax.scatter(board, range(n), marker="*", s=max(60, 1400 // max(n, 1)), color="crimson", zorder=3)
    ax.set_xticks(range(n)); ax.set_yticks(range(n)); ax.set_xlabel("column"); ax.set_ylabel("row")
    return fig


def section_backtracking():
    st.header("Backtracking")
    t1, t2 = st.tabs(["N-Queens", "Hamiltonian Cycle"])
    with t1:
        st.markdown("Place n queens so none attack each other. Backtracking **abandons a partial board the moment it conflicts** "
                    "(pruning), instead of testing all n^n placements.")
        n = st.slider("Board size n", 1, 10, 6, key="dsa_nq_n")
        t0 = time.perf_counter()
        sols, nodes = bt.n_queens_with_stats(n)
        dt = time.perf_counter() - t0
        c = st.columns(4)
        c[0].metric("Solutions", len(sols)); c[1].metric("Known count", bt.KNOWN_COUNTS.get(n, "?"))
        c[2].metric("Nodes explored", f"{nodes:,}"); c[3].metric("Time", f"{dt * 1000:.1f} ms")
        st.caption(f"Brute force would examine {n ** n:,} placements.")
        if sols:
            i = st.slider("Solution #", 1, len(sols), 1, key="dsa_nq_i") if len(sols) > 1 else 1
            board = sols[i - 1]
            c1, c2 = st.columns(2)
            with c1:
                _show(_draw_board(board))
            c2.code(bt.render_board(board)); c2.write(f"Valid: **{bt.is_valid_solution(board)}**  •  rows→cols: `{board}`")
        else:
            st.warning(f"No solution exists for n = {n}.")
    with t2:
        st.markdown("A **Hamiltonian cycle** visits every vertex exactly once and returns to the start. Backtracking extends a path one vertex at a time "
                    "and retreats on dead ends. The problem is NP-complete.")
        preset = st.selectbox("Example", ["Pentagon + chord (has a cycle)", "Star-like graph (no cycle)", "Custom"], key="dsa_hc_preset")
        presets = {"Pentagon + chord (has a cycle)": (5, "0-1, 1-2, 2-3, 3-4, 4-0, 0-2"), "Star-like graph (no cycle)": (6, "0-1, 0-2, 0-3, 0-4, 0-5, 1-2"),
                   "Custom": (6, "0-1, 1-2, 2-3, 3-4, 4-5, 5-0, 0-3")}
        dn, de = presets[preset]
        n = st.number_input("Vertices", 1, 12, dn, key=f"dsa_hc_n_{preset}")
        text = st.text_input("Edges (u-v, comma separated)", de, key=f"dsa_hc_e_{preset}")
        try:
            edges = _parse_edges(text)
            adj = bt.adjacency_from_edges(int(n), edges)
            cyc, nodes = bt.hamiltonian_cycle_with_stats(adj)
            st.write(f"Result: **{cyc if cyc else 'no Hamiltonian cycle'}**  •  nodes explored: {nodes:,}  •  distinct cycles: {bt.count_hamiltonian_cycles(adj) if n <= 10 else 'n/a'}")
            _show(_draw_graph(int(n), edges, cycle=cyc, title="Red = Hamiltonian cycle"))
        except ValueError as e:
            st.error(str(e))


# ============================================================================ 4. branch & bound
def section_branch_bound():
    st.header("Branch & Bound")
    st.markdown("""Branch & Bound explores the same search tree as brute force but computes a **lower bound** on every partial solution.
If *bound ≥ best complete tour found so far*, the whole subtree is discarded (pruned).  
Problem shown: shortest closed tour through n points (distance only). **Bound used:** length so far + the cheapest outgoing edge of every city still to be left.""")
    c1, c2 = st.columns(2)
    n = c1.slider("Cities", 4, 11, 8, key="dsa_bb_n")
    seed = _seed_widget("dsa_bb", 3)
    pts = _random_points(n, seed)
    dist = bt.distance_matrix(pts)
    t0 = time.perf_counter(); res = bt.branch_and_bound_tsp(dist); t_bb = time.perf_counter() - t0
    cols = st.columns(4)
    cols[0].metric("Optimal length", f"{res['length']:.2f}"); cols[1].metric("B&B nodes", f"{res['nodes_explored']:,}")
    cols[2].metric("Subtrees pruned", f"{res['nodes_pruned']:,}"); cols[3].metric("B&B time", f"{t_bb * 1000:.1f} ms")
    if n <= 9:
        t0 = time.perf_counter(); tour, length, nodes = bt.brute_force_tsp(dist); t_bf = time.perf_counter() - t0
        st.write(f"Brute force: length **{length:.2f}**, **{nodes:,}** nodes, {t_bf * 1000:.1f} ms → "
                 f"B&B visited **{res['nodes_explored'] / nodes:.1%}** of the nodes. Same optimum: **{math.isclose(length, res['length'])}**")
    else:
        st.info("Brute force is disabled above 9 cities ((n-1)! tours would freeze the app); B&B still finishes.")
    _show(_draw_tour(pts, res["tour"], f"Optimal tour, length {res['length']:.2f}"))


# ============================================================================ 5. approximation
def section_approximation():
    st.header("Approximation Algorithms")
    st.markdown("""For NP-hard problems exact algorithms take exponential time. An **α-approximation** runs in polynomial time and guarantees
a solution within factor α of optimal. Exact search below is deliberately capped.""")
    t1, t2, t3 = st.tabs(["Vertex Cover (ratio 2)", "Set Cover (ratio ln n)", "TSP (ratio 2, metric)"])
    with t1:
        text = st.text_input("Edges", "0-1, 0-2, 1-3, 2-3, 3-4, 4-5, 3-5, 5-6", key="dsa_vc_e")
        edges = _parse_edges(text)
        cover, matching = apx.vertex_cover_2approx(edges)
        opt = apx.exact_vertex_cover(edges) if len({x for e in edges for x in e}) <= 16 else None
        c = st.columns(3)
        c[0].metric("Approx cover size", len(cover)); c[1].metric("Optimal size", len(opt) if opt is not None else "n/a")
        c[2].metric("Ratio", f"{len(cover) / len(opt):.2f}" if opt else "n/a")
        st.write(f"Cover: `{sorted(cover)}`  •  matching edges chosen: `{matching}`  •  valid cover: **{apx.is_vertex_cover(edges, cover)}**")
        n = max((max(e) for e in edges), default=-1) + 1
        _show(_draw_graph(n, edges, highlight=matching, title="Orange = matching edges (both endpoints taken)"))
        st.caption("Why ratio 2: the matched edges share no vertices, so any cover needs ≥ |M| vertices; we take 2|M|.")
    with t2:
        st.markdown("One subset per line, numbers separated by spaces/commas. Universe = 1..N.")
        N = st.slider("Universe size N", 4, 20, 12, key="dsa_sc_N")
        default = "1 2 3 4 5 6\n5 6 7 8\n1 4 7 10\n2 5 8 11\n3 6 9 12\n9 10 11 12\n1 2 3\n4 5 6 7 8"
        lines = st.text_area("Subsets", default, key="dsa_sc_txt").splitlines()
        subsets = [set(_parse_ints(l)) for l in lines if l.strip()]
        universe = set(range(1, N + 1))
        try:
            chosen = apx.greedy_set_cover(universe, subsets)
            opt = apx.exact_set_cover(universe, subsets) if len(subsets) <= 16 else None
            d = max(len(s) for s in subsets)
            c = st.columns(3)
            c[0].metric("Greedy picks", len(chosen)); c[1].metric("Optimal picks", len(opt) if opt else "n/a")
            c[2].metric("Guarantee H(d)", f"{apx.harmonic_bound(d):.2f}×")
            st.write(f"Greedy chose subsets #{[i + 1 for i in chosen]}; valid: **{apx.is_set_cover(universe, subsets, chosen)}**")
        except ValueError as e:
            st.error(f"{e}")
        k = st.slider("Adversarial family size k (greedy ≈ k picks, optimal = 2)", 2, 7, 4, key="dsa_sc_k")
        u, s = apx.greedy_worst_case_instance(k)
        st.write(f"On the worst-case family: greedy = **{len(apx.greedy_set_cover(u, s))}** picks, optimal = **2**.")
    with t3:
        n = st.slider("Cities", 4, 9, 7, key="dsa_tsp_n")
        seed = _seed_widget("dsa_tsp", 5)
        pts = _random_points(n, seed)
        t_m, l_m = apx.mst_2approx_tsp(pts); t_n, l_n = apx.nearest_neighbor_tsp(pts); t_e, l_e = apx.exact_tsp(pts)
        _, mst_w = apx.minimum_spanning_tree(bt.distance_matrix(pts))
        df = pd.DataFrame({"Method": ["MST 2-approximation", "Nearest neighbour (heuristic)", "Exact (brute force)"],
                           "Length": [l_m, l_n, l_e], "Ratio to optimal": [l_m / l_e, l_n / l_e, 1.0]})
        st.dataframe(df, hide_index=True)
        st.caption(f"Guarantee check: MST tour {l_m:.2f} ≤ 2·MST weight {2 * mst_w:.2f} ≤ 2·OPT {2 * l_e:.2f}. Nearest neighbour has no constant-factor guarantee.")
        _show(_draw_tour(pts, t_m, "MST preorder tour"))
        st.subheader("Why exact search is expensive")
        ns = [5, 8, 10, 12, 15, 20, 25]
        st.dataframe(pd.DataFrame({"n": ns, "(n-1)! tours": [f"{apx.tours_to_check(k):.3e}" for k in ns],
                                   "time at 10⁹ tours/s": [an.ops_to_time(float(apx.tours_to_check(k))) for k in ns]}), hide_index=True)


# ============================================================================ 6. divide & conquer
def section_divide_conquer():
    st.header("Divide & Conquer")
    t1, t2, t3 = st.tabs(["Closest Pair", "Convex Hull", "Binary Search"])
    with t1:
        st.markdown("Split by x, solve both halves, then check a **strip** around the dividing line. Recurrence **T(n) = 2T(n/2) + O(n)** → **O(n log n)** versus O(n²) brute force.")
        n = st.slider("Points", 2, 300, 60, key="dsa_cp_n")
        seed = _seed_widget("dsa_cp", 1)
        pts = _random_points(n, seed)
        t0 = time.perf_counter(); d, (p, q) = dc.closest_pair(pts); t1_ = time.perf_counter() - t0
        t0 = time.perf_counter(); d2, _ = dc.closest_pair_bruteforce(pts); t2_ = time.perf_counter() - t0
        st.write(f"Closest pair: **{p} – {q}**, distance **{d:.4f}**  •  matches brute force: **{math.isclose(d, d2)}**  •  D&C {t1_ * 1000:.2f} ms vs brute {t2_ * 1000:.2f} ms")
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(*zip(*pts), s=20); ax.plot([p[0], q[0]], [p[1], q[1]], "r-", lw=2); ax.scatter(*zip(p, q), color="red", s=60, zorder=3)
        ax.set_aspect("equal"); _show(fig)
    with t2:
        st.markdown("**QuickHull** is divide & conquer: split by the line through the leftmost and rightmost points, find the farthest point from each edge, recurse on the outside regions. Expected O(n log n), worst case O(n²).")
        n = st.slider("Points", 3, 300, 80, key="dsa_ch_n")
        seed = _seed_widget("dsa_ch", 2)
        pts = _random_points(n, seed)
        hull = dc.convex_hull_quickhull(pts)
        ref = dc.convex_hull_monotone(pts)
        st.write(f"Hull has **{len(hull)}** vertices; agrees with independent monotone-chain implementation: **{hull == ref}**")
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(*zip(*pts), s=14)
        closed = hull + [hull[0]]
        ax.plot(*zip(*closed), "r-", lw=2); ax.set_aspect("equal"); _show(fig)
    with t3:
        st.markdown("Binary search: **T(n) = T(n/2) + O(1) → O(log n)** (Master theorem case 2). Needs sorted input.")
        n = st.select_slider("Array size", [10, 100, 1000, 10_000, 100_000, 1_000_000], 10_000, key="dsa_bs_n")
        arr = list(range(0, 2 * n, 2))
        target = st.number_input("Target", 0, 2 * n, 2 * n - 2, key="dsa_bs_t")
        i, steps = dc.binary_search(arr, int(target)); j, lsteps = dc.linear_search(arr, int(target))
        c = st.columns(3)
        c[0].metric("Binary steps", steps); c[1].metric("Linear steps", f"{lsteps:,}"); c[2].metric("⌈log₂ n⌉ + 1", math.ceil(math.log2(n)) + 1)
        st.write(f"Found at index **{i}**" if i >= 0 else "Not found")


# ============================================================================ 7-8. greedy / huffman
def section_greedy():
    st.header("Greedy Algorithms: Activity Selection")
    st.markdown("**Greedy choice:** always take the compatible activity that **finishes earliest**. An exchange argument proves this is optimal: "
                "any optimal schedule can swap its first activity for the earliest-finishing one without losing size. Time: O(n log n) for the sort.")
    default = "1,4\n3,5\n0,6\n5,7\n3,9\n5,9\n6,10\n8,11\n8,12\n2,14\n12,16"
    text = st.text_area("Activities (start,finish) one per line", default, key="dsa_as_txt")
    acts = [tuple(_parse_ints(l)[:2]) for l in text.splitlines() if len(_parse_ints(l)) >= 2]
    try:
        chosen = gr.activity_selection(acts)
    except ValueError as e:
        st.error(str(e)); return
    st.write(f"Selected **{len(chosen)}** of {len(acts)} activities: {[acts[i] for i in chosen]}  •  compatible: **{gr.is_compatible_set(acts, chosen)}**")
    if len(acts) <= 14:
        st.caption(f"Brute-force optimum: {gr.max_activities_bruteforce(acts)} (greedy matches).")
    fig, ax = plt.subplots(figsize=(7, 0.4 * max(len(acts), 3) + 1))
    cs = set(chosen)
    for y, (s, f) in enumerate(acts):
        ax.barh(y, f - s, left=s, color="seagreen" if y in cs else "lightgray", edgecolor="black")
        ax.text(s, y, f" #{y}", va="center", fontsize=8)
    ax.set_xlabel("time"); ax.set_ylabel("activity"); ax.invert_yaxis(); _show(fig)


def section_huffman():
    st.header("Huffman Encoding")
    st.markdown("Greedy: repeatedly merge the two least-frequent nodes. Frequent symbols get short **prefix-free** codes. Time O(n + σ log σ) for σ distinct symbols.")
    text = st.text_area("Text to encode", "ABRACADABRA ALAKAZAM", key="dsa_hf_txt")
    if not text:
        st.info("Enter some text."); return
    bits, codes, root = gr.encode(text)
    stats = gr.compression_stats(text, bits, codes)
    c = st.columns(4)
    c[0].metric("Original (8-bit)", f"{stats['original_bits']:,} bits"); c[1].metric("Encoded", f"{stats['encoded_bits']:,} bits")
    c[2].metric("Ratio", f"{stats['ratio']:.2%}"); c[3].metric("Entropy bound", f"{stats['entropy_bits_per_symbol']:.3f} b/sym")
    freq = pd.Series(list(text)).value_counts()
    df = pd.DataFrame({"symbol": [repr(k) for k in codes], "frequency": [int(freq[k]) for k in codes], "code": list(codes.values())})
    st.dataframe(df.sort_values(["frequency", "symbol"], ascending=[False, True]), hide_index=True)
    nodes, edges = gr.tree_layout(root)
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * sum(1 for n in nodes if n[3])), 4))
    for x1, y1, x2, y2, bit in edges:
        ax.plot([x1, x2], [y1, y2], color="gray", zorder=1)
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, bit, color="crimson", fontsize=9, ha="center", backgroundcolor="white")
    for x, y, label, leaf in nodes:
        ax.scatter([x], [y], s=900 if leaf else 500, color="#cfe8cf" if leaf else "#d6e4ff", edgecolor="black", zorder=2)
        ax.text(x, y, label, ha="center", va="center", fontsize=7, zorder=3)
    ax.axis("off"); ax.set_title("Huffman tree (left = 0, right = 1)"); _show(fig)
    st.text_area("Encoded bitstring", bits, height=100, key="dsa_hf_bits")
    decoded = gr.decode(bits, codes)
    st.success(f"Decoded text matches original: {decoded == text}") if decoded == text else st.error("Round trip failed")
    custom = st.text_input("Decode your own bitstring with this table", "", key="dsa_hf_custom")
    if custom:
        try:
            st.write(f"→ `{gr.decode(custom, codes)}`")
        except ValueError as e:
            st.warning(str(e))


# ============================================================================ 9-10. parallel / mapreduce
def section_parallel():
    st.header("Parallel Processing")
    st.dataframe(pd.DataFrame({"Model": list(par.MODELS), "Description": list(par.MODELS.values())}), hide_index=True)
    st.subheader("Speedup laws")
    p = st.slider("Parallel fraction p of the program", 0.0, 1.0, 0.9, 0.01, key="dsa_par_p")
    ws = [1, 2, 4, 8, 16, 32, 64]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(ws, [par.amdahl_speedup(p, w) for w in ws], marker="o", label="Amdahl (fixed size)")
    ax.plot(ws, [par.gustafson_speedup(p, w) for w in ws], marker="s", label="Gustafson (scaled size)")
    ax.plot(ws, ws, "--", color="gray", label="ideal"); ax.set_xscale("log", base=2); ax.set_xlabel("workers"); ax.set_ylabel("speedup"); ax.legend()
    _show(fig)
    st.caption(f"Amdahl limit as workers → ∞: **{1 / (1 - p):.1f}×**" if p < 1 else "p = 1: no serial part.")
    st.subheader("Overhead decides whether parallelism pays")
    ov = st.slider("Per-run start-up overhead (ms)", 0, 500, 100, key="dsa_par_ov")
    works = [0.01, 0.05, 0.1, 0.5, 1, 5, 10]
    st.dataframe(pd.DataFrame({"sequential work (s)": works,
                               "speedup with 4 workers": [round(par.speedup_with_overhead(w, 4, ov / 1000, p), 2) for w in works]}), hide_index=True)
    st.subheader("Live experiment: chunk-based processing of synthetic shipments")
    st.caption("Records hold only lane, weight (kg), volume (m³) and priority; each chunk is summarised by a separate process, then merged. Run on a machine with several cores for a real speedup.")
    c = st.columns(3)
    n = c[0].select_slider("Shipments", [1000, 5000, 20000, 50000, 100000], 20000, key="dsa_par_n")
    w = c[1].selectbox("Worker processes", [2, 4, 8], key="dsa_par_w")
    wf = c[2].select_slider("Per-record CPU work", [0, 10, 50, 200], 50, key="dsa_par_wf")
    st.write(f"Detected CPU cores: **{par.cpu_count()}**")
    live = st.session_state.get("dsa_lab_shipments")
    use_live = st.checkbox(f"Use the {len(live)} live FreightGrid shipments instead of synthetic ones", value=False,
                           key="dsa_par_live") if live else False
    if st.button("Run sequential vs parallel", key="dsa_par_btn"):
        if use_live:
            from shared.schemas import to_dsa_lab_records
            data = to_dsa_lab_records(live)
            t0 = time.perf_counter(); seq, sc = par.process_sequential(data, wf); ts = time.perf_counter() - t0
            t0 = time.perf_counter(); pr, pc = par.process_parallel(data, w, wf); tp = time.perf_counter() - t0
            r = dict(sequential_s=ts, parallel_s=tp, speedup=ts / tp if tp > 0 else float("inf"),
                     identical=(seq == pr and sc == pc))
        else:
            r = par.compare_sequential_parallel(n, w, wf, seed=42)
        c = st.columns(4)
        c[0].metric("Sequential", f"{r['sequential_s']:.3f} s"); c[1].metric(f"{w} processes", f"{r['parallel_s']:.3f} s")
        c[2].metric("Speedup", f"{r['speedup']:.2f}×"); c[3].metric("Results identical", str(r["identical"]))
        st.info("Speedup < 1× means start-up, pickling and merge overhead exceeded the saved compute: raise the shipment count or per-record work." if r["speedup"] < 1
                else "Parallel won because per-chunk compute outweighed the fixed overhead.")
        sample = par.generate_shipments(5, 42)
        st.write("Sample records:"); st.dataframe(pd.DataFrame(sample), hide_index=True)


def section_mapreduce():
    st.header("MapReduce: Word Count")
    st.markdown("**map** each line to `(word, 1)` pairs → **shuffle** groups values by key → **reduce** sums each group. "
                "An optional **combiner** pre-aggregates inside each mapper to shrink the shuffle.")
    default = "the quick brown fox\njumps over the lazy dog\nthe dog barks and the fox runs"
    text = st.text_area("Input text (one record per line)", default, key="dsa_mr_txt")
    workers = st.selectbox("Workers (map phase)", [1, 2, 3], key="dsa_mr_w")
    comb = st.checkbox("Use combiner", True, key="dsa_mr_comb")
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        st.info("Enter text."); return
    result, stages = par.word_count_mapreduce(lines, workers=workers, use_combiner=comb, return_stages=True)
    truth = par.word_count_sequential(lines)
    st.success(f"MapReduce result equals a plain Counter: {result == truth}")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**1. Map output per worker**")
        for i, part in enumerate(stages["map_output"]):
            st.caption(f"worker {i}"); st.json({k: v for k, v in list(part.items())[:8]}, expanded=False)
    with c2:
        st.markdown("**2. Shuffle (key → values)**"); st.json(dict(list(stages["shuffle"].items())[:12]), expanded=False)
    with c3:
        st.markdown("**3. Reduce output**"); st.json(dict(sorted(result.items(), key=lambda kv: -kv[1])[:12]), expanded=False)
    top = sorted(result.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    fig, ax = plt.subplots(figsize=(6, 3)); ax.bar([k for k, _ in top], [v for _, v in top]); plt.setp(ax.get_xticklabels(), rotation=45)
    _show(fig)
    st.subheader("Sequential vs parallel on a larger synthetic corpus")
    n = st.select_slider("Lines", [1000, 5000, 20000, 50000], 20000, key="dsa_mr_n")
    if st.button("Time Counter vs MapReduce(1) vs MapReduce(2 processes)", key="dsa_mr_btn"):
        rows = bm.run_benchmarks(["Word count (Counter, sequential)", "Word count (MapReduce, 1 worker)", "Word count (MapReduce, 2 processes)"], sizes=[n], repeats=3, seed=1)
        st.dataframe(pd.DataFrame(rows)[["algorithm", "n", "median_s", "min_s", "max_s"]], hide_index=True)
        st.caption("Process start-up and pickling are inside the timing on purpose: this is what 'parallel overhead' looks like.")


# ============================================================================ 11. complexity analysis
def section_complexity():
    st.header("Complexity Analysis")
    t1, t2, t3, t4, t5 = st.tabs(["Growth of functions", "Asymptotic notation", "Recurrences & Master Theorem", "Complexity classes", "Theory vs measurement"])
    with t1:
        nmax = st.slider("n up to", 5, 100, 30, key="dsa_gr_n")
        ns = list(range(1, nmax + 1))
        names = st.multiselect("Functions", list(an.MODELS), default=["O(log n)", "O(n)", "O(n log n)", "O(n^2)", "O(2^n)"], key="dsa_gr_names")
        tab = an.growth_table(ns, names)
        fig, ax = plt.subplots(figsize=(7, 4))
        for k, v in tab.items():
            ax.plot(ns, v, label=k)
        ax.set_yscale("log"); ax.set_xlabel("n"); ax.set_ylabel("operations (log scale)"); ax.legend(); ax.grid(alpha=0.3); _show(fig)
        sizes = [10, 20, 50, 100, 1000]
        st.markdown("**At a nominal 10⁹ simple operations per second:**")
        st.dataframe(pd.DataFrame({"n": sizes, **{k: [an.ops_to_time(an.MODELS[k](n)) for n in sizes] for k in ["O(n)", "O(n log n)", "O(n^2)", "O(2^n)", "O(n!)"]}}), hide_index=True)
    with t2:
        for k, v in an.NOTATIONS.items():
            st.markdown(f"- **{k}** - {v}")
        st.markdown("**Try it:** is f(n) = 3n² + 10n + 5 in Θ(n²)? Choose constants and an n₀; the check scans n₀ … 10 000 (evidence, not a proof).")
        c = st.columns(3)
        c1 = c[0].number_input("c₁ (lower)", 0.1, 10.0, 3.0, key="dsa_as_c1")
        c2 = c[1].number_input("c₂ (upper)", 0.1, 50.0, 4.0, key="dsa_as_c2")
        n0 = c[2].number_input("n₀", 1, 1000, 12, key="dsa_as_n0")
        f = lambda n: 3 * n * n + 10 * n + 5
        g = lambda n: n * n
        st.write(f"f ≥ c₁·g: **{an.check_big_omega(f, g, c1, int(n0))}**  •  f ≤ c₂·g: **{an.check_big_o(f, g, c2, int(n0))}**  →  Θ(n²) holds with these constants: **{an.check_big_theta(f, g, c1, c2, int(n0))}**")
    with t3:
        st.markdown("**Master theorem:** T(n) = a·T(n/b) + Θ(nᶜ logᵏ n)")
        ex = st.selectbox("Classic recurrences", list(an.EXAMPLES), key="dsa_mt_ex")
        a0, b0, c0, k0 = an.EXAMPLES[ex]
        c = st.columns(4)
        a = c[0].number_input("a", 1.0, 20.0, float(a0), key=f"dsa_mt_a_{ex}"); b = c[1].number_input("b", 1.01, 20.0, float(b0), key=f"dsa_mt_b_{ex}")
        cc = c[2].number_input("c (exponent of n)", 0.0, 10.0, float(c0), key=f"dsa_mt_c_{ex}"); k = c[3].number_input("k (exponent of log n)", -2.0, 5.0, float(k0), key=f"dsa_mt_k_{ex}")
        res = an.solve_master(a, b, cc, k)
        st.success(f"{res.case}: **T(n) = {res.theta}**   (critical exponent log_b a = {res.critical_exponent:.3f})")
        st.caption(res.explanation)
        st.markdown("**Recursion tree** (work per level)")
        try:
            rows, total = an.recursion_tree(int(round(a)), int(round(b)), cc, 64, k)
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            fig, ax = plt.subplots(figsize=(6, 2.8)); ax.bar([r["level"] for r in rows], [r["work_level"] for r in rows]); ax.set_xlabel("level"); ax.set_ylabel("work"); _show(fig)
            st.caption(f"Total over all levels (n = 64): {total:,.0f}. Balanced levels → Case 2; shrinking → leaves dominate (Case 1); growing → root dominates (Case 3).")
        except ValueError as e:
            st.warning(str(e))
        st.markdown("**Substitution method** - worked proof")
        st.code(an.SUBSTITUTION_EXAMPLE, language="text")
        ok, bad = an.verify_substitution(2, 2, lambda n: n, lambda n: n * math.log2(n), 2.0, 2, 2000)
        st.write(f"Numerical sanity check of the hypothesis T(n) ≤ 2·n·log₂n for n ≤ 2000: **{ok}**" + ("" if ok else f" (fails first at n = {bad})"))
    with t4:
        for k, v in an.CLASS_NOTES.items():
            st.markdown(f"- **{k}:** {v}")
        st.dataframe(pd.DataFrame(an.TABLE, columns=["Problem", "Class", "Best known / note"]), hide_index=True)
        st.markdown("#### Graph colouring")
        preset = st.selectbox("Graph", ["Triangle + tail (χ=3)", "5-cycle (χ=3)", "Complete K4 (χ=4)", "Bipartite square (χ=2)"], key="dsa_gc_g")
        graphs = {"Triangle + tail (χ=3)": (5, [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)]), "5-cycle (χ=3)": (5, [(i, (i + 1) % 5) for i in range(5)]),
                  "Complete K4 (χ=4)": (4, [(i, j) for i in range(4) for j in range(i + 1, 4)]), "Bipartite square (χ=2)": (4, [(0, 1), (1, 2), (2, 3), (3, 0)])}
        n, edges = graphs[preset]
        k = st.slider("Colours k", 1, 5, 3, key="dsa_gc_k")
        col, nodes = an.k_colorable(n, edges, k)
        g = an.greedy_coloring(n, edges)
        st.write(f"Exact search with k={k}: **{'colourable' if col else 'NOT colourable'}** ({nodes} nodes)  •  chromatic number χ = **{an.chromatic_number(n, edges)}**  •  greedy heuristic used **{max(g) + 1}** colours")
        st.write(f"Verifying a given colouring is polynomial: `is_proper_coloring` → **{an.is_proper_coloring(n, edges, col) if col else 'n/a'}** (this is why the decision problem is in NP).")
        st.markdown("#### TSP search space")
        st.dataframe(pd.DataFrame([an.search_space_size(m) for m in (5, 10, 15, 20)]).astype(str), hide_index=True)
    with t5:
        st.markdown("""**Theoretical complexity** counts abstract operations as n → ∞ and ignores constants. **Measured time** also includes constant factors, cache effects, interpreter and memory-allocation overhead, input data and noise,
so a Θ(n log n) algorithm can look linear on a small range, and a C-implemented O(n log n) sort can beat a Python O(n) routine at realistic sizes.
Use the *Benchmark Dashboard* to see both side by side.""")
        if st.button("Measure insertion sort (n²) vs merge sort (n log n)", key="dsa_tm_btn"):
            rows = bm.run_benchmarks(["Insertion Sort (manual)", "Merge Sort (manual)"], sizes=[200, 400, 800, 1600], repeats=3, seed=1)
            ser = {a: ([r["n"] for r in rows if r["algorithm"] == a], [r["median_s"] for r in rows if r["algorithm"] == a]) for a in dict.fromkeys(r["algorithm"] for r in rows)}
            _show(_line_chart_loglog(ser, title="Measured (log-log): slope ≈ exponent"))
            st.dataframe(pd.DataFrame(bm.summarize_fits(rows)), hide_index=True)


# ============================================================================ 12. amortized
def section_amortized():
    st.header("Amortized Analysis: Dynamic Array")
    st.markdown("An append is usually **O(1)** but occasionally **O(n)** (copy everything into a larger array). Amortized analysis shows the *average over a sequence* is still O(1).")
    n = st.slider("Number of appends", 8, 2000, 64, key="dsa_am_n")
    agg = an.aggregate_analysis(n)
    t1, t2, t3, t4 = st.tabs(["Aggregate", "Accounting", "Potential", "Growth strategy"])
    with t1:
        c = st.columns(3)
        c[0].metric("Total work for n appends", f"{agg['total_work']:,}"); c[1].metric("Amortized per append", f"{agg['amortized_per_op']:.3f}"); c[2].metric("Worst single append", agg["max_single_op"])
        st.markdown("Total work = n insertions + (1 + 2 + 4 + … + n/2) copies < n + 2n = **3n**, so amortized work per append < **3** = O(1).")
        fig, ax = plt.subplots(figsize=(7, 3)); ax.bar(range(1, n + 1), agg["work_log"]); ax.axhline(agg["amortized_per_op"], color="crimson", ls="--", label="amortized average"); ax.set_xlabel("append #"); ax.set_ylabel("actual work"); ax.legend(); _show(fig)
    with t2:
        charge = st.slider("Credits charged per append", 1, 5, 3, key="dsa_am_charge")
        acc = an.accounting_method(n, charge)
        st.write(f"Bank balance never negative: **{acc['always_nonnegative']}**  (minimum balance {acc['min_bank']})")
        st.markdown("With 3 credits: 1 pays for the insertion, 1 is stored on the new element (pays its own future copy), 1 is stored on an older element (pays for its copy). With ≤ 2 credits the bank eventually goes negative.")
        fig, ax = plt.subplots(figsize=(7, 3)); ax.plot(acc["bank_history"]); ax.axhline(0, color="black", lw=0.8); ax.set_xlabel("append #"); ax.set_ylabel("banked credits"); _show(fig)
    with t3:
        pot = an.potential_method(min(n, 200))
        st.markdown("Potential **Φ = 2·size − capacity**. Amortized work = actual work + ΔΦ.")
        st.dataframe(pd.DataFrame(pot["rows"][:20]), hide_index=True)
        st.write(f"Maximum amortized work over {len(pot['rows'])} appends: **{pot['max_amortized']}**  →  O(1). Φ_final ≥ Φ_initial: **{pot['phi_final_ge_initial']}**")
    with t4:
        cmp = an.compare_growth_strategies(n)
        c = st.columns(2)
        c[0].metric("Doubling: work per append", f"{cmp['doubling_per_op']:.2f}"); c[1].metric("Add +10: work per append", f"{cmp['additive_per_op']:.2f}")
        st.caption("Growing by a constant makes copies happen every 10 appends, so total work is Θ(n²) and amortized work per append is Θ(n). Geometric growth is what gives O(1).")
        ns = sorted({max(8, int(x)) for x in np.linspace(10, 2000, 12)})
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(ns, [an.compare_growth_strategies(m)["doubling_total"] for m in ns], label="doubling"); ax.plot(ns, [an.compare_growth_strategies(m)["additive_total"] for m in ns], label="+10")
        ax.set_xlabel("n"); ax.set_ylabel("total work"); ax.legend(); _show(fig)


# ============================================================================ 13. cache
def section_cache():
    st.header("Cache-aware Algorithms")
    st.dataframe(pd.DataFrame(an.MEMORY_HIERARCHY, columns=["Level", "Typical latency", "Typical size"]), hide_index=True)
    st.markdown("""**Locality:** *spatial* - nearby addresses are loaded together in a cache line; *temporal* - recently used data is likely to be reused.
**Cache-aware** algorithms are tuned with explicit knowledge of cache size / line size (e.g. blocking with a tile size).
**Cache-oblivious** algorithms use recursive divide & conquer so every level of the hierarchy is used well *without knowing any cache parameter* (e.g. recursive transpose, van Emde Boas tree layout).""")
    st.subheader("Simulated LRU cache (deterministic)")
    c = st.columns(4)
    n = c[0].select_slider("Matrix n×n", [16, 32, 64, 96], 64, key="dsa_ca_n")
    lines = c[1].select_slider("Cache lines", [16, 32, 64, 128], 32, key="dsa_ca_lines")
    ls = c[2].select_slider("Line size (bytes)", [32, 64, 128], 64, key="dsa_ca_ls")
    blk = c[3].select_slider("Block size", [4, 8, 16], 8, key="dsa_ca_blk")
    res = {"Row-major traversal": an.simulate_lru_cache(an.matrix_addresses(n, "row"), lines, ls),
           "Column-major traversal": an.simulate_lru_cache(an.matrix_addresses(n, "col"), lines, ls),
           f"Blocked traversal ({blk}×{blk})": an.simulate_lru_cache(an.blocked_addresses(n, blk), lines, ls)}
    df = pd.DataFrame(res).T
    st.dataframe(df.assign(hit_rate=df["hit_rate"].map("{:.1%}".format)))
    st.caption("Same elements, same count: only the visiting ORDER changes the hit rate. Doubles are 8 bytes, stored row by row.")
    st.subheader("Matrix transpose: three strategies")
    a = np.arange(48 * 40).reshape(48, 40)
    ok = all(np.array_equal(f(a), a.T) for f in (an.transpose_naive, an.transpose_blocked, an.transpose_oblivious))
    st.write(f"All three implementations produce the correct transpose: **{ok}**")
    st.subheader("Measured traversal times (NumPy, real hardware)")
    size = st.select_slider("Array size n×n", [500, 1000, 2000, 3000], 2000, key="dsa_ca_tn")
    if st.button("Time row-wise vs column-wise sums", key="dsa_ca_btn"):
        r = an.traversal_timing(size, repeats=3)
        c = st.columns(3)
        c[0].metric("Row-wise", f"{r['row_major_s'] * 1000:.1f} ms"); c[1].metric("Column-wise", f"{r['column_major_s'] * 1000:.1f} ms"); c[2].metric("Column / row", f"{r['ratio']:.2f}×")
        st.caption("Results vary by CPU; both loops do identical arithmetic, so any gap is a memory-access effect.")


# ============================================================================ 14. benchmark dashboard
def section_benchmarks():
    st.header("Benchmark Dashboard")
    st.markdown("Every number here is **measured now** with `time.perf_counter()`; nothing is pre-computed. Exponential algorithms are capped (see *max n*).")
    cats = bm.suites_by_category()
    cat_sel = st.multiselect("Categories", list(cats), default=["Sorting"], key="dsa_bd_cats")
    avail = [s for c in cat_sel for s in cats[c]]
    chosen = st.multiselect("Algorithms", avail, default=avail[:4], key=f"dsa_bd_algs_{'|'.join(cat_sel)}")
    c = st.columns(4)
    size_text = c[0].text_input("Sizes (blank = defaults)", "", key="dsa_bd_sizes", help="e.g. 500, 1000, 2000, 4000. Sizes above an algorithm's cap are skipped.")
    repeats = c[1].slider("Repeats", 1, 10, 3, key="dsa_bd_rep")
    limit = c[2].number_input("Stop growing after (s)", 0.1, 30.0, 2.0, key="dsa_bd_lim")
    seed = c[3].number_input("Dataset seed", 0, 10**6, 0, key="dsa_bd_seed")
    gen = st.checkbox("Show generated dataset preview", False, key="dsa_bd_prev")
    if gen and chosen:
        s = bm.SUITES[chosen[0]]
        st.write(f"First suite: {chosen[0]} (note: {s.note or 'none'}, max n = {s.max_n:,})")
        st.json({"default sizes": s.default_sizes, "expected complexity": s.complexity})
    if st.button("Run benchmark", type="primary", key="dsa_bd_run", disabled=not chosen):
        sizes = _parse_ints(size_text) or None
        bar, rows = st.progress(0.0), []
        total = len(chosen)
        for i, name in enumerate(chosen):
            rows += bm.run_benchmarks([name], sizes=sizes, repeats=repeats, seed=int(seed), time_limit_s=float(limit))
            bar.progress((i + 1) / total)
        st.session_state["dsa_bd_rows"] = rows
    rows = st.session_state.get("dsa_bd_rows")
    if not rows:
        st.info("Pick algorithms and press **Run benchmark**."); return
    df = pd.DataFrame(rows)
    st.subheader("Results")
    st.dataframe(df, hide_index=True)
    ser = {a: (g["n"].tolist(), g["median_s"].tolist()) for a, g in df.groupby("algorithm", sort=False)}
    _show(_line_chart_loglog(ser, title="Median runtime vs input size (log-log)"))
    st.subheader("Theoretical vs measured complexity")
    st.dataframe(pd.DataFrame(bm.summarize_fits(rows)).rename(columns={"expected": "theory", "empirical_exponent": "measured log-log slope", "best_fit": "best-fitting model"}), hide_index=True)
    st.caption("Slope ≈ 1 → linear, ≈ 2 → quadratic; n log n shows ~1.1. Few points or small ranges can make models ambiguous, and exponential suites are capped to a handful of sizes.")
    alg = st.selectbox("Overlay a theoretical curve for", list(ser), key="dsa_bd_overlay")
    g = df[df["algorithm"] == alg].sort_values("n")
    model = g["expected_complexity"].iloc[0]
    if len(g) >= 2:
        fit = bm.fit_model(g["n"].tolist(), g["median_s"].tolist(), model)
        if fit["c"]:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.plot(g["n"], g["median_s"], "o-", label="measured")
            ax.plot(g["n"], [fit["c"] * an.MODELS[model](n) for n in g["n"]], "--", label=f"c·{model} (c={fit['c']:.2e})")
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("n"); ax.set_ylabel("seconds"); ax.legend(); ax.grid(alpha=0.3); _show(fig)
            st.caption(f"RMS log-error of the fit: {fit['rms_log_error']:.3f}")
    st.download_button("Download results as CSV", bm.rows_to_csv(rows), file_name="dsa_lab_benchmarks.csv", mime="text/csv", key="dsa_bd_csv")


# ============================================================================ engineering + theory
def section_engineering():
    st.header("Algorithm Engineering")
    st.caption("Profiling, technical-debt refactoring and competitive-programming heuristics. Every timing is measured live.")
    tab_prof, tab_ref, tab_cp = st.tabs(["Profiling", "Technical-debt refactoring", "Competitive heuristics"])
    with tab_prof:
        n = st.slider("Input size n", 200, 3000, 1000, 100, key="dsa_eng_prof_n")
        if st.button("Profile legacy duplicate finder", key="dsa_eng_prof_btn"):
            data = _random_points(n, 7)  # list of (x, y) tuples used only as hashable values
            out = eng.profile_callable(eng.duplicate_pairs_before, data, repeats=2)
            c1, c2, c3 = st.columns(3)
            c1.metric("Best time (s)", f"{out['best_s']:.5f}")
            c2.metric("Median time (s)", f"{out['median_s']:.5f}")
            c3.metric("Peak memory (KiB)", out["peak_memory_kb"])
            st.dataframe(pd.DataFrame(out["hot_spots"]), hide_index=True)
    with tab_ref:
        st.write("Legacy nested loops (O(n²)) versus a hash-set rewrite (O(n) expected); same output, verified every run.")
        for item in eng.REFACTORING_CHECKLIST:
            st.markdown(f"- {item}")
        n2 = st.slider("List size", 200, 4000, 1500, 100, key="dsa_eng_ref_n")
        if st.button("Run before / after", key="dsa_eng_ref_btn"):
            r = random.Random(11)
            report = eng.refactoring_report([r.randint(0, n2) for _ in range(n2)])
            st.dataframe(pd.DataFrame([{"n": report["n"], "before_s": report["before_s"], "after_s": report["after_s"],
                                        "speedup": round(report["speedup"], 1), "same result": report["same_set"]}]), hide_index=True)
    with tab_cp:
        st.dataframe(pd.DataFrame(eng.HEURISTIC_CATALOGUE, columns=["Technique", "Complexity", "When to use"]), hide_index=True)
        values = _parse_ints(st.text_input("Array", "5, -2, 7, 1, -9, 4, 3", key="dsa_eng_arr"))
        if values:
            c1, c2 = st.columns(2)
            c1.metric("Max subarray sum (Kadane)", eng.max_subarray_sum(values))
            left = c1.number_input("Left", 0, len(values) - 1, 0, key="dsa_eng_l")
            right = c2.number_input("Right", 0, len(values) - 1, len(values) - 1, key="dsa_eng_r")
            if left <= right:
                c1.metric("Range sum (prefix sums)", eng.PrefixSums(values).range_sum(int(left), int(right)))
                c2.metric("Range minimum (sparse table)", eng.SparseTable(values).range_min(int(left), int(right)))
            else:
                st.warning("Left must not exceed right.")


USE_CASES = [
    ("Web search and indexing", "Tries and hashing for prefix queries, inverted indexes with B+ trees, heaps for top-k ranking."),
    ("Databases", "B-trees / B+ trees keep disk pages shallow; hash joins and external merge sort handle large tables."),
    ("Navigation and logistics", "Dijkstra / A* for shortest routes, MST for network design, TSP heuristics for tour planning."),
    ("Compression", "Huffman coding builds optimal prefix codes by a greedy argument."),
    ("Large-scale analytics", "MapReduce splits work into map, shuffle and reduce phases that run in parallel."),
    ("Algorithmic trading (theory only)", "Order books are priority queues (heaps / balanced trees); streaming statistics use sliding windows. "
     "This project implements NO trading, pricing or financial functionality - this entry is conceptual reading."),
]


def section_use_cases():
    st.header("Real-World Use Cases (Theory)")
    st.caption("Conceptual notes linking the algorithms to practice. No code here executes any real-world system.")
    for title, text in USE_CASES:
        with st.expander(title, expanded=False):
            st.write(text)


# ============================================================================ entry point
_DISPATCH = {
    "Advanced Data Structures": section_data_structures, "Randomized Algorithms": section_randomized,
    "Backtracking": section_backtracking, "Branch & Bound": section_branch_bound,
    "Approximation Algorithms": section_approximation, "Divide & Conquer": section_divide_conquer,
    "Greedy Algorithms": section_greedy, "Huffman Encoding": section_huffman,
    "Parallel Processing": section_parallel, "MapReduce": section_mapreduce,
    "Complexity Analysis": section_complexity, "Amortized Analysis": section_amortized,
    "Cache-aware Algorithms": section_cache, "Benchmark Dashboard": section_benchmarks,
    "Algorithm Engineering": section_engineering, "Real-World Use Cases (Theory)": section_use_cases,
}


def render_dsa_lab(default_section: str | None = None):
    """Render the DSA Laboratory in the current Streamlit page (call from the host app)."""
    st.title("DSA Laboratory")
    st.caption("FreightGrid Module 3 - educational demonstrations of advanced data structures and algorithms. "
               "Standalone: these demos are not part of the freight workflow, and no pricing or cost data is used anywhere.")
    idx = SECTIONS.index(default_section) if default_section in SECTIONS else 0
    section = st.selectbox("Section", SECTIONS, index=idx, key="dsa_lab_section")
    st.divider()
    _DISPATCH[section]()


def render_dsa_lab_section(section: str, shipments=None):
    """Render one named section without the lab's own selector (the host owns navigation).

    ``shipments`` (optional list of unified shipment dicts) is stored so sections that can use real
    freight data may read ``st.session_state['dsa_lab_shipments']``."""
    if section not in _DISPATCH:
        raise ValueError(f"unknown DSA Lab section: {section!r}")
    if shipments is not None:
        st.session_state["dsa_lab_shipments"] = shipments
    _DISPATCH[section]()
