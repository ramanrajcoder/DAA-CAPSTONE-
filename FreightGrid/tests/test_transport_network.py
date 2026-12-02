"""Tests for the transport_network module (graph algorithms, TSP, route planning, UI smoke)."""
import itertools
import random

import pytest

from shared.data_manager import DataManager, set_data_manager
from transport_network.benchmarks import benchmark_graph_algorithms, random_connected_graph
from transport_network.data import (
    match_shipment_locations, network_graph, sample_network, validate_shipment_routes,
)
from transport_network.graph import Graph, build_graph
from transport_network.mst import UnionFind, kruskal, prim
from transport_network.priority_queue import MinHeap
from transport_network.shortest_paths import bellman_ford, dijkstra, floyd_warshall, shortest_path
from transport_network.traversal import (
    bfs, condensation_summary, connected_components, dfs, dfs_all, has_path, is_strongly_connected,
    reachable_from, strongly_connected_components,
)
from transport_network.tsp import (
    brute_force_tsp, distance_matrix, held_karp, nearest_neighbour, plan_multi_stop_route, tour_length, two_opt,
)
from transport_network.visualization import components_figure, heatmap_figure, network_figure, route_figure

INF = float("inf")


@pytest.fixture
def dm(tmp_path):
    manager = DataManager(tmp_path / "work")
    set_data_manager(manager)
    yield manager
    set_data_manager(None)


def random_graph(n, rng, density=0.4, directed=True, low=1, high=20):
    g = Graph()
    for v in range(n):
        g.add_vertex(v)
    for u in range(n):
        for v in range(n):
            if u != v and rng.random() < density:
                if directed:
                    g.add_edge(u, v, rng.randint(low, high))
                elif not g.has_edge(u, v):
                    g.add_undirected_edge(u, v, rng.randint(low, high))
    return g


# ----------------------------------------------------------------------- graph
def test_build_graph_handles_one_way_closed_and_isolated():
    locations, roads = sample_network()
    full = build_graph(roads, locations)
    assert full.vertex_count == 12
    assert full.has_edge("Gurugram", "Jaipur") and not full.has_edge("Jaipur", "Gurugram")  # one-way
    assert not full.has_edge("Indore", "Pune")  # under maintenance is excluded by default
    everything = build_graph(roads, locations, include_statuses=("Open", "Under Maintenance", "Closed"))
    assert everything.has_edge("Indore", "Pune")
    isolated = build_graph([], locations)
    assert isolated.vertex_count == 12 and isolated.edge_count == 0


def test_graph_basic_operations():
    g = Graph()
    g.add_edge("A", "B", 2)
    g.add_undirected_edge("B", "C", 3)
    assert g.vertices == ["A", "B", "C"] and g.edge_count == 3
    assert g.weight("A", "B") == 2 and g.has_edge("C", "B")
    assert g.transpose().has_edge("B", "A") and not g.transpose().has_edge("A", "B")
    assert g.to_undirected().has_edge("B", "A")
    assert g.remove_edge("A", "B") and not g.remove_edge("A", "B")
    assert g.copy().edge_count == g.edge_count
    with pytest.raises(ValueError):
        g.weight("A", "Z")


# ------------------------------------------------------------------ traversal
def test_bfs_levels_and_dfs_orders():
    g = Graph()
    for u, v in [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D"), ("D", "E")]:
        g.add_undirected_edge(u, v, 1)
    order, parent, level = bfs(g, "A")
    assert order[0] == "A" and level == {"A": 0, "B": 1, "C": 1, "D": 2, "E": 3}
    pre, _, disc, fin = dfs(g, "A")
    assert set(pre) == set("ABCDE") and all(disc[v] < fin[v] for v in pre)
    with pytest.raises(ValueError):
        bfs(g, "Z")
    with pytest.raises(ValueError):
        dfs(g, "Z")


def test_traversal_on_empty_and_disconnected():
    assert connected_components(Graph()) == [] and strongly_connected_components(Graph()) == []
    g = Graph()
    g.add_undirected_edge(1, 2, 1)
    g.add_vertex(3)
    assert len(connected_components(g)) == 2
    assert reachable_from(g, 1) == {1, 2} and not has_path(g, 1, 3)
    assert not is_strongly_connected(g)
    assert dfs_all(g) is not None


def test_scc_known_graph():
    g = Graph()
    for u, v in [(1, 2), (2, 3), (3, 1), (3, 4), (4, 5), (5, 4), (6, 5)]:
        g.add_edge(u, v, 1)
    comps = {frozenset(c) for c in strongly_connected_components(g)}
    assert comps == {frozenset({1, 2, 3}), frozenset({4, 5}), frozenset({6})}
    summary = condensation_summary(g)
    assert summary["is_strongly_connected"] is False and sum(summary["sizes"]) == 6


def test_scc_matches_reachability_oracle_on_random_graphs():
    rng = random.Random(4)
    for _ in range(40):
        g = random_graph(rng.randint(1, 9), rng, density=rng.choice([0.1, 0.25, 0.5]))
        comps = strongly_connected_components(g)
        reach = {v: reachable_from(g, v) for v in g.vertices}
        mine = {v: frozenset(c) for c in comps for v in c}
        for u in g.vertices:
            for v in g.vertices:
                assert (v in mine[u]) == (v in reach[u] and u in reach[v])


# ------------------------------------------------------------------------ MST
def brute_force_mst_weight(g):
    edges = g.to_undirected().edges()
    n = g.vertex_count
    best = INF
    for subset in itertools.combinations(edges, n - 1):
        uf = UnionFind()
        for v in g.vertices:
            uf.add(v)
        if all(uf.union(u, v) for u, v, _ in subset):
            best = min(best, sum(w for _, _, w in subset))
    return best


def test_kruskal_equals_prim_and_brute_force():
    rng = random.Random(8)
    checked = 0
    for _ in range(40):
        g = random_graph(rng.randint(2, 7), rng, density=0.7, directed=False)
        k, p = kruskal(g), prim(g)
        assert abs(k.total_weight - p.total_weight) < 1e-9
        if k.is_connected:
            assert len(k.edges) == g.vertex_count - 1
            assert k.total_weight == brute_force_mst_weight(g)
            checked += 1
    assert checked > 10


def test_mst_disconnected_forest_and_trivial():
    g = Graph()
    g.add_undirected_edge("A", "B", 1)
    g.add_undirected_edge("C", "D", 2)
    for result in (kruskal(g), prim(g)):
        assert not result.is_connected and result.components == 2 and result.total_weight == 3
    assert kruskal(Graph()).total_weight == 0
    assert all("accepted" in step for step in kruskal(g).steps)


def test_union_find():
    uf = UnionFind()
    for x in range(5):
        uf.add(x)
    assert uf.union(0, 1) and uf.union(1, 2) and not uf.union(0, 2)
    assert uf.find(0) == uf.find(2) != uf.find(3)


# -------------------------------------------------------------- shortest paths
def test_three_algorithms_agree_on_random_graphs():
    rng = random.Random(21)
    for _ in range(30):
        g = random_graph(rng.randint(2, 9), rng, density=0.35)
        fw = floyd_warshall(g)
        for s in g.vertices:
            dj, bf = dijkstra(g, s), bellman_ford(g, s)
            for t in g.vertices:
                assert dj.dist[t] == bf.dist[t] == fw.distance(s, t)
                if dj.dist[t] < INF:
                    path = dj.path_to(t)
                    assert path[0] == s and path[-1] == t
                    assert sum(g.weight(a, b) for a, b in zip(path, path[1:])) == dj.dist[t]
                    assert fw.path(s, t)[0] == s and fw.path(s, t)[-1] == t


def test_negative_edges_and_cycles():
    g = Graph()
    g.add_edge("A", "B", 4)
    g.add_edge("B", "C", -2)
    g.add_edge("A", "C", 5)
    assert bellman_ford(g, "A").dist["C"] == 2
    with pytest.raises(ValueError):
        dijkstra(g, "A")
    g.add_edge("C", "B", 1)  # B->C->B = -1
    assert bellman_ford(g, "A").negative_cycle and floyd_warshall(g).negative_cycle


def test_unreachable_and_unknown_vertices():
    g = Graph()
    g.add_edge("A", "B", 1)
    g.add_vertex("C")
    result = dijkstra(g, "A")
    assert result.dist["C"] == INF and result.path_to("C") == []
    with pytest.raises(ValueError):
        dijkstra(g, "Z")
    assert shortest_path(g, "A", "B", "bellman-ford")[0] == 1
    assert shortest_path(g, "A", "B", "floyd_warshall") == (1, ["A", "B"])
    with pytest.raises(ValueError):
        shortest_path(g, "A", "B", "magic")


def test_sample_network_known_distances():
    locations, roads = sample_network()
    g = build_graph(roads, locations)
    assert dijkstra(g, "Delhi").dist["Jaipur"] == 270  # via Gurugram (30 + 240) beats the direct 280 km road
    assert dijkstra(g, "Mumbai").dist["Pune"] == 150
    assert dijkstra(g, "Jaipur").dist["Gurugram"] == 280 + 30  # the Gurugram->Jaipur bypass is one-way, so go via Delhi


# ------------------------------------------------------------------------ TSP
def random_matrix(n, rng, symmetric=True):
    m = [[0 if i == j else rng.randint(1, 50) for j in range(n)] for i in range(n)]
    if symmetric:
        for i in range(n):
            for j in range(i):
                m[i][j] = m[j][i]
    return m


def test_nn_valid_and_two_opt_never_worse():
    rng = random.Random(5)
    for _ in range(30):
        n = rng.randint(2, 9)
        m = random_matrix(n, rng, symmetric=rng.random() < 0.5)
        nn = nearest_neighbour(m, 0)
        assert sorted(nn) == list(range(n)) and nn[0] == 0
        tour, length, _, _ = two_opt(m, nn)
        assert sorted(tour) == list(range(n)) and length <= tour_length(m, nn) + 1e-9
        assert abs(length - tour_length(m, tour)) < 1e-9


def test_held_karp_equals_brute_force():
    rng = random.Random(9)
    for _ in range(25):
        n = rng.randint(2, 8)
        m = random_matrix(n, rng, symmetric=rng.random() < 0.5)
        for closed in (True, False):
            assert held_karp(m, 0, closed)[1] == brute_force_tsp(m, 0, closed)[1]


def test_tsp_guards():
    with pytest.raises(ValueError):
        held_karp(random_matrix(14, random.Random(1)))
    with pytest.raises(ValueError):
        brute_force_tsp(random_matrix(10, random.Random(1)))


def test_plan_route_on_sample_network():
    locations, roads = sample_network()
    g = build_graph(roads, locations)
    plan = plan_multi_stop_route(g, "Delhi", ["Mumbai", "Chennai", "Kolkata", "Pune"])
    assert plan.exact is not None and plan.two_opt["distance"] >= plan.exact["distance"] - 1e-9
    assert plan.total_distance == plan.exact["distance"] and plan.full_path[0] == "Delhi"
    assert set(plan.stops) <= set(plan.full_path)
    assert abs(sum(leg["distance"] for leg in plan.legs) - plan.total_distance) < 1e-6
    assert plan.timings_ms and plan.to_dict()["depot"] == "Delhi"


def test_plan_route_edge_cases():
    locations, roads = sample_network()
    g = build_graph(roads, locations)
    assert plan_multi_stop_route(g, "Delhi", []).stops == []
    single = plan_multi_stop_route(g, "Delhi", ["Jaipur"])
    assert single.total_distance == 270 + 280  # out via Gurugram, back direct (the bypass is one-way)
    assert plan_multi_stop_route(g, "Delhi", ["Delhi", "Jaipur"]).stops == ["Jaipur"]  # depot removed
    open_path = plan_multi_stop_route(g, "Delhi", ["Jaipur"], return_to_depot=False)
    assert open_path.total_distance == 270
    big = plan_multi_stop_route(g, "Delhi", [c for c in g.vertices if c != "Delhi"], exact_limit=6)
    assert big.exact is None and big.optimality_gap_pct is None


def test_plan_route_unreachable_after_closing_roads():
    locations, roads = sample_network()
    roads = [dict(r, route_status="Closed") if "Kolkata" in (r["source"], r["destination"]) else r for r in roads]
    g = build_graph(roads, locations)
    plan = plan_multi_stop_route(g, "Delhi", ["Kolkata", "Mumbai"])
    assert plan.unreachable_stops == ["Kolkata"] and plan.stops == ["Mumbai"]
    nothing = plan_multi_stop_route(g, "Delhi", ["Kolkata"])
    assert nothing.stops == [] and nothing.unreachable_stops == ["Kolkata"]


def test_distance_matrix_marks_unreachable():
    g = Graph()
    g.add_edge("A", "B", 3)
    g.add_vertex("C")
    m = distance_matrix(g, ["A", "B", "C"])
    assert m[0][1] == 3 and m[1][0] == INF and m[0][2] == INF


# ------------------------------------------------------- shipments and the network
def test_all_demo_shipments_follow_open_roads(dm):
    graph = network_graph(dm)
    rows = validate_shipment_routes(graph, dm.get_shipments())
    assert len(rows) == 100 and all(r["valid"] for r in rows)
    assert all(m["location_found"] for m in match_shipment_locations(dm.get_shipments(), dm.get_locations()))


def test_closing_a_road_invalidates_shipments_and_broken_route_detected(dm):
    dm.set_road_status("Bhopal", "Hyderabad", "Closed")  # the busiest corridor in the demo data
    rows = validate_shipment_routes(network_graph(dm), dm.get_shipments())
    bad = [r for r in rows if not r["valid"]]
    assert bad and all(any("Bhopal" in hop and "Hyderabad" in hop for hop in r["invalid_hops"]) for r in bad)
    broken = {"shipment_id": "X", "origin": "Delhi", "destination": "Chennai", "intermediate_hubs": []}
    row = validate_shipment_routes(network_graph(dm), [broken])[0]
    assert not row["valid"] and row["invalid_hops"] == ["Delhi→Chennai"] and row["shortest_km"] is not None


# --------------------------------------------------------------- misc components
def test_min_heap_against_sorted_oracle():
    rng = random.Random(2)
    heap, items = MinHeap(), []
    for i in range(200):
        p = rng.randint(0, 50)
        heap.push(i, p)
        items.append(p)
    popped = [heap.pop()[1] for _ in range(200)]
    assert popped == sorted(items) and len(heap) == 0
    with pytest.raises(IndexError):
        heap.pop()


def test_benchmarks_run_real_code():
    rows = benchmark_graph_algorithms(sizes=(20, 40), repeats=1)
    names = {r["algorithm"] for r in rows}
    assert {"BFS", "DFS", "Kruskal", "Prim", "Dijkstra", "Floyd-Warshall"} <= names
    assert all(r["seconds"] > 0 and r["n"] in (20, 40) for r in rows)
    assert random_connected_graph(30, 3).vertex_count == 30
    assert len(connected_components(random_connected_graph(30, 3))) == 1


def test_figures_build():
    locations, roads = sample_network()
    g = build_graph(roads, locations)
    assert network_figure(roads, locations, highlight_path=["Delhi", "Jaipur"]).data
    assert route_figure(locations, roads, ["Delhi", "Jaipur", "Delhi"], ["Delhi", "Jaipur"], "Delhi").data
    assert components_figure(g, locations, strongly_connected_components(g)).data
    assert heatmap_figure(["A", "B"], [[0, INF], [1, 0]]).data
    no_coords = [{"city_name": "A"}, {"city_name": "B"}]
    assert network_figure([{"source": "A", "destination": "B", "distance": 1}], no_coords).data  # circular layout fallback


# ------------------------------------------------------------------------ UI
@pytest.mark.parametrize("entry", [
    "u.render_transport_network('Transportation Network')", "u.render_transport_network('Shortest Path Algorithms')",
    "u.render_transport_network('Route Optimization')", "u.section_mst()", "u.section_floyd_warshall()",
])
def test_ui_renders_without_exception(dm, entry):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_string("import transport_network.ui as u\n" + entry, default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]


def test_ui_unknown_page(dm):
    import transport_network.ui as ui
    with pytest.raises(ValueError):
        ui.render_transport_network("Nope")
