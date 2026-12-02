"""Streamlit pages for the Transport Network module.

The host app calls ``render_transport_network(page)``; this file has no sidebar, no
``st.set_page_config`` and no entry point of its own. All data comes from the shared DataManager at
render time, so changes made in Freight Operations (new shipments, a generated manifest) and road
status changes made here are visible everywhere. Widget keys start with ``tn_``.
"""

from __future__ import annotations

import math
from time import perf_counter
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from shared.data_manager import get_data_manager

from .data import load_network, match_shipment_locations, network_graph, validate_shipment_routes
from .graph import build_graph
from .mst import kruskal, prim
from .shortest_paths import bellman_ford, dijkstra, floyd_warshall
from .traversal import (
    bfs,
    condensation_summary,
    connected_components,
    dfs,
    is_strongly_connected,
    strongly_connected_components,
)
from .tsp import plan_multi_stop_route
from .visualization import components_figure, heatmap_figure, network_figure, route_figure

KEY = "tn_"
INF = float("inf")
STATUSES = ("Open", "Under Maintenance", "Closed")


# ------------------------------------------------------------------------------- helpers
def _plot(figure: Any, key: str) -> None:
    try:
        st.plotly_chart(figure, width="stretch", key=KEY + key)
    except TypeError:
        st.plotly_chart(figure, use_container_width=True, key=KEY + key)


def _table(data: Any) -> None:
    try:
        st.dataframe(data, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(data, use_container_width=True, hide_index=True)


def _km(value: float) -> str:
    return "unreachable" if value == INF else f"{value:,.0f} km"


def _arrow_path(path: List[str]) -> str:
    return " → ".join(path) if path else "no path"


# ------------------------------------------------------------- Transportation Network
def page_network() -> None:
    st.header("Transportation Network")
    st.caption("Cities are graph vertices and roads are weighted edges (distance in km). "
               "Synthetic demonstration network.")
    dm = get_data_manager()
    locations, roads = load_network(dm)
    if not locations:
        st.warning("No network data loaded.")
        return
    graph = network_graph(dm)
    closed = [r for r in roads if r["route_status"] != "Open"]
    c = st.columns(4)
    c[0].metric("Cities / hubs", len(locations))
    c[1].metric("Roads", len(roads))
    c[2].metric("Usable (Open) edges", graph.edge_count)
    c[3].metric("Not open", len(closed))
    _plot(network_figure(roads, locations, title="Transport network (dashed = not open, arrows = one-way)"), "map")

    t_cities, t_roads, t_conn, t_match = st.tabs(["Cities", "Roads", "Connectivity analysis", "Shipments on the network"])
    with t_cities:
        _table(pd.DataFrame(locations))
    with t_roads:
        _table(pd.DataFrame(roads))
        st.subheader("Change a road's status")
        labels = [f"{r['source']} {'↔' if r['is_bidirectional'] else '→'} {r['destination']} ({r['route_status']})" for r in roads]
        pick = st.selectbox("Road", range(len(roads)), format_func=lambda i: labels[i], key=KEY + "road_pick")
        status = st.selectbox("New status", STATUSES, key=KEY + "road_status")
        if st.button("Apply status", key=KEY + "road_apply"):
            road = roads[pick]
            dm.set_road_status(road["source"], road["destination"], status)
            st.rerun()
        with st.expander("Add a road"):
            names = [loc["city_name"] for loc in locations]
            a, b, d = st.columns(3)
            source = a.selectbox("From", names, key=KEY + "add_src")
            target = b.selectbox("To", names, index=min(1, len(names) - 1), key=KEY + "add_dst")
            distance = d.number_input("Distance (km)", 1.0, 5000.0, 300.0, key=KEY + "add_km")
            both = st.checkbox("Bidirectional", True, key=KEY + "add_bi")
            if st.button("Add road", key=KEY + "add_btn"):
                try:
                    dm.add_road(source, target, distance, both)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    with t_conn:
        _connectivity(graph, locations)
    with t_match:
        _shipment_matching(dm, graph, locations)


def _connectivity(graph: Any, locations: List[Dict[str, Any]]) -> None:
    st.markdown("Computed on **open roads only**: close a road on the Roads tab to see the effect.")
    names = graph.vertices
    start = st.selectbox("Start city", names, key=KEY + "conn_start")
    b_col, d_col = st.columns(2)
    order, _, level = bfs(graph, start)
    b_col.markdown("**BFS order** (fewest road hops)")
    b_col.write(" → ".join(order))
    b_col.caption("hops: " + ", ".join(f"{city}={level[city]}" for city in order))
    d_order = dfs(graph, start)[0]
    d_col.markdown("**DFS order** (deepest first)")
    d_col.write(" → ".join(d_order))
    weak = connected_components(graph)
    strong = strongly_connected_components(graph)
    c = st.columns(3)
    c[0].metric("Weakly connected components", len(weak))
    c[1].metric("Strongly connected components", len(strong))
    c[2].metric("Strongly connected?", "Yes" if is_strongly_connected(graph) else "No")
    summary = condensation_summary(graph)
    _plot(components_figure(graph, locations, strong, "Cities coloured by strongly connected component"), "scc")
    if len(strong) > 1:
        st.warning("Some cities cannot reach each other: " + "; ".join("{" + ", ".join(c_) + "}" for c_ in strong))
    st.caption(f"Condensation DAG edges between components: {summary['edges']}")


def _shipment_matching(dm: Any, graph: Any, locations: List[Dict[str, Any]]) -> None:
    shipments = dm.get_shipments()
    if not shipments:
        st.info("No shipments loaded yet; add some in Shipment Management.")
        return
    matches = match_shipment_locations(shipments, locations)
    missing = [m for m in matches if not m["location_found"]]
    st.markdown("**Shipment cities → network hubs**")
    st.success("Every shipment city matches a network hub.") if not missing else st.error(
        f"{len(missing)} shipment cities are not network hubs.")
    _table(pd.DataFrame(matches).sort_values("shipments_using_it", ascending=False))
    rows = validate_shipment_routes(graph, shipments)
    valid = [r for r in rows if r["valid"]]
    detours = [r["detour_pct"] for r in valid if r["detour_pct"] is not None]
    c = st.columns(3)
    c[0].metric("Routes that follow open roads", f"{len(valid)} / {len(rows)}")
    c[1].metric("Invalid routes", len(rows) - len(valid))
    c[2].metric("Average detour vs shortest path", f"{sum(detours) / len(detours):.1f}%" if detours else "n/a")
    st.markdown("**Route validation** (declared hubs checked hop by hop against open roads)")
    only_bad = st.checkbox("Show only invalid routes", key=KEY + "only_bad")
    shown = [r for r in rows if not r["valid"]] if only_bad else rows
    _table(pd.DataFrame([{**r, "route": _arrow_path(r["route"]), "invalid_hops": ", ".join(r["invalid_hops"])} for r in shown]))
    st.caption("A route becomes invalid when a road on it is closed, so closing roads here immediately "
               "affects shipments created in Freight Operations.")


# --------------------------------------------------------- Shortest Path Algorithms
def page_shortest_paths() -> None:
    st.header("Shortest Path Algorithms")
    dm = get_data_manager()
    locations, roads = load_network(dm)
    if not locations:
        st.warning("No network data loaded.")
        return
    graph = network_graph(dm)
    names = graph.vertices
    a, b = st.columns(2)
    source = a.selectbox("Source", names, key=KEY + "sp_src")
    target = b.selectbox("Target", names, index=min(len(names) - 1, 4), key=KEY + "sp_dst")

    t0 = perf_counter(); dj = dijkstra(graph, source); t_dj = (perf_counter() - t0) * 1000
    t0 = perf_counter(); bf = bellman_ford(graph, source); t_bf = (perf_counter() - t0) * 1000
    t0 = perf_counter(); fw = floyd_warshall(graph); t_fw = (perf_counter() - t0) * 1000
    rows = [
        {"algorithm": "Dijkstra (min-heap)", "distance": _km(dj.dist[target]), "path": _arrow_path(dj.path_to(target)),
         "work": f"{dj.relaxations} relaxations", "time_ms": round(t_dj, 3), "complexity": "O((V+E) log V)"},
        {"algorithm": "Bellman-Ford", "distance": _km(bf.dist[target]), "path": _arrow_path(bf.path_to(target)),
         "work": f"{bf.relaxations} relaxations", "time_ms": round(t_bf, 3), "complexity": "O(V·E)"},
        {"algorithm": "Floyd-Warshall (all pairs)", "distance": _km(fw.distance(source, target)),
         "path": _arrow_path(fw.path(source, target)), "work": f"{fw.operations} comparisons",
         "time_ms": round(t_fw, 3), "complexity": "O(V³)"},
    ]
    _table(pd.DataFrame(rows))
    agree = len({round(dj.dist[target], 6), round(bf.dist[target], 6), round(fw.distance(source, target), 6)}) == 1
    st.success("All three algorithms agree on the distance.") if agree else st.error("Algorithms disagree!")
    path = dj.path_to(target)
    _plot(network_figure(roads, locations, highlight_path=path or None,
                         title=f"Shortest path {source} → {target}: {_km(dj.dist[target])}"), "sp_map")
    st.caption("Timings are measured live on this small graph; they are not a general ranking.")

    with st.expander("Distances from the source to every city (Dijkstra)"):
        _table(pd.DataFrame([{"city": city, "distance_km": None if d == INF else d,
                              "path": _arrow_path(dj.path_to(city))} for city, d in dj.dist.items()]))

    st.subheader("Sandbox: negative weights (works on a copy, never changes your data)")
    copy = graph.copy()
    c1, c2, c3 = st.columns(3)
    u = c1.selectbox("Edge from", names, key=KEY + "neg_u")
    v = c2.selectbox("Edge to", names, index=min(1, len(names) - 1), key=KEY + "neg_v")
    w = c3.number_input("Weight", -2000.0, 2000.0, -100.0, key=KEY + "neg_w")
    if u != v:
        copy.add_edge(u, v, w)
        try:
            dijkstra(copy, source)
            st.write("Dijkstra: ran (no negative weight on this edge).")
        except ValueError as exc:
            st.write(f"Dijkstra refuses: _{exc}_")
        result = bellman_ford(copy, source)
        if result.negative_cycle:
            st.error("Bellman-Ford detected a negative cycle: " + _arrow_path(result.cycle))
        else:
            st.write("Bellman-Ford: no negative cycle; it handles the negative edge correctly.")
        fw_neg = floyd_warshall(copy)
        st.write(f"Floyd-Warshall negative cycle flag: **{fw_neg.negative_cycle}**")


# ----------------------------------------------------------------- Route Optimization
def page_route_optimization() -> None:
    st.header("Route Optimization")
    st.caption("Multi-stop delivery planning: shortest-path distances between stops, Nearest Neighbour, "
               "2-opt improvement and an exact Held-Karp solution on small instances.")
    dm = get_data_manager()
    locations, roads = load_network(dm)
    if not locations:
        st.warning("No network data loaded.")
        return
    graph = network_graph(dm)
    names = graph.vertices
    manifest = dm.get_manifest()
    manifests = sorted({row["manifest_id"] for row in manifest})
    mode_options = ["Vehicle manifest", "Custom stops"] if manifests else ["Custom stops"]
    if not manifests:
        st.info("No manifest yet: generate one in Consolidated Manifest (after grouping and packing) "
                "to route a real vehicle load. Using custom stops for now.")
    mode = st.radio("Stops come from", mode_options, horizontal=True, key=KEY + "ro_mode")

    if mode == "Vehicle manifest":
        chosen = st.selectbox("Manifest", manifests, key=KEY + "ro_manifest")
        lines = [row for row in manifest if row["manifest_id"] == chosen]
        stops = list(dict.fromkeys(row["destination"] for row in lines))
        origins = [row["origin"] for row in lines]
        default_depot = max(set(origins), key=origins.count)
        _table(pd.DataFrame(lines)[["shipment_id", "company_name", "origin", "destination", "weight", "volume", "priority"]])
    else:
        stops = st.multiselect("Delivery stops", names, default=names[3:7], key=KEY + "ro_stops")
        default_depot = names[0]
    depot = st.selectbox("Depot (start city)", names, index=names.index(default_depot) if default_depot in names else 0,
                         key=KEY + "ro_depot")
    c1, c2 = st.columns(2)
    closed_tour = c1.checkbox("Return to depot (closed tour)", True, key=KEY + "ro_return")
    exact_limit = c2.slider("Exact solver only up to this many cities (incl. depot)", 4, 12, 10, key=KEY + "ro_exact")
    if not stops:
        st.info("Choose at least one stop.")
        return

    plan = plan_multi_stop_route(graph, depot, stops, closed_tour, exact_limit)
    for note in plan.notes:
        st.info(note)
    if plan.unreachable_stops:
        st.warning("Unreachable from the depot on open roads (excluded): " + ", ".join(plan.unreachable_stops))
    if not plan.stops:
        st.error("No reachable stops.")
        return
    k = st.columns(3)
    k[0].metric("Total route distance", _km(plan.total_distance))
    k[1].metric("Final algorithm", plan.best_algorithm)
    k[2].metric("2-opt gap to exact", "n/a" if plan.optimality_gap_pct is None else f"{plan.optimality_gap_pct:.2f}%")
    rows = [
        {"algorithm": "Nearest Neighbour", "order": _arrow_path(plan.nearest_neighbour["order"]),
         "distance_km": plan.nearest_neighbour["distance"], "time_ms": round(plan.timings_ms.get("nearest_neighbour", 0), 3)},
        {"algorithm": "Nearest Neighbour + 2-opt", "order": _arrow_path(plan.two_opt["order"]),
         "distance_km": plan.two_opt["distance"], "time_ms": round(plan.timings_ms.get("two_opt", 0), 3)},
    ]
    if plan.exact:
        rows.append({"algorithm": "Exact (Held-Karp)", "order": _arrow_path(plan.exact["order"]),
                     "distance_km": plan.exact["distance"], "time_ms": round(plan.timings_ms.get("exact", 0), 3)})
    else:
        st.caption("Exact TSP is skipped on larger instances (it is exponential); raise the limit to compare.")
    _table(pd.DataFrame(rows))
    _plot(route_figure(locations, roads, plan.full_path, plan.final_order, depot), "ro_map")
    st.markdown("**Full road route:** " + _arrow_path(plan.full_path))
    _table(pd.DataFrame([{"from": leg["from"], "to": leg["to"], "distance_km": leg["distance"],
                          "via": _arrow_path(leg["path"])} for leg in plan.legs]))


# ------------------------------------------------------------ sections used by the host
def section_mst() -> None:
    st.subheader("Minimum Spanning Tree: Kruskal and Prim (greedy)")
    dm = get_data_manager()
    locations, roads = load_network(dm)
    if not locations:
        st.warning("No network data loaded.")
        return
    graph = network_graph(dm)
    t0 = perf_counter(); kr = kruskal(graph); t_k = (perf_counter() - t0) * 1000
    start = st.selectbox("Prim start city", graph.vertices, key=KEY + "mst_start")
    t0 = perf_counter(); pr = prim(graph, start); t_p = (perf_counter() - t0) * 1000
    c = st.columns(3)
    c[0].metric("Kruskal total", _km(kr.total_weight))
    c[1].metric("Prim total", _km(pr.total_weight))
    c[2].metric("Connected", "Yes" if kr.is_connected else f"No ({kr.components} parts)")
    st.write(f"Totals equal: **{abs(kr.total_weight - pr.total_weight) < 1e-6}** · Kruskal {t_k:.3f} ms · Prim {t_p:.3f} ms")
    which = st.radio("Show tree of", ["Kruskal", "Prim"], horizontal=True, key=KEY + "mst_which")
    result = kr if which == "Kruskal" else pr
    _plot(network_figure(graph, locations, highlight_edges=[(u, v) for u, v, _ in result.edges],
                         title=f"{which} minimum spanning {'tree' if result.is_connected else 'forest'}"), "mst_map")
    _table(pd.DataFrame(result.steps))
    st.caption("Kruskal sorts edges and adds the cheapest that does not form a cycle (union-find). Prim grows one "
               "tree from the start city with a min-heap. The MST treats every road as two-way.")


def section_floyd_warshall() -> None:
    st.subheader("Floyd-Warshall: all-pairs shortest paths (dynamic programming)")
    dm = get_data_manager()
    locations, _ = load_network(dm)
    if not locations:
        st.warning("No network data loaded.")
        return
    graph = network_graph(dm)
    fw = floyd_warshall(graph)
    st.markdown("`d[i][j] = min(d[i][j], d[i][k] + d[k][j])` for every intermediate city *k*; O(V³) time, O(V²) space.")
    _plot(heatmap_figure(fw.vertices, fw.dist, "All-pairs shortest distance (km)"), "fw_heat")
    a, b = st.columns(2)
    u = a.selectbox("From", fw.vertices, key=KEY + "fw_u")
    v = b.selectbox("To", fw.vertices, index=min(3, len(fw.vertices) - 1), key=KEY + "fw_v")
    st.write(f"**{_km(fw.distance(u, v))}** via {_arrow_path(fw.path(u, v))}")
    st.caption(f"{fw.operations} comparisons, {fw.updates} improvements. Negative cycle: {fw.negative_cycle}.")


PAGES = {
    "Transportation Network": page_network,
    "Shortest Path Algorithms": page_shortest_paths,
    "Route Optimization": page_route_optimization,
}


def render_transport_network(page: str) -> None:
    """Render one Transport Network page (``Transportation Network``, ``Shortest Path Algorithms`` or
    ``Route Optimization``). Raises ValueError for an unknown page."""
    if page not in PAGES:
        raise ValueError(f"unknown page {page!r}; choose from {list(PAGES)}")
    PAGES[page]()
