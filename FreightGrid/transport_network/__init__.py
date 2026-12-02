"""FreightGrid - Module 2: Transport Network (graphs, shortest paths, MST, TSP, route planning).

Cities are vertices and roads are weighted edges (distance in km, never money). All algorithms are
hand-written. Data comes from the shared DataManager; this package imports neither
``freight_operations`` nor ``dsa_lab``. Streamlit is only imported when ``render_transport_network``
is called.
"""

from __future__ import annotations

from .benchmarks import benchmark_graph_algorithms
from .data import load_network, network_graph, sample_network
from .graph import Graph, build_graph
from .mst import kruskal, prim
from .shortest_paths import bellman_ford, dijkstra, floyd_warshall
from .traversal import bfs, connected_components, dfs, strongly_connected_components
from .tsp import held_karp, nearest_neighbour, plan_multi_stop_route, two_opt


def render_transport_network(page: str) -> None:
    """Render a Transport Network page by name (see ``transport_network.ui.PAGES``)."""
    from .ui import render_transport_network as _render

    _render(page)


__all__ = [
    "Graph", "build_graph", "bfs", "dfs", "connected_components", "strongly_connected_components",
    "kruskal", "prim", "dijkstra", "bellman_ford", "floyd_warshall", "nearest_neighbour", "two_opt",
    "held_karp", "plan_multi_stop_route", "network_graph", "load_network", "sample_network",
    "benchmark_graph_algorithms", "render_transport_network",
]
