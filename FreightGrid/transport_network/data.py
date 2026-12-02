"""Network data access: load from the shared DataManager, build graphs, and check freight data
against the network.

Cities are matched by ``city_name`` (the same normalised spelling used by shipments and roads).
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from shared.data_manager import DataManager, get_data_manager
from shared.schemas import route_of

from .graph import INF, Graph, build_graph
from .shortest_paths import ShortestPathResult, dijkstra


def load_network(dm: Optional[DataManager] = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(locations, roads) from the shared DataManager (the shared instance by default)."""
    manager = dm or get_data_manager()
    return manager.get_locations(), manager.get_roads()


def network_graph(dm: Optional[DataManager] = None, include_statuses: Sequence[str] = ("Open",)) -> Graph:
    """Graph of the current network. Roads whose status is not in ``include_statuses`` are left out,
    but every city stays a vertex."""
    locations, roads = load_network(dm)
    return build_graph(roads, locations, include_statuses)


def sample_network() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(locations, roads) of the bundled synthetic 12-city network, without touching any file."""
    from shared.demo_data import CITIES, ROAD_RECORDS

    return copy.deepcopy(CITIES), copy.deepcopy(ROAD_RECORDS)


def match_shipment_locations(
    shipments: Sequence[Mapping[str, Any]], locations: Sequence[Mapping[str, Any]]
) -> List[Dict[str, Any]]:
    """For every city used by shipments (origin, hubs, destination): is it a network location and
    how many shipments use it? Rows: {city, location_found, shipments_using_it}."""
    known = {location["city_name"] for location in locations}
    counts: Dict[str, int] = {}
    for shipment in shipments:
        for city in set(route_of(shipment)):
            counts[city] = counts.get(city, 0) + 1
    return [
        {"city": city, "location_found": city in known, "shipments_using_it": count}
        for city, count in counts.items()
    ]


def validate_shipment_routes(graph: Graph, shipments: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Check each shipment's declared route (origin -> hubs -> destination) against the graph.

    A route is valid only if every consecutive hop is an edge. Rows: shipment_id, route, valid,
    invalid_hops ("A→B" strings), declared_km (None when invalid), shortest_km (Dijkstra origin ->
    destination, None when unreachable) and detour_pct (declared vs shortest, None when undefined).
    """
    cache: Dict[str, ShortestPathResult] = {}
    rows: List[Dict[str, Any]] = []
    for shipment in shipments:
        route = route_of(shipment)
        invalid = [f"{a}→{b}" for a, b in zip(route, route[1:]) if not graph.has_edge(a, b)]
        declared = None if invalid else sum(graph.weight(a, b) for a, b in zip(route, route[1:]))
        shortest = None
        origin, destination = route[0], route[-1]
        if origin in graph and destination in graph:
            if origin not in cache:
                cache[origin] = dijkstra(graph, origin)
            distance = cache[origin].dist[destination]
            shortest = None if distance == INF else distance
        detour = None
        if declared is not None and shortest:
            detour = round((declared - shortest) / shortest * 100.0, 2)
        rows.append(
            {
                "shipment_id": shipment["shipment_id"],
                "route": route,
                "valid": not invalid,
                "invalid_hops": invalid,
                "declared_km": declared,
                "shortest_km": shortest,
                "detour_pct": detour,
            }
        )
    return rows
