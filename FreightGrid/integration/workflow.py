"""End-to-end FreightGrid workflow (Steps 1-7) over the shared DataManager.

1 multi-company import  2 processing (priority sort + duplicate check)  3 consolidation
4 vehicle selection (Knapsack)  5 network matching / shortest paths / connectivity
6 delivery route planning (Nearest Neighbour, 2-opt, exact TSP when small)  7 final output.
Distances are kilometres on the road network; no money is involved anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from freight_operations.service import FreightService
from freight_operations.sorting import sort_records
from shared.data_manager import DataManager, get_data_manager
from shared.schemas import priority_score
from transport_network.data import match_shipment_locations, network_graph, validate_shipment_routes
from transport_network.traversal import connected_components, is_strongly_connected
from transport_network.tsp import plan_multi_stop_route


@dataclass
class WorkflowResult:
    import_summary: Dict[str, Any] = field(default_factory=dict)
    processing: Dict[str, Any] = field(default_factory=dict)
    consolidation: Dict[str, Any] = field(default_factory=dict)
    network: Dict[str, Any] = field(default_factory=dict)
    routes: List[Dict[str, Any]] = field(default_factory=list)
    final_rows: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def route_stops_for_manifest(manifest_rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Per manifest: depot = the most common origin (first one wins ties), stops = distinct other cities
    visited by its shipments (destinations and hubs excluded from the depot)."""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in manifest_rows:
        grouped.setdefault(row["manifest_id"], []).append(row)
    result: Dict[str, Dict[str, Any]] = {}
    for manifest_id, rows in grouped.items():
        counts: Dict[str, int] = {}
        for row in rows:
            counts[row["origin"]] = counts.get(row["origin"], 0) + 1
        depot = rows[0]["origin"]
        for city, count in counts.items():
            if count > counts[depot]:
                depot = city
        stops: List[str] = []
        for row in rows:
            if row["destination"] != depot and row["destination"] not in stops:
                stops.append(row["destination"])
        result[manifest_id] = {"depot": depot, "stops": stops, "vehicle_id": rows[0]["vehicle_id"],
                               "shipments": [r["shipment_id"] for r in rows]}
    return result


def run_delivery_workflow(dm: Optional[DataManager] = None, replan: bool = True, exact_limit: int = 10) -> WorkflowResult:
    """Run all seven steps on the current shared data and return every intermediate result."""
    dm = dm or get_data_manager()
    service = FreightService(dm)
    result = WorkflowResult()

    # Step 1 - import state (data already merged in the DataManager; duplicates are impossible by id)
    shipments = dm.get_shipments()
    ids = [s["shipment_id"] for s in shipments]
    result.import_summary = {
        "companies": len(dm.get_companies()), "shipments": len(shipments),
        "duplicate_ids": len(ids) - len(set(ids)),
        "shipments_per_company": {c["company_name"]: sum(1 for s in shipments if s["company_id"] == c["company_id"])
                                  for c in dm.get_companies()},
    }

    # Step 2 - processing: priority ordering with our merge sort
    scored = [dict(s, priority_score=priority_score(s)) for s in shipments]
    ordered = sort_records(scored, "merge", "priority", True)
    result.processing = {"sorted_top": ordered[:10], "algorithm": "merge sort (priority, descending)"}

    # Steps 3 + 4 - consolidation and Knapsack vehicle selection
    if replan:
        service.plan_consolidation()
    manifest = dm.get_manifest()
    result.consolidation = {"summary": service.manifest_summary(), "rows": manifest,
                            "vehicles_used": len({r["vehicle_id"] for r in manifest}),
                            "shipments_assigned": len(manifest)}

    # Step 5 - network matching, route validation, connectivity
    graph = network_graph(dm)
    locations = dm.get_locations()
    matching = match_shipment_locations(shipments, locations)
    validation = validate_shipment_routes(graph, shipments)
    components = connected_components(graph)
    result.network = {
        "matching": matching,
        "unmapped_cities": [m["city"] for m in matching if not m["location_found"]],
        "invalid_routes": [v for v in validation if not v["valid"]],
        "valid_routes": sum(1 for v in validation if v["valid"]),
        "components": len(components), "strongly_connected": is_strongly_connected(graph),
        "vertices": graph.vertex_count, "edges": graph.edge_count,
    }
    if result.network["unmapped_cities"]:
        result.warnings.append("Cities missing from the network: " + ", ".join(result.network["unmapped_cities"]))

    # Step 6 - delivery route planning per manifest
    for manifest_id, info in route_stops_for_manifest(manifest).items():
        if info["depot"] not in graph:
            result.warnings.append(f"{manifest_id}: depot {info['depot']} is not in the network")
            continue
        plan = plan_multi_stop_route(graph, info["depot"], info["stops"], return_to_depot=True, exact_limit=exact_limit)
        result.routes.append({"manifest_id": manifest_id, "vehicle_id": info["vehicle_id"], "depot": info["depot"],
                              "shipments": info["shipments"], "plan": plan})
        if plan.unreachable_stops:
            result.warnings.append(f"{manifest_id}: unreachable stops {', '.join(plan.unreachable_stops)}")

    # Step 7 - final output table
    for item in result.routes:
        plan = item["plan"]
        result.final_rows.append({
            "manifest": item["manifest_id"], "vehicle": item["vehicle_id"], "depot": item["depot"],
            "stops": " → ".join(plan.final_order), "shipments": len(item["shipments"]),
            "total_km": round(plan.total_distance, 1), "method": plan.best_algorithm,
            "nearest_neighbour_km": round(plan.nearest_neighbour["distance"], 1),
            "two_opt_km": round(plan.two_opt["distance"], 1),
        })
    return result
