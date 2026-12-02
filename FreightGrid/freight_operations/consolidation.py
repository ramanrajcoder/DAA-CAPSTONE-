"""Shipment grouping: same-destination, shared corridors and compatible groups.

Compatibility rules (a destination alone is NOT enough)
-------------------------------------------------------
Two shipments can travel on the same vehicle only when ALL hold:

1. Route corridor: their full routes (origin -> hubs -> destination) share a
   contiguous, same-direction stretch of at least ``min_corridor_nodes``
   cities. A group keeps the stretch common to *every* member.
2. Dates: booking dates within ``max_booking_gap_days`` and expected delivery
   dates within ``max_delivery_gap_days`` of every other member.
3. Capacity (optional): group weight / volume stay within ``max_weight`` /
   ``max_volume`` when supplied.
4. Status: only 'Booked' and 'Ready for Dispatch' shipments are eligible.

Delivery sequence: members are ordered by where their destination sits on the
longest route in the group (so earlier stops are unloaded first), then by
expected delivery date.

Greedy clustering complexity: O(n * g * r^2) for n shipments, g groups and
routes of r cities (longest-common-subpath is O(r^2)); effectively O(n^2)
here. Space O(n).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from shared.constants import CONSOLIDATABLE_STATUSES
from shared.schemas import (
    parse_date,
    priority_score,
    route_of,
    route_text,
)
from .sorting import merge_sort


def longest_common_subpath(first: Sequence[str], second: Sequence[str]) -> List[str]:
    """Longest contiguous run of cities appearing in both routes, same order.

    Dynamic programming over suffix matches, O(len(first) * len(second)).
    """
    best_length = 0
    best_end = 0
    previous = [0] * (len(second) + 1)
    for i in range(1, len(first) + 1):
        current = [0] * (len(second) + 1)
        for j in range(1, len(second) + 1):
            if first[i - 1] == second[j - 1]:
                current[j] = previous[j - 1] + 1
                if current[j] > best_length:
                    best_length = current[j]
                    best_end = i
        previous = current
    return list(first[best_end - best_length : best_end])


def group_by_destination(shipments: Sequence[Mapping[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Plain 'same destination' buckets (NOT proof of compatibility)."""
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for shipment in shipments:
        buckets[shipment["destination"]].append(dict(shipment))
    return dict(buckets)


def find_route_corridors(
    shipments: Sequence[Mapping[str, Any]], min_shipments: int = 2
) -> List[Dict[str, Any]]:
    """Corridor segments (consecutive city pairs) used by several shipments.

    Each shipment contributes every consecutive pair on its full route, so
    'Surat → Vadodara' is shared by shipments that merely pass through it.
    Result is sorted by shipment count, descending.
    """
    segments: Dict[Tuple[str, str], List[Mapping[str, Any]]] = defaultdict(list)
    for shipment in shipments:
        route = route_of(shipment)
        for start, end in zip(route, route[1:]):
            segments[(start, end)].append(shipment)
    rows = []
    for (start, end), members in segments.items():
        if len(members) < min_shipments:
            continue
        rows.append(
            {
                "corridor": f"{start} → {end}",
                "shipment_count": len(members),
                "companies": merge_sort({m["company_name"] for m in members}),
                "total_weight": round(sum(float(m["weight"]) for m in members), 2),
                "shipment_ids": [m["shipment_id"] for m in members],
            }
        )
    return merge_sort(rows, key=lambda row: (-row["shipment_count"], row["corridor"]))


def _day_span(dates: Sequence[int], new_date: int) -> int:
    return max(max(dates), new_date) - min(min(dates), new_date)


class _Group:
    """Mutable group used while clustering."""

    def __init__(self, shipment: Mapping[str, Any]) -> None:
        self.members: List[Dict[str, Any]] = [dict(shipment)]
        self.corridor: List[str] = route_of(shipment)
        self.booking_days = [parse_date(shipment["booking_date"]).toordinal()]
        self.delivery_days = [parse_date(shipment["expected_delivery_date"]).toordinal()]
        self.weight = float(shipment["weight"])
        self.volume = float(shipment["volume"])

    def add(self, shipment: Mapping[str, Any], corridor: List[str]) -> None:
        self.members.append(dict(shipment))
        self.corridor = corridor
        self.booking_days.append(parse_date(shipment["booking_date"]).toordinal())
        self.delivery_days.append(parse_date(shipment["expected_delivery_date"]).toordinal())
        self.weight += float(shipment["weight"])
        self.volume += float(shipment["volume"])


def group_compatible_shipments(
    shipments: Sequence[Mapping[str, Any]],
    max_booking_gap_days: int = 5,
    max_delivery_gap_days: int = 3,
    min_corridor_nodes: int = 2,
    max_weight: Optional[float] = None,
    max_volume: Optional[float] = None,
) -> Dict[str, Any]:
    """Cluster eligible shipments into route-compatible groups.

    Returns ``{"groups": [...], "ineligible": [...], "parameters": {...}}``.
    Shipments that fit no existing group start their own (possibly single)
    group, so every eligible shipment appears in exactly one group.
    """
    eligible = [s for s in shipments if s.get("status") in CONSOLIDATABLE_STATUSES]
    ineligible = [dict(s) for s in shipments if s.get("status") not in CONSOLIDATABLE_STATUSES]

    # Longer routes first make better anchors; ties by priority then id.
    ordered = merge_sort(
        eligible,
        key=lambda s: (-len(route_of(s)), -int(s["priority"]), parse_date(s["booking_date"]).toordinal(), s["shipment_id"]),
    )

    clusters: List[_Group] = []
    for shipment in ordered:
        route = route_of(shipment)
        booking_day = parse_date(shipment["booking_date"]).toordinal()
        delivery_day = parse_date(shipment["expected_delivery_date"]).toordinal()
        weight, volume = float(shipment["weight"]), float(shipment["volume"])

        best_cluster: Optional[_Group] = None
        best_corridor: List[str] = []
        for cluster in clusters:
            if _day_span(cluster.booking_days, booking_day) > max_booking_gap_days:
                continue
            if _day_span(cluster.delivery_days, delivery_day) > max_delivery_gap_days:
                continue
            if max_weight is not None and cluster.weight + weight > max_weight:
                continue
            if max_volume is not None and cluster.volume + volume > max_volume:
                continue
            corridor = longest_common_subpath(cluster.corridor, route)
            if len(corridor) < min_corridor_nodes:
                continue
            if len(corridor) > len(best_corridor):  # prefer the tightest route match
                best_cluster, best_corridor = cluster, corridor
        if best_cluster is None:
            clusters.append(_Group(shipment))
        else:
            best_cluster.add(shipment, best_corridor)

    groups = [_finalise_group(index + 1, cluster, max_weight, max_volume) for index, cluster in enumerate(clusters)]
    groups = merge_sort(groups, key=lambda g: (-g["shipment_count"], -g["total_priority_score"], g["group_id"]))
    return {
        "groups": groups,
        "ineligible": ineligible,
        "parameters": {
            "max_booking_gap_days": max_booking_gap_days,
            "max_delivery_gap_days": max_delivery_gap_days,
            "min_corridor_nodes": min_corridor_nodes,
            "max_weight": max_weight,
            "max_volume": max_volume,
        },
    }


def _finalise_group(
    number: int, cluster: _Group, max_weight: Optional[float], max_volume: Optional[float]
) -> Dict[str, Any]:
    lead_route = max((route_of(m) for m in cluster.members), key=len)
    position = {city: index for index, city in enumerate(lead_route)}
    members = merge_sort(
        cluster.members,
        key=lambda m: (
            position.get(m["destination"], len(lead_route)),
            parse_date(m["expected_delivery_date"]).toordinal(),
            m["shipment_id"],
        ),
    )
    stop_numbers: Dict[str, int] = {}
    for member in members:
        stop_numbers.setdefault(member["destination"], len(stop_numbers) + 1)
        member["stop_sequence"] = stop_numbers[member["destination"]]
        member["priority_score"] = priority_score(member)
    weight = round(cluster.weight, 2)
    volume = round(cluster.volume, 2)
    return {
        "group_id": f"GRP-{number:03d}",
        "corridor": list(cluster.corridor),
        "corridor_text": route_text(cluster.corridor),
        "shipment_count": len(members),
        "shipment_ids": [m["shipment_id"] for m in members],
        "companies": merge_sort({m["company_name"] for m in members}),
        "stops": list(stop_numbers),
        "total_weight": weight,
        "total_volume": volume,
        "total_priority_score": sum(m["priority_score"] for m in members),
        "earliest_delivery": min(m["expected_delivery_date"] for m in members),
        "latest_delivery": max(m["expected_delivery_date"] for m in members),
        "exceeds_cap": bool(
            (max_weight is not None and weight > max_weight)
            or (max_volume is not None and volume > max_volume)
        ),
        "shipments": members,
    }
