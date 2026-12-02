import pytest

from freight_operations.consolidation import (
    find_route_corridors, group_by_destination, group_compatible_shipments, longest_common_subpath,
)
from freight_operations.packing import compare_single_capacity, select_shipments
from shared.schemas import Vehicle
from conftest import make_shipment

ROUTE_A = dict(origin="Mumbai", destination="Delhi", hubs=["Surat", "Vadodara", "Jaipur"])


def test_longest_common_subpath():
    assert longest_common_subpath(["A", "B", "C", "D"], ["X", "B", "C", "Y"]) == ["B", "C"]
    assert longest_common_subpath(["A", "B"], ["B", "A"]) in (["A"], ["B"])
    assert longest_common_subpath([], ["A"]) == []
    assert longest_common_subpath(["A", "B", "C"], ["A", "C"]) in (["A"], ["C"])  # contiguous only


def test_same_destination_is_not_enough():
    direct_pune = make_shipment("P", origin="Pune", destination="Delhi")
    direct_kolkata = make_shipment("K", origin="Kolkata", destination="Delhi")
    result = group_compatible_shipments([direct_pune, direct_kolkata])
    assert len(result["groups"]) == 2
    assert len(group_by_destination([direct_pune, direct_kolkata])["Delhi"]) == 2


def test_opposite_directions_never_group():
    forward = make_shipment("F", origin="Mumbai", destination="Vadodara", hubs=["Surat"])
    backward = make_shipment("B", origin="Vadodara", destination="Mumbai", hubs=["Surat"])
    assert len(group_compatible_shipments([forward, backward])["groups"]) == 2


def test_shared_corridor_groups_and_orders_delivery_stops():
    long_trip = make_shipment("L", **ROUTE_A)
    short_trip = make_shipment("S", origin="Surat", destination="Vadodara")
    mid_trip = make_shipment("M", origin="Vadodara", destination="Jaipur")
    groups = group_compatible_shipments([long_trip, short_trip, mid_trip])["groups"]
    assert len(groups) == 2  # S and M only meet at Vadodara (1 city) so cannot share a corridor
    big = next(g for g in groups if "L" in g["shipment_ids"])
    assert big["shipment_count"] == 2 and len(big["corridor"]) >= 2
    stops = [(m["shipment_id"], m["stop_sequence"]) for m in big["shipments"]]
    assert stops == sorted(stops, key=lambda item: item[1])


def test_date_windows_split_groups():
    early = make_shipment("E", **ROUTE_A, booking="2026-11-01", expected="2026-11-05")
    late = make_shipment("L", **ROUTE_A, booking="2026-11-20", expected="2026-11-25")
    assert len(group_compatible_shipments([early, late])["groups"]) == 2
    assert len(group_compatible_shipments([early, late], 30, 30)["groups"]) == 1


def test_ineligible_statuses_are_excluded():
    shipments = [make_shipment("A", **ROUTE_A), make_shipment("B", **ROUTE_A, status="Delivered"),
                 make_shipment("C", **ROUTE_A, status="In Transit")]
    result = group_compatible_shipments(shipments)
    assert [g["shipment_ids"] for g in result["groups"]] == [["A"]]
    assert {s["shipment_id"] for s in result["ineligible"]} == {"B", "C"}


def test_capacity_caps_split_groups():
    shipments = [make_shipment(f"S{i}", **ROUTE_A, weight=600) for i in range(3)]
    assert len(group_compatible_shipments(shipments)["groups"]) == 1
    capped = group_compatible_shipments(shipments, max_weight=1000)["groups"]
    assert len(capped) == 3 or all(g["total_weight"] <= 1000 for g in capped)
    assert all(g["total_weight"] <= 1000 for g in capped)


def test_every_eligible_shipment_in_exactly_one_group(service):
    eligible = [s for s in service.get_shipments() if s["status"] in ("Booked", "Ready for Dispatch")]
    result = service.group_shipments()
    ids = [i for g in result["groups"] for i in g["shipment_ids"]]
    assert sorted(ids) == sorted(s["shipment_id"] for s in eligible)
    for group in result["groups"]:
        for member in group["shipments"]:  # corridor must be a contiguous part of every member's route
            route = [member["origin"], *member["intermediate_hubs"], member["destination"]]
            joined = "|".join(route)
            assert "|".join(group["corridor"]) in joined or group["shipment_count"] == 1


def test_empty_input_grouping():
    assert group_compatible_shipments([])["groups"] == []


def test_route_corridors_counts_shared_segments():
    shipments = [make_shipment("A", origin="X", destination="Z", hubs=["Y"]),
                 make_shipment("B", origin="X", destination="Y"),
                 make_shipment("C", origin="Y", destination="Z")]
    corridors = {c["corridor"]: c["shipment_count"] for c in find_route_corridors(shipments)}
    assert corridors == {"X → Y": 2, "Y → Z": 2}


# --------------------------------- packing --------------------------------
TRUCK = {"vehicle_id": "V1", "vehicle_type": "Test", "maximum_weight_capacity": 1000, "maximum_volume_capacity": 10}


def test_selection_never_exceeds_weight_or_volume():
    shipments = [make_shipment(f"S{i}", weight=150 + 40 * i, volume=0.5 + 0.9 * i, priority=1 + i % 5) for i in range(14)]
    outcome = select_shipments(TRUCK, shipments)
    assert outcome["total_weight"] <= 1000 and outcome["total_volume"] <= 10
    assert len(outcome["selected"]) + len(outcome["rejected"]) == len(shipments)


def test_selection_prefers_higher_priority_when_space_is_tight():
    critical = make_shipment("CRIT", weight=900, volume=1, priority=5)
    low_a = make_shipment("LOW-A", weight=500, volume=1, priority=1)
    low_b = make_shipment("LOW-B", weight=500, volume=1, priority=1)
    outcome = select_shipments(TRUCK, [low_a, critical, low_b])
    assert {s["shipment_id"] for s in outcome["selected"]} == {"LOW-A", "LOW-B"} or \
           {s["shipment_id"] for s in outcome["selected"]} == {"CRIT"}
    # two low (40+40 score) beat one critical (100 + bonus) only if their scores are higher; check optimality directly
    scores = {s["shipment_id"]: s["priority_score"] for s in outcome["selected"] + outcome["rejected"]}
    assert outcome["total_priority_score"] == max(scores["CRIT"], scores["LOW-A"] + scores["LOW-B"])


def test_volume_constraint_binds_even_when_weight_is_fine():
    bulky = [make_shipment(f"B{i}", weight=10, volume=4) for i in range(5)]  # 20 m3 total, 50 kg
    outcome = select_shipments(TRUCK, bulky)
    assert len(outcome["selected"]) == 2 and outcome["total_volume"] <= 10


def test_weight_only_knapsack_can_violate_volume_and_is_flagged():
    bulky = [make_shipment(f"B{i}", weight=10, volume=4) for i in range(5)]
    comparison = compare_single_capacity(TRUCK, bulky)
    assert comparison["same_best_value"]
    assert comparison["tabulation"]["volume_limit_respected"] is False


def test_select_edge_cases():
    assert select_shipments(TRUCK, [])["selected"] == []
    too_heavy = make_shipment("H", weight=5000)
    assert select_shipments(TRUCK, [too_heavy])["selected"] == []
    exact = make_shipment("E", weight=1000, volume=10)
    assert len(select_shipments(TRUCK, [exact])["selected"]) == 1
    with pytest.raises(ValueError):
        select_shipments(dict(TRUCK, maximum_weight_capacity=0), [exact])
    with pytest.raises(ValueError):
        select_shipments({"vehicle_id": "x"}, [exact])


def test_vehicle_dataclass_accepts_dicts_and_objects():
    vehicle = Vehicle.from_any(dict(TRUCK, assigned_shipments="A|B"))
    assert vehicle.assigned_shipments == ["A", "B"] and Vehicle.from_any(vehicle) is vehicle
