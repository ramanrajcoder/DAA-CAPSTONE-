"""Vehicle capacity management and Knapsack-based shipment selection.

Value of a shipment = non-financial priority score (see
``schema.priority_score``). No prices, charges or costs are used anywhere.

Limitations of a simplified single-capacity Knapsack
----------------------------------------------------
* A classic 0/1 Knapsack has ONE capacity. A truck has two (weight AND
  volume). Optimising weight alone can overfill the volume (light, bulky
  cartons) and vice versa. ``select_shipments`` therefore uses the
  two-constraint DP; ``compare_single_capacity`` shows the weight-only
  versions side by side and reports whether they violate volume.
* The DP needs integer sizes. Weights/volumes are rounded UP to a grid
  (conservative) and capacities rounded DOWN, so a selection never overloads
  a vehicle but may leave a sliver unused.
* It ignores route/stop order and loading sequence; compatibility is handled
  earlier by ``grouping``.
* Maximising total priority score may leave a low-priority item behind even
  when it would fit, if a better combination exists; ties go to fewer items.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Union

from .knapsack import (
    knapsack_memoization,
    knapsack_tabulation,
    knapsack_two_constraints,
)
from shared.schemas import Vehicle, priority_score

MAX_WEIGHT_GRID = 400   # DP columns for weight
MAX_VOLUME_GRID = 200   # DP columns for volume

VehicleLike = Union[Vehicle, Mapping[str, Any]]


def _grid_unit(capacity: float, max_cells: int) -> float:
    """Smallest unit so that ``capacity / unit <= max_cells`` (and >= tiny)."""
    return max(capacity / max_cells, 1e-6) if capacity > 0 else 1.0


def select_shipments(
    vehicle: VehicleLike, shipments: Sequence[Mapping[str, Any]]
) -> Dict[str, Any]:
    """Choose the subset of ``shipments`` maximising priority score for ``vehicle``.

    Uses a two-constraint (weight + volume) 0/1 Knapsack by tabulation.
    Never exceeds either capacity.

    Returns a dict with ``selected`` / ``rejected`` shipment lists (each
    carrying ``priority_score``), totals and utilisation percentages.
    """
    truck = Vehicle.from_any(vehicle)
    candidates = [dict(s, priority_score=priority_score(s)) for s in shipments]
    weight_cap, volume_cap = truck.maximum_weight_capacity, truck.maximum_volume_capacity
    if weight_cap <= 0 or volume_cap <= 0:
        raise ValueError("vehicle capacities must be positive")

    weight_unit = _grid_unit(weight_cap, MAX_WEIGHT_GRID)
    volume_unit = _grid_unit(volume_cap, MAX_VOLUME_GRID)
    int_weights = [math.ceil(float(c["weight"]) / weight_unit - 1e-9) for c in candidates]
    int_volumes = [math.ceil(float(c["volume"]) / volume_unit - 1e-9) for c in candidates]
    values = [c["priority_score"] for c in candidates]
    result = knapsack_two_constraints(
        int_weights,
        int_volumes,
        values,
        int(math.floor(weight_cap / weight_unit + 1e-9)),
        int(math.floor(volume_cap / volume_unit + 1e-9)),
    )

    chosen = set(result.selected_indices)
    selected = [candidates[i] for i in range(len(candidates)) if i in chosen]
    rejected = [candidates[i] for i in range(len(candidates)) if i not in chosen]
    total_weight = round(sum(float(s["weight"]) for s in selected), 2)
    total_volume = round(sum(float(s["volume"]) for s in selected), 3)
    # Safety net: rounding rules make this impossible, but never ship an overload.
    if total_weight > weight_cap + 1e-6 or total_volume > volume_cap + 1e-6:
        raise RuntimeError("internal error: selection exceeds vehicle capacity")
    return {
        "vehicle_id": truck.vehicle_id,
        "vehicle_type": truck.vehicle_type,
        "method": "0/1 Knapsack, weight + volume, tabulation",
        "selected": selected,
        "rejected": rejected,
        "total_weight": total_weight,
        "total_volume": total_volume,
        "total_priority_score": int(result.best_value),
        "weight_utilization_pct": round(100 * total_weight / weight_cap, 1),
        "volume_utilization_pct": round(100 * total_volume / volume_cap, 1),
        "grid": {"weight_unit_kg": round(weight_unit, 4), "volume_unit_m3": round(volume_unit, 5)},
    }


def compare_single_capacity(
    vehicle: VehicleLike, shipments: Sequence[Mapping[str, Any]]
) -> Dict[str, Any]:
    """Run the textbook weight-only Knapsack (tabulation AND memoization).

    Weights are whole kilograms (rounded up). Returns both results, whether
    they agree, and whether the chosen load still fits the vehicle's volume.
    """
    truck = Vehicle.from_any(vehicle)
    scores = [priority_score(s) for s in shipments]
    weights = [math.ceil(float(s["weight"])) for s in shipments]
    capacity = int(math.floor(truck.maximum_weight_capacity))
    tabulated = knapsack_tabulation(weights, scores, capacity)
    memoized = knapsack_memoization(weights, scores, capacity)

    def describe(result: Any) -> Dict[str, Any]:
        chosen = [shipments[i] for i in result.selected_indices]
        volume = round(sum(float(s["volume"]) for s in chosen), 3)
        return {
            "best_value": result.best_value,
            "selected_ids": [s["shipment_id"] for s in chosen],
            "total_weight": round(sum(float(s["weight"]) for s in chosen), 2),
            "total_volume": volume,
            "volume_limit_respected": volume <= truck.maximum_volume_capacity + 1e-9,
            "subproblems_computed": result.subproblems_computed,
        }

    tab_info, memo_info = describe(tabulated), describe(memoized)
    return {
        "tabulation": tab_info,
        "memoization": memo_info,
        "same_best_value": tab_info["best_value"] == memo_info["best_value"],
        "note": (
            "Weight-only Knapsack ignores volume. If 'volume_limit_respected' is False the "
            "load would not physically fit; use the two-constraint selection instead."
        ),
    }
