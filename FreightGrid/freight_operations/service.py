"""Business logic for Freight Operations (no Streamlit code in here).

``FreightService`` holds the freight algorithms' orchestration (search index, grouping, packing and
manifest planning). All data (companies, shipments, vehicles, manifest) lives in the shared
``DataManager`` so Freight Operations, the Transport Network and the DSA Laboratory always see the
same records. The module level functions at the bottom (``load_shipments``, ``add_shipments`` ...)
use one shared default service and are what ``freight_operations/__init__.py`` exposes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import pandas as pd

from shared.constants import CONSOLIDATABLE_STATUSES, STATUS_VALUES
from shared.data_manager import DataManager, get_data_manager, manifest_to_csv_text
from shared.schemas import Vehicle, is_missing, parse_date, priority_score

from . import consolidation, packing
from .hashing import HashTable, build_index
from .searching import (
    SearchResult,
    binary_search,
    collect_equal_neighbours,
    interpolation_search,
    is_sorted,
    linear_search,
)
from .sorting import comparison_key, merge_sort, sort_records

Records = Sequence[Mapping[str, Any]]
SEARCH_FIELDS = ("shipment_id", "weight", "volume", "priority", "booking_date", "expected_delivery_date")


class FreightService:
    """Stateless-ish facade over freight operations; data is owned by the DataManager."""

    def __init__(self, source: Optional[Union[DataManager, str, Path]] = None) -> None:
        """``source`` may be a DataManager, a data folder path, or None for the shared manager."""
        if isinstance(source, DataManager):
            self.dm = source
        elif source is not None:
            self.dm = DataManager(source)
        else:
            self.dm = get_data_manager()
        self._index: Optional[HashTable] = None
        self._index_version = -1

    # ------------------------------------------------------------------ plumbing
    @property
    def data_dir(self) -> Path:
        return self.dm.data_dir

    @property
    def load_warnings(self) -> List[str]:
        return self.dm.load_warnings

    def _shipment_index(self) -> HashTable:
        """Hash index by shipment_id, rebuilt automatically when the shared data changed."""
        if self._index is None or self._index_version != self.dm.version:
            self._index = build_index(self.dm.get_shipments(), lambda s: s["shipment_id"])
            self._index_version = self.dm.version
        return self._index

    # -------------------------------------------------------------- companies
    def get_companies(self) -> List[Dict[str, Any]]:
        return self.dm.get_companies()

    def company_names(self) -> Dict[str, str]:
        return self.dm.company_names()

    def add_company(self, company_id: str, company_name: str, headquarters: str,
                    booking_branches: Union[str, Sequence[str]], delivery_branches: Union[str, Sequence[str]]) -> Dict[str, Any]:
        """Register a PTL company. Raises ValueError for blank / duplicate ids."""
        return self.dm.add_company(company_id, company_name, headquarters, booking_branches, delivery_branches)

    # -------------------------------------------------------------- shipments
    def load_shipments(self) -> List[Dict[str, Any]]:
        """(Re)load the persisted shipments and return them."""
        return self.dm.load_shipments()

    def get_shipments(self, origin: Optional[str] = None, destination: Optional[str] = None,
                      status: Optional[str] = None, company_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Copy of the shipments, optionally filtered (None = no filter)."""
        return self.filter_shipments(self.dm.get_shipments(), origin, destination, status, company_id)

    @staticmethod
    def filter_shipments(data: Records, origin: Optional[str] = None, destination: Optional[str] = None,
                         status: Optional[str] = None, company_id: Optional[str] = None) -> List[Dict[str, Any]]:
        from shared.schemas import normalize_city

        result = []
        for shipment in data:
            if origin and shipment["origin"] != normalize_city(origin):
                continue
            if destination and shipment["destination"] != normalize_city(destination):
                continue
            if status and shipment["status"] != status:
                continue
            if company_id and shipment["company_id"] != str(company_id).upper():
                continue
            copy = dict(shipment)
            copy["intermediate_hubs"] = list(shipment.get("intermediate_hubs") or [])
            result.append(copy)
        return result

    def add_shipments(self, data: Union[Records, pd.DataFrame]) -> Dict[str, Any]:
        """Validate and append shipments; duplicates of existing ids are rejected.
        Returns ``{"accepted", "rejected", "errors", "warnings"}``."""
        return self.dm.add_shipments(data)

    def import_csv(self, source: Any, filename: str = "upload") -> Dict[str, Any]:
        """Import a shipment CSV; file-level problems are reported in ``file_error``."""
        return self.dm.import_csv(source, filename)

    def update_shipment(self, shipment_id: str, **changes: Any) -> Dict[str, Any]:
        """Edit a shipment (status, priority, dates ...). Clears any stale manifest."""
        return self.dm.update_shipment(shipment_id, **changes)

    def clear_shipments(self) -> None:
        self.dm.clear_shipments()

    def reset_to_sample_data(self) -> None:
        self.dm.reset_to_sample()

    def search_shipment(self, shipment_id: str) -> Optional[Dict[str, Any]]:
        """Look up one shipment by id using the hash index (average O(1))."""
        if is_missing(shipment_id):
            return None
        matches = self._shipment_index().get(str(shipment_id).strip())
        return dict(matches[0]) if matches else None

    # ---------------------------------------------------------------- sorting
    @staticmethod
    def sort_shipments(data: Records, algorithm: str, field: str, reverse: bool = False) -> List[Dict[str, Any]]:
        """Sort shipments with one of our own algorithms (see ``sorting.py``)."""
        return sort_records(data, algorithm, field, reverse)

    # -------------------------------------------------------------- searching
    @staticmethod
    def _typed_target(field: str, text: str) -> Any:
        """Convert what the user typed into the type of the field's search key."""
        text = str(text).strip()
        if field in ("weight", "volume"):
            return float(text)
        if field == "priority":
            return int(text)
        if field in ("booking_date", "expected_delivery_date"):
            return parse_date(text).toordinal()
        return text

    def search_in_field(self, field: str, value: str, algorithm: str, data: Optional[Records] = None,
                        presort: bool = True) -> Dict[str, Any]:
        """Search records whose ``field`` equals ``value`` with 'linear', 'binary', 'interpolation' or 'hash'.

        Binary / interpolation need sorted data: with ``presort=True`` the records are merge-sorted
        by the field first; with ``presort=False`` they are searched as given (to demonstrate the
        failure on unsorted data). Returns matches, comparisons and diagnostics.
        """
        if field not in SEARCH_FIELDS:
            raise ValueError(f"search field must be one of {list(SEARCH_FIELDS)}")
        records = list(self.dm.get_shipments() if data is None else data)
        algorithm = algorithm.lower()
        if algorithm not in ("linear", "binary", "interpolation", "hash"):
            raise ValueError("algorithm must be linear, binary, interpolation or hash")
        try:
            target = self._typed_target(field, value)
        except ValueError as exc:
            raise ValueError(f"'{value}' is not a valid {field}: {exc}") from exc

        key_function = comparison_key(field)
        sorted_first = False
        if algorithm in ("binary", "interpolation") and presort:
            records = merge_sort(records, key=key_function)
            sorted_first = True
        keys = [key_function(r) for r in records]
        was_sorted = is_sorted(keys)

        if algorithm == "hash":
            table = build_index(records, key_function)
            matches = [dict(r) for r in (table.get(target) or [])]
            return self._search_report(algorithm, field, value, matches, 1, was_sorted, sorted_first,
                                       extra={"hash_stats": table.stats()})
        if algorithm == "interpolation" and field == "shipment_id":
            raise ValueError("Interpolation Search needs numeric keys; choose weight, volume, priority or a date.")
        if algorithm == "linear":
            outcome: SearchResult = linear_search(keys, target)
        elif algorithm == "binary":
            outcome = binary_search(keys, target)
        else:
            outcome = interpolation_search(keys, target)
        if outcome.found:
            indices = collect_equal_neighbours(keys, outcome.index) if algorithm != "linear" else [
                i for i, k in enumerate(keys) if k == target
            ]
            matches = [dict(records[i]) for i in indices]
        else:
            matches = []
        return self._search_report(algorithm, field, value, matches, outcome.comparisons, was_sorted, sorted_first)

    @staticmethod
    def _search_report(algorithm, field, value, matches, comparisons, was_sorted, sorted_first, extra=None):
        report = {
            "algorithm": algorithm,
            "field": field,
            "value": value,
            "matches": matches,
            "comparisons": comparisons,
            "data_was_sorted": was_sorted,
            "sorted_before_search": sorted_first,
        }
        if algorithm in ("binary", "interpolation") and not was_sorted:
            report["warning"] = (
                f"{algorithm.title()} Search ran on UNSORTED data - the result may be wrong "
                "(it can miss values that are present)."
            )
        report.update(extra or {})
        return report

    # --------------------------------------------------------------- grouping
    def group_shipments(self, data: Optional[Records] = None, **options: Any) -> Dict[str, Any]:
        """Group route-compatible shipments. See ``consolidation.group_compatible_shipments``."""
        source = self.dm.get_shipments() if data is None else data
        return consolidation.group_compatible_shipments(source, **options)

    @staticmethod
    def shipments_by_destination(data: Records) -> Dict[str, List[Dict[str, Any]]]:
        return consolidation.group_by_destination(data)

    @staticmethod
    def route_corridors(data: Records, min_shipments: int = 2) -> List[Dict[str, Any]]:
        return consolidation.find_route_corridors(data, min_shipments)

    # ---------------------------------------------------------------- vehicles
    def get_vehicles(self) -> List[Dict[str, Any]]:
        return self.dm.get_vehicles()

    def add_vehicle(self, vehicle_id: str, vehicle_type: str, max_weight: float, max_volume: float) -> Dict[str, Any]:
        return self.dm.add_vehicle(vehicle_id, vehicle_type, max_weight, max_volume)

    def set_vehicle_status(self, vehicle_id: str, status: str) -> None:
        self.dm.set_vehicle_status(vehicle_id, status)

    @staticmethod
    def select_shipments(vehicle: Union[Vehicle, Mapping[str, Any]], shipments: Records) -> Dict[str, Any]:
        """Pick the best-scoring subset that fits the vehicle (weight + volume)."""
        return packing.select_shipments(vehicle, shipments)

    @staticmethod
    def compare_single_capacity(vehicle: Union[Vehicle, Mapping[str, Any]], shipments: Records) -> Dict[str, Any]:
        """Educational weight-only Knapsack (tabulation and memoization) next to the real constraints."""
        return packing.compare_single_capacity(vehicle, shipments)

    # ---------------------------------------------------------------- planning
    def clear_plan(self) -> None:
        """Release all vehicles and delete the manifest."""
        self.dm.clear_plan()

    def plan_consolidation(self, groups: Optional[Sequence[Mapping[str, Any]]] = None, min_group_size: int = 2,
                           **group_options: Any) -> Dict[str, Any]:
        """Assign groups of compatible shipments to available vehicles.

        For each group (largest first): use the smallest available vehicle that holds everything
        left in the group, otherwise the largest available vehicle and let the Knapsack choose the
        best subset; repeat for what is left. Builds the manifest and marks vehicles 'Assigned'.
        Groups smaller than ``min_group_size`` (default 2) are not consolidated (a lone shipment has
        no partner) and are reported as unassigned.
        """
        self.dm.clear_plan()
        if groups is None:
            groups = self.group_shipments(**group_options)["groups"]
        vehicles = self.dm.get_vehicles()
        available = [Vehicle.from_any(v) for v in vehicles if v["current_status"] == "Available"]
        available = merge_sort(available, key=lambda v: (v.maximum_weight_capacity, v.maximum_volume_capacity))
        rows: List[Dict[str, Any]] = []
        unassigned: List[Dict[str, Any]] = []
        assigned_state: Dict[str, Vehicle] = {}

        for group in groups:
            remaining = [dict(s, priority_score=priority_score(s)) for s in group["shipments"]]
            if len(remaining) < min_group_size:
                unassigned.extend(dict(s, group_id=group["group_id"], reason="no compatible partner") for s in remaining)
                continue
            while remaining:
                if not available:
                    unassigned.extend(dict(s, group_id=group["group_id"], reason="no available vehicle") for s in remaining)
                    break
                total_weight = sum(float(s["weight"]) for s in remaining)
                total_volume = sum(float(s["volume"]) for s in remaining)
                fitting = [v for v in available
                           if v.maximum_weight_capacity >= total_weight and v.maximum_volume_capacity >= total_volume]
                vehicle = fitting[0] if fitting else available[-1]
                outcome = packing.select_shipments(vehicle, remaining)
                if not outcome["selected"]:  # nothing fits even the biggest vehicle
                    unassigned.extend(dict(s, group_id=group["group_id"], reason="does not fit any vehicle") for s in remaining)
                    break
                available.remove(vehicle)
                chosen_ids = {s["shipment_id"] for s in outcome["selected"]}
                vehicle.current_status = "Assigned"
                vehicle.assigned_shipments = merge_sort(chosen_ids)
                assigned_state[vehicle.vehicle_id] = vehicle
                for shipment in outcome["selected"]:
                    rows.append(self._manifest_row(vehicle, group, shipment))
                remaining = [s for s in remaining if s["shipment_id"] not in chosen_ids]

        self.dm.save_vehicles([assigned_state.get(v["vehicle_id"], Vehicle.from_any(v)).to_dict() for v in vehicles])
        self.dm.set_manifest(rows)
        return {
            "vehicles_used": len({r["vehicle_id"] for r in rows}),
            "shipments_assigned": len(rows),
            "shipments_unassigned": len(unassigned),
            "unassigned": unassigned,
        }

    @staticmethod
    def _manifest_row(vehicle: Vehicle, group: Mapping[str, Any], shipment: Mapping[str, Any]) -> Dict[str, Any]:
        return {
            "manifest_id": f"MAN-{vehicle.vehicle_id}",
            "vehicle_id": vehicle.vehicle_id,
            "vehicle_type": vehicle.vehicle_type,
            "group_id": group["group_id"],
            "corridor": group["corridor_text"],
            "stop_sequence": shipment.get("stop_sequence", 1),
            "shipment_id": shipment["shipment_id"],
            "company_name": shipment["company_name"],
            "origin": shipment["origin"],
            "destination": shipment["destination"],
            "weight": float(shipment["weight"]),
            "volume": float(shipment["volume"]),
            "priority": int(shipment["priority"]),
            "priority_score": int(shipment.get("priority_score", priority_score(shipment))),
            "expected_delivery_date": shipment["expected_delivery_date"],
            "status": shipment["status"],
        }

    def get_consolidated_manifest(self) -> List[Dict[str, Any]]:
        """Manifest rows (one per assigned shipment), ordered by vehicle then stop."""
        return merge_sort(self.dm.get_manifest(), key=lambda r: (r["manifest_id"], r["stop_sequence"], r["shipment_id"]))

    def manifest_summary(self) -> List[Dict[str, Any]]:
        """One line per manifest: totals and capacity utilisation."""
        by_vehicle = {v["vehicle_id"]: v for v in self.dm.get_vehicles()}
        summary: Dict[str, Dict[str, Any]] = {}
        for row in self.dm.get_manifest():
            entry = summary.setdefault(row["manifest_id"], {
                "manifest_id": row["manifest_id"], "vehicle_id": row["vehicle_id"],
                "vehicle_type": row["vehicle_type"], "corridor": row["corridor"],
                "shipments": 0, "total_weight": 0.0, "total_volume": 0.0, "total_priority_score": 0,
            })
            entry["shipments"] += 1
            entry["total_weight"] = round(entry["total_weight"] + row["weight"], 2)
            entry["total_volume"] = round(entry["total_volume"] + row["volume"], 3)
            entry["total_priority_score"] += row["priority_score"]
        for entry in summary.values():
            vehicle = by_vehicle.get(entry["vehicle_id"])
            if vehicle:
                cap_w, cap_v = vehicle["maximum_weight_capacity"], vehicle["maximum_volume_capacity"]
                entry["weight_utilization_pct"] = round(100 * entry["total_weight"] / cap_w, 1)
                entry["volume_utilization_pct"] = round(100 * entry["total_volume"] / cap_v, 1)
                entry["remaining_weight_kg"] = round(cap_w - entry["total_weight"], 2)
                entry["remaining_volume_m3"] = round(cap_v - entry["total_volume"], 3)
        return list(summary.values())

    def export_manifest_csv(self) -> str:
        """Manifest as CSV text (for download / saving)."""
        return manifest_to_csv_text(self.get_consolidated_manifest())

    # --------------------------------------------------------------- dashboard
    def dashboard_summary(self) -> Dict[str, Any]:
        shipments = self.dm.get_shipments()
        vehicles = self.dm.get_vehicles()
        statuses = {name: 0 for name in STATUS_VALUES}
        for shipment in shipments:
            statuses[shipment["status"]] += 1
        return {
            "companies": len(self.dm.get_companies()),
            "shipments": len(shipments),
            "total_weight_kg": round(sum(float(s["weight"]) for s in shipments), 1),
            "total_volume_m3": round(sum(float(s["volume"]) for s in shipments), 1),
            "consolidatable": sum(statuses[s] for s in CONSOLIDATABLE_STATUSES),
            "vehicles": len(vehicles),
            "vehicles_available": sum(1 for v in vehicles if v["current_status"] == "Available"),
            "manifests": len({r["manifest_id"] for r in self.dm.get_manifest()}),
            "status_counts": statuses,
        }


# ------------------------------------------------------------------------
# Default shared service + the integration functions
# ------------------------------------------------------------------------
_default_service: Optional[FreightService] = None


def get_service() -> FreightService:
    """Shared service bound to the shared DataManager (re-created if the manager was replaced)."""
    global _default_service
    manager = get_data_manager()
    if _default_service is None or _default_service.dm is not manager:
        _default_service = FreightService(manager)
    return _default_service


def set_data_directory(path: Union[str, Path]) -> FreightService:
    """Point the whole application (all modules) at another data folder."""
    from shared.data_manager import set_data_manager

    set_data_manager(DataManager(path))
    return get_service()


def load_shipments() -> List[Dict[str, Any]]:
    """Load the persisted shipments (seeding sample data first time) and return them."""
    return get_service().load_shipments()


def add_shipments(data: Union[Records, pd.DataFrame]) -> Dict[str, Any]:
    """Validate and add shipments; returns accepted / rejected counts and row errors."""
    return get_service().add_shipments(data)


def get_shipments(**filters: Any) -> List[Dict[str, Any]]:
    """Return all shipments, optionally filtered by origin, destination, status, company_id."""
    return get_service().get_shipments(**filters)


def sort_shipments(data: Records, algorithm: str, field: str, reverse: bool = False) -> List[Dict[str, Any]]:
    """Sort ``data`` with 'merge' | 'quick' | 'heap' | 'counting' | 'radix' by ``field``."""
    return FreightService.sort_shipments(data, algorithm, field, reverse)


def search_shipment(shipment_id: str) -> Optional[Dict[str, Any]]:
    """Find one shipment by id (hash index); ``None`` if absent."""
    return get_service().search_shipment(shipment_id)


def group_shipments(data: Optional[Records] = None, **options: Any) -> Dict[str, Any]:
    """Group route-compatible shipments; returns {'groups': [...], 'ineligible': [...], ...}."""
    return get_service().group_shipments(data, **options)


def select_shipments(vehicle: Union[Vehicle, Mapping[str, Any]], shipments: Records) -> Dict[str, Any]:
    """Select the best-priority subset of ``shipments`` that fits ``vehicle``."""
    return FreightService.select_shipments(vehicle, shipments)


def get_consolidated_manifest() -> List[Dict[str, Any]]:
    """Rows of the most recently generated consolidated manifest."""
    return get_service().get_consolidated_manifest()
