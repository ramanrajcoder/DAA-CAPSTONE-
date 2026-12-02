"""Unified data schema for FreightGrid (the single source of truth for all three modules).

Canonical in-memory records are plain ``dict`` objects:

Company   company_id, company_name, branch_locations[list]  (+ extensions below)
Shipment  shipment_id, company_id, company_name, origin, destination, intermediate_hubs[list],
          weight (kg), volume (m3), priority (1-5), booking_date, expected_delivery_date, status
Location  city_id, city_name, state, hub_type                (+ latitude, longitude for drawing)
Road      source, destination, distance (km), is_bidirectional, route_status
Vehicle   vehicle_id, vehicle_type, maximum_weight_capacity, maximum_volume_capacity,
          current_status, assigned_shipments[list]

Cities are identified by ``city_name`` everywhere (shipment origin / destination / hubs and road
endpoints use the same normalised spelling), which is what links freight data to the network.
In CSV files list fields are pipe separated (``Surat|Jaipur``).

The shipment schema is frozen: do not add or rename its fields.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .constants import (
    DATE_FORMAT,
    DEFAULT_ROUTE_STATUS,
    HUB_SEPARATOR,
    HUB_TYPES,
    ROUTE_STATUSES,
)

# --------------------------------------------------------------------------
# Column definitions
# --------------------------------------------------------------------------
SHIPMENT_COLUMNS: List[str] = [
    "shipment_id",
    "company_id",
    "company_name",
    "origin",
    "destination",
    "intermediate_hubs",
    "weight",
    "volume",
    "priority",
    "booking_date",
    "expected_delivery_date",
    "status",
]

# Required in every CSV row. company_name can be filled from the company registry;
# intermediate_hubs and status have documented defaults.
REQUIRED_SHIPMENT_FIELDS: List[str] = [
    "shipment_id",
    "company_id",
    "origin",
    "destination",
    "weight",
    "volume",
    "priority",
    "booking_date",
    "expected_delivery_date",
]

# company_id / company_name / branch_locations are the shared fields. The other three are
# Freight Operations extensions (kept so no Module 1 functionality is lost): ``booking_branches``
# and ``delivery_branches`` are subsets of ``branch_locations``.
COMPANY_COLUMNS: List[str] = [
    "company_id",
    "company_name",
    "branch_locations",
    "headquarters",
    "booking_branches",
    "delivery_branches",
]

# latitude / longitude are extensions used only to draw the network.
LOCATION_COLUMNS: List[str] = ["city_id", "city_name", "state", "hub_type", "latitude", "longitude"]
ROAD_COLUMNS: List[str] = ["source", "destination", "distance", "is_bidirectional", "route_status"]

VEHICLE_COLUMNS: List[str] = [
    "vehicle_id",
    "vehicle_type",
    "maximum_weight_capacity",  # kilograms
    "maximum_volume_capacity",  # cubic metres
    "current_status",
    "assigned_shipments",       # pipe separated shipment ids
]

MANIFEST_COLUMNS: List[str] = [
    "manifest_id",
    "vehicle_id",
    "vehicle_type",
    "group_id",
    "corridor",
    "stop_sequence",
    "shipment_id",
    "company_name",
    "origin",
    "destination",
    "weight",
    "volume",
    "priority",
    "priority_score",
    "expected_delivery_date",
    "status",
]


# --------------------------------------------------------------------------
# Generic helpers
# --------------------------------------------------------------------------
_MISSING_TOKENS = {"", "nan", "none", "null", "na", "n/a", "nat"}


def is_missing(value: Any) -> bool:
    """True for None, NaN, pandas NA/NaT and blank / 'null'-like strings."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, (list, tuple, dict, set)):
        return False
    return str(value).strip().lower() in _MISSING_TOKENS


def normalize_city(name: Any) -> str:
    """Trim and title-case a city name so 'new  DELHI ' == 'New Delhi'."""
    return " ".join(str(name).split()).title()


def parse_hubs(value: Any) -> List[str]:
    """Convert a CSV cell / list into a clean ordered list of cities (also used for list fields)."""
    if is_missing(value):
        return []
    if isinstance(value, (list, tuple)):
        parts = [str(item) for item in value]
    else:
        text = str(value).replace(";", HUB_SEPARATOR).replace("->", HUB_SEPARATOR)
        parts = text.split(HUB_SEPARATOR)
    return [normalize_city(part) for part in parts if not is_missing(part)]


def parse_id_list(value: Any) -> List[str]:
    """Pipe separated identifiers (shipment ids). Unlike cities, case is preserved."""
    if is_missing(value):
        return []
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if not is_missing(item)]
    return [part.strip() for part in str(value).split(HUB_SEPARATOR) if not is_missing(part)]


def format_hubs(hubs: Sequence[str]) -> str:
    """Inverse of :func:`parse_hubs` / :func:`parse_id_list` (used when writing CSV)."""
    return HUB_SEPARATOR.join(hubs)


def parse_bool(value: Any, default: bool = True) -> bool:
    """Lenient boolean parsing for CSV cells ('yes', 'TRUE', 1 ...)."""
    if is_missing(value):
        return default
    text = str(value).strip().lower()
    if text in ("true", "t", "yes", "y", "1"):
        return True
    if text in ("false", "f", "no", "n", "0"):
        return False
    raise ValueError(f"not a boolean: {value!r}")


def parse_date(value: Any) -> date:
    """Parse ISO (YYYY-MM-DD), DD-MM-YYYY or DD/MM/YYYY into a ``date``."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    for fmt in (DATE_FORMAT, "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"unrecognised date {text!r} (use YYYY-MM-DD)")


# --------------------------------------------------------------------------
# Shipment helpers
# --------------------------------------------------------------------------
def route_of(shipment: Mapping[str, Any]) -> List[str]:
    """Full ordered route: origin, intermediate hubs, destination."""
    hubs = shipment.get("intermediate_hubs") or []
    if isinstance(hubs, str):
        hubs = parse_hubs(hubs)
    return [shipment["origin"], *hubs, shipment["destination"]]


def route_text(route: Sequence[str]) -> str:
    return " → ".join(route)


def transit_window_days(shipment: Mapping[str, Any]) -> int:
    """Days between booking and expected delivery."""
    return (
        parse_date(shipment["expected_delivery_date"]) - parse_date(shipment["booking_date"])
    ).days


def priority_score(shipment: Mapping[str, Any]) -> int:
    """Non-financial value used by the Knapsack.

    ``priority * 20`` plus an urgency bonus (0-10) that grows as the delivery window gets
    shorter. Always a positive integer.
    """
    try:
        window = transit_window_days(shipment)
    except (KeyError, ValueError):
        window = 10
    urgency_bonus = max(0, 10 - max(window, 0))
    return int(shipment["priority"]) * 20 + urgency_bonus


# --------------------------------------------------------------------------
# Dataclasses
# --------------------------------------------------------------------------
@dataclass
class Vehicle:
    """A vehicle with both a weight and a volume constraint."""

    vehicle_id: str
    vehicle_type: str
    maximum_weight_capacity: float
    maximum_volume_capacity: float
    current_status: str = "Available"
    assigned_shipments: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vehicle_id": self.vehicle_id,
            "vehicle_type": self.vehicle_type,
            "maximum_weight_capacity": self.maximum_weight_capacity,
            "maximum_volume_capacity": self.maximum_volume_capacity,
            "current_status": self.current_status,
            "assigned_shipments": list(self.assigned_shipments),
        }

    @classmethod
    def from_any(cls, value: "Vehicle | Mapping[str, Any]") -> "Vehicle":
        """Build a Vehicle from a Vehicle or a mapping with the schema keys."""
        if isinstance(value, Vehicle):
            return value
        try:
            return cls(
                vehicle_id=str(value["vehicle_id"]),
                vehicle_type=str(value.get("vehicle_type", "Truck")),
                maximum_weight_capacity=float(value["maximum_weight_capacity"]),
                maximum_volume_capacity=float(value["maximum_volume_capacity"]),
                current_status=str(value.get("current_status", "Available")),
                assigned_shipments=parse_id_list(value.get("assigned_shipments")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid vehicle definition: {exc!r}") from exc


@dataclass(frozen=True)
class Location:
    """A city / hub of the transport network."""

    city_id: str
    city_name: str
    state: str
    hub_type: str = "Regional Hub"
    latitude: Optional[float] = None
    longitude: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "city_id": self.city_id,
            "city_name": self.city_name,
            "state": self.state,
            "hub_type": self.hub_type,
            "latitude": self.latitude,
            "longitude": self.longitude,
        }


@dataclass(frozen=True)
class Road:
    """A road between two cities (distance in km, no monetary meaning)."""

    source: str
    destination: str
    distance: float
    is_bidirectional: bool = True
    route_status: str = DEFAULT_ROUTE_STATUS

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "destination": self.destination,
            "distance": self.distance,
            "is_bidirectional": self.is_bidirectional,
            "route_status": self.route_status,
        }


# --------------------------------------------------------------------------
# Adapters between schema variants (so no functionality is lost between modules)
# --------------------------------------------------------------------------
def normalize_company(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a canonical company dict from either the shared or the Module 1 style record.

    * ``branch_locations`` missing  -> union of headquarters, booking and delivery branches.
    * ``booking_branches`` / ``delivery_branches`` missing -> default to all ``branch_locations``.
    Raises ValueError when id / name are missing.
    """
    if is_missing(raw.get("company_id")) or is_missing(raw.get("company_name")):
        raise ValueError("company_id and company_name are required")
    headquarters = "" if is_missing(raw.get("headquarters")) else normalize_city(raw["headquarters"])
    booking = parse_hubs(raw.get("booking_branches"))
    delivery = parse_hubs(raw.get("delivery_branches"))
    branches = parse_hubs(raw.get("branch_locations"))
    if not branches:
        for city in ([headquarters] if headquarters else []) + booking + delivery:
            if city not in branches:
                branches.append(city)
    if not branches:
        raise ValueError("a company needs at least one branch location")
    return {
        "company_id": str(raw["company_id"]).strip().upper(),
        "company_name": str(raw["company_name"]).strip(),
        "branch_locations": branches,
        "headquarters": headquarters or branches[0],
        "booking_branches": booking or list(branches),
        "delivery_branches": delivery or list(branches),
    }


def normalize_location(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Canonical location dict; raises ValueError on missing / invalid values."""
    for name in ("city_id", "city_name", "state"):
        if is_missing(raw.get(name)):
            raise ValueError(f"missing value for '{name}'")
    hub_type = str(raw.get("hub_type") or "Regional Hub").strip()
    matches = [h for h in HUB_TYPES if h.lower() == hub_type.lower()]
    if not matches:
        raise ValueError(f"hub_type {hub_type!r} not in {list(HUB_TYPES)}")
    coords = {}
    for axis in ("latitude", "longitude"):
        value = raw.get(axis)
        coords[axis] = None if is_missing(value) else float(value)
    return {
        "city_id": str(raw["city_id"]).strip().upper(),
        "city_name": normalize_city(raw["city_name"]),
        "state": str(raw["state"]).strip(),
        "hub_type": matches[0],
        **coords,
    }


def normalize_road(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Canonical road dict; raises ValueError on missing / invalid values."""
    for name in ("source", "destination", "distance"):
        if is_missing(raw.get(name)):
            raise ValueError(f"missing value for '{name}'")
    source, destination = normalize_city(raw["source"]), normalize_city(raw["destination"])
    if source == destination:
        raise ValueError("a road cannot connect a city to itself")
    try:
        distance = float(str(raw["distance"]).replace(",", ""))
    except ValueError as exc:
        raise ValueError(f"distance {raw['distance']!r} is not a number") from exc
    if not math.isfinite(distance) or distance <= 0:
        raise ValueError(f"distance must be positive (got {raw['distance']!r})")
    status_raw = raw.get("route_status")
    status = DEFAULT_ROUTE_STATUS if is_missing(status_raw) else str(status_raw).strip()
    matches = [s for s in ROUTE_STATUSES if s.lower() == status.lower()]
    if not matches:
        raise ValueError(f"route_status {status!r} not in {list(ROUTE_STATUSES)}")
    return {
        "source": source,
        "destination": destination,
        "distance": round(distance, 3),
        "is_bidirectional": parse_bool(raw.get("is_bidirectional"), default=True),
        "route_status": matches[0],
    }


def to_dsa_lab_records(shipments: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Adapter: shared shipment records -> the flat format used by the DSA Laboratory demos
    (``weight_kg``, ``volume_m3`` and a textual priority class)."""
    classes = {1: "deferred", 2: "deferred", 3: "standard", 4: "express", 5: "express"}
    return [
        {
            "shipment_id": s["shipment_id"],
            "origin": s["origin"],
            "destination": s["destination"],
            "weight_kg": float(s["weight"]),
            "volume_m3": float(s["volume"]),
            "priority": classes[int(s["priority"])],
        }
        for s in shipments
    ]
