"""Validation and normalisation of shared records (shipments, companies, locations, roads).

Policy for missing / invalid values
-----------------------------------
* Required fields missing            -> row rejected with a clear message.
* ``company_name`` missing           -> filled from the company registry.
* ``intermediate_hubs`` missing      -> treated as a direct route ([]).
* ``status`` missing                 -> defaults to "Booked".
* Numbers / dates unparsable         -> row rejected.
* Duplicate ``shipment_id``          -> second occurrence rejected.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from .constants import DEFAULT_STATUS, MAX_PRIORITY, MIN_PRIORITY, PRIORITY_LABELS, STATUS_VALUES
from .schemas import (
    REQUIRED_SHIPMENT_FIELDS,
    SHIPMENT_COLUMNS,
    is_missing,
    normalize_city,
    normalize_company,
    normalize_location,
    normalize_road,
    parse_date,
    parse_hubs,
)

_LABEL_TO_PRIORITY = {label.lower(): number for number, label in PRIORITY_LABELS.items()}


@dataclass
class RowIssue:
    """Why one input row was rejected."""

    row_number: int
    shipment_id: str
    messages: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "row_number": self.row_number,
            "shipment_id": self.shipment_id,
            "messages": list(self.messages),
        }


@dataclass
class ValidationReport:
    """Outcome of validating a batch of shipment records."""

    accepted: List[Dict[str, Any]] = field(default_factory=list)
    rejected: List[RowIssue] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def accepted_count(self) -> int:
        return len(self.accepted)

    @property
    def rejected_count(self) -> int:
        return len(self.rejected)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accepted": self.accepted_count,
            "rejected": self.rejected_count,
            "errors": [issue.to_dict() for issue in self.rejected],
            "warnings": list(self.warnings),
        }


def _parse_positive_float(value: Any, name: str, errors: List[str]) -> Optional[float]:
    try:
        number = float(str(value).strip().replace(",", ""))
    except (TypeError, ValueError):
        errors.append(f"{name} {value!r} is not a number")
        return None
    if not math.isfinite(number) or number <= 0:
        errors.append(f"{name} must be a positive number (got {value!r})")
        return None
    return round(number, 3)


def _parse_priority(value: Any, errors: List[str]) -> Optional[int]:
    text = str(value).strip().lower()
    if text in _LABEL_TO_PRIORITY:
        return _LABEL_TO_PRIORITY[text]
    try:
        number = float(text)
    except ValueError:
        errors.append(f"priority {value!r} is not a number 1-5 or a label")
        return None
    if number != int(number) or not MIN_PRIORITY <= int(number) <= MAX_PRIORITY:
        errors.append(f"priority must be an integer {MIN_PRIORITY}-{MAX_PRIORITY} (got {value!r})")
        return None
    return int(number)


def validate_shipment_record(
    raw: Mapping[str, Any],
    company_names: Optional[Mapping[str, str]] = None,
) -> Tuple[Optional[Dict[str, Any]], List[str], List[str]]:
    """Validate one raw record.

    Returns ``(clean_record_or_None, errors, warnings)``.
    ``company_names`` maps company_id -> company_name; when supplied the
    company must be registered.
    """
    errors: List[str] = []
    warnings: List[str] = []

    for name in REQUIRED_SHIPMENT_FIELDS:
        if is_missing(raw.get(name)):
            errors.append(f"missing value for '{name}'")
    if errors:
        return None, errors, warnings

    shipment_id = str(raw["shipment_id"]).strip()
    company_id = str(raw["company_id"]).strip().upper()
    origin = normalize_city(raw["origin"])
    destination = normalize_city(raw["destination"])

    company_name = raw.get("company_name")
    if company_names is not None:
        if company_id not in company_names:
            errors.append(f"company_id '{company_id}' is not a registered PTL company")
        else:
            registered = company_names[company_id]
            if is_missing(company_name):
                company_name = registered
            elif str(company_name).strip() != registered:
                warnings.append(
                    f"company_name '{company_name}' replaced by registered name '{registered}'"
                )
                company_name = registered
    if is_missing(company_name):
        errors.append("missing value for 'company_name'")

    if origin == destination:
        errors.append("origin and destination must be different cities")

    hubs = parse_hubs(raw.get("intermediate_hubs"))
    if origin in hubs or destination in hubs:
        errors.append("intermediate_hubs must not contain the origin or destination")
    if len(set(hubs)) != len(hubs):
        errors.append("intermediate_hubs contains a repeated city")

    weight = _parse_positive_float(raw["weight"], "weight", errors)
    volume = _parse_positive_float(raw["volume"], "volume", errors)
    priority = _parse_priority(raw["priority"], errors)

    booking = expected = None
    try:
        booking = parse_date(raw["booking_date"])
    except ValueError as exc:
        errors.append(f"booking_date: {exc}")
    try:
        expected = parse_date(raw["expected_delivery_date"])
    except ValueError as exc:
        errors.append(f"expected_delivery_date: {exc}")
    if booking and expected and expected < booking:
        errors.append("expected_delivery_date is earlier than booking_date")

    status_raw = raw.get("status")
    if is_missing(status_raw):
        status = DEFAULT_STATUS
        warnings.append("status missing, defaulted to 'Booked'")
    else:
        matches = [s for s in STATUS_VALUES if s.lower() == str(status_raw).strip().lower()]
        if matches:
            status = matches[0]
        else:
            status = DEFAULT_STATUS
            errors.append(f"status {status_raw!r} not in {list(STATUS_VALUES)}")

    if errors:
        return None, errors, warnings

    clean = {
        "shipment_id": shipment_id,
        "company_id": company_id,
        "company_name": str(company_name).strip(),
        "origin": origin,
        "destination": destination,
        "intermediate_hubs": hubs,
        "weight": weight,
        "volume": volume,
        "priority": priority,
        "booking_date": booking.isoformat(),
        "expected_delivery_date": expected.isoformat(),
        "status": status,
    }
    assert list(clean) == SHIPMENT_COLUMNS  # schema guard
    return clean, errors, warnings


def validate_shipments(
    records: Iterable[Mapping[str, Any]],
    existing_ids: Optional[Set[str]] = None,
    company_names: Optional[Mapping[str, str]] = None,
) -> ValidationReport:
    """Validate a batch, rejecting duplicate ids (also against ``existing_ids``)."""
    report = ValidationReport()
    seen: Set[str] = set(existing_ids or ())
    for row_number, raw in enumerate(records, start=1):
        clean, errors, warnings = validate_shipment_record(raw, company_names)
        shown_id = str(raw.get("shipment_id", "")).strip() or "(blank)"
        if clean is not None and clean["shipment_id"] in seen:
            errors = [f"duplicate shipment_id '{clean['shipment_id']}'"]
            clean = None
        if clean is None:
            report.rejected.append(RowIssue(row_number, shown_id, errors))
            continue
        seen.add(clean["shipment_id"])
        report.accepted.append(clean)
        report.warnings.extend(f"row {row_number} ({shown_id}): {w}" for w in warnings)
    return report


# --------------------------------------------------------------------------
# Network / company validation
# --------------------------------------------------------------------------
def validate_locations(records: Iterable[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Normalise locations; returns (valid_locations, error_messages). Duplicate ids / names rejected."""
    valid: List[Dict[str, Any]] = []
    errors: List[str] = []
    seen_ids: Set[str] = set()
    seen_names: Set[str] = set()
    for number, raw in enumerate(records, start=1):
        try:
            location = normalize_location(raw)
        except ValueError as exc:
            errors.append(f"location row {number}: {exc}")
            continue
        if location["city_id"] in seen_ids or location["city_name"] in seen_names:
            errors.append(f"location row {number}: duplicate city '{location['city_name']}'")
            continue
        seen_ids.add(location["city_id"])
        seen_names.add(location["city_name"])
        valid.append(location)
    return valid, errors


def validate_roads(
    records: Iterable[Mapping[str, Any]], known_cities: Optional[Iterable[str]] = None
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Normalise roads; endpoints must be known cities when ``known_cities`` is given.

    A second road between the same pair in the same direction is rejected as a duplicate.
    """
    cities = None if known_cities is None else set(known_cities)
    valid: List[Dict[str, Any]] = []
    errors: List[str] = []
    seen: Set[Tuple[str, str]] = set()
    for number, raw in enumerate(records, start=1):
        try:
            road = normalize_road(raw)
        except ValueError as exc:
            errors.append(f"road row {number}: {exc}")
            continue
        if cities is not None:
            unknown = [c for c in (road["source"], road["destination"]) if c not in cities]
            if unknown:
                errors.append(f"road row {number}: unknown city {', '.join(unknown)}")
                continue
        keys = {(road["source"], road["destination"])}
        if road["is_bidirectional"]:
            keys.add((road["destination"], road["source"]))
        if keys & seen:
            errors.append(f"road row {number}: duplicate road {road['source']} - {road['destination']}")
            continue
        seen |= keys
        valid.append(road)
    return valid, errors


def validate_company(raw: Mapping[str, Any], existing: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Return a canonical company dict or raise ValueError (blank / duplicate id or name)."""
    company = normalize_company(raw)
    if not company["company_id"].replace("_", "").isalnum():
        raise ValueError("company id may contain only letters, digits and underscores")
    if existing is not None:
        if company["company_id"] in existing:
            raise ValueError(f"company id '{company['company_id']}' already exists")
        if company["company_name"].lower() in {name.lower() for name in existing.values()}:
            raise ValueError(f"company name '{company['company_name']}' already exists")
    return company


def unmapped_cities(
    shipments: Iterable[Mapping[str, Any]], known_cities: Iterable[str]
) -> Dict[str, List[str]]:
    """Cities used by shipments (origin, destination, hubs) that are not network locations.

    Returns {city: [shipment ids using it]} - empty when every shipment maps onto the network.
    """
    known = set(known_cities)
    missing: Dict[str, List[str]] = {}
    for shipment in shipments:
        cities = [shipment["origin"], *(shipment.get("intermediate_hubs") or []), shipment["destination"]]
        for city in cities:
            if city not in known:
                ids = missing.setdefault(city, [])
                if shipment["shipment_id"] not in ids:
                    ids.append(shipment["shipment_id"])
    return missing
