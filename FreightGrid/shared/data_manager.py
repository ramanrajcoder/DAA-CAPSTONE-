"""Central data manager: the one place where companies, shipments, vehicles, the manifest and
the transport network (locations + roads) are stored and persisted.

All modules read the same ``DataManager`` instance (see :func:`get_data_manager`), so a change
made in Freight Operations (new shipments, a status update, a generated manifest) is visible to
route planning immediately, and ``version`` changes whenever anything is modified so caches can
be invalidated. Persistence is plain CSV in a working folder (no database); bundled sample data
is copied there the first time it is needed.
"""

from __future__ import annotations

import io
import shutil
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import pandas as pd

from .constants import (
    BUNDLED_DATA_DIRS,
    CONSOLIDATABLE_STATUSES,
    DEFAULT_WORKING_DIR,
    FILE_COMPANIES,
    FILE_LOCATIONS,
    FILE_MANIFEST,
    FILE_ROADS,
    FILE_SAMPLE_SHIPMENTS,
    FILE_SHIPMENTS,
    FILE_VEHICLES,
    ROUTE_STATUSES,
    VEHICLE_STATUSES,
)
from .schemas import (
    COMPANY_COLUMNS,
    LOCATION_COLUMNS,
    MANIFEST_COLUMNS,
    REQUIRED_SHIPMENT_FIELDS,
    ROAD_COLUMNS,
    SHIPMENT_COLUMNS,
    VEHICLE_COLUMNS,
    Vehicle,
    format_hubs,
    is_missing,
    normalize_city,
    parse_hubs,
    parse_id_list,
)
from .validators import (
    unmapped_cities,
    validate_company,
    validate_locations,
    validate_roads,
    validate_shipment_record,
    validate_shipments,
)

# Columns every uploaded shipment CSV must contain.
SHIPMENT_COLUMNS_REQUIRED = list(REQUIRED_SHIPMENT_FIELDS)
CsvSource = Union[str, Path, bytes, BinaryIO]


class CsvFormatError(ValueError):
    """Raised when a file is not a usable CSV for the requested record type."""


# ------------------------------------------------------------------------------ CSV helpers
def _read_bytes(source: CsvSource) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise CsvFormatError(f"file not found: {path}")
        return path.read_bytes()
    data = source.read()
    return data if isinstance(data, bytes) else str(data).encode("utf-8")


def _normalise_header(name: Any) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def read_csv_records(source: CsvSource, required_columns: Sequence[str]) -> List[Dict[str, str]]:
    """Read a CSV into a list of string dicts, raising :class:`CsvFormatError` for empty, binary,
    unparsable or column-deficient files. Header names are matched case-insensitively and extra
    columns are ignored."""
    raw = _read_bytes(source)
    if not raw.strip():
        raise CsvFormatError("the file is empty")
    if b"\x00" in raw[:4096]:
        raise CsvFormatError("the file looks binary, not a CSV text file")
    text = None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise CsvFormatError("could not decode the file as UTF-8 or Windows-1252")
    try:
        frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, skipinitialspace=True)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise CsvFormatError(f"CSV could not be parsed: {exc}") from exc
    frame.columns = [_normalise_header(c) for c in frame.columns]
    missing = [c for c in required_columns if c not in frame.columns]
    if missing:
        raise CsvFormatError(f"missing required column(s): {', '.join(missing)}")
    if frame.empty:
        raise CsvFormatError("the file has a header but no data rows")
    return frame.to_dict(orient="records")


def shipments_to_rows(shipments: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Flatten shipments for CSV / DataFrame display (hubs joined with '|')."""
    rows = []
    for shipment in shipments:
        row = {column: shipment.get(column) for column in SHIPMENT_COLUMNS}
        row["intermediate_hubs"] = format_hubs(shipment.get("intermediate_hubs") or [])
        rows.append(row)
    return rows


def shipments_to_csv_text(shipments: Sequence[Mapping[str, Any]]) -> str:
    return pd.DataFrame(shipments_to_rows(shipments), columns=SHIPMENT_COLUMNS).to_csv(index=False)


def save_shipments(shipments: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(shipments_to_csv_text(shipments), encoding="utf-8")


def companies_to_rows(companies: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for company in companies:
        row = {column: company.get(column, "") for column in COMPANY_COLUMNS}
        for list_column in ("branch_locations", "booking_branches", "delivery_branches"):
            row[list_column] = format_hubs(company.get(list_column) or [])
        rows.append(row)
    return rows


def save_companies(companies: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(companies_to_rows(companies), columns=COMPANY_COLUMNS).to_csv(path, index=False)


def vehicles_to_rows(vehicles: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for vehicle in vehicles:
        row = {column: vehicle.get(column) for column in VEHICLE_COLUMNS}
        row["assigned_shipments"] = format_hubs(vehicle.get("assigned_shipments") or [])
        rows.append(row)
    return rows


def save_vehicles(vehicles: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(vehicles_to_rows(vehicles), columns=VEHICLE_COLUMNS).to_csv(path, index=False)


def save_locations(locations: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(locations), columns=LOCATION_COLUMNS).to_csv(path, index=False)


def save_roads(roads: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(roads), columns=ROAD_COLUMNS).to_csv(path, index=False)


def manifest_to_csv_text(rows: Sequence[Mapping[str, Any]]) -> str:
    return pd.DataFrame(list(rows), columns=MANIFEST_COLUMNS).to_csv(index=False)


def save_manifest(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest_to_csv_text(rows), encoding="utf-8")


def load_manifest(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file() or not path.read_text(encoding="utf-8").strip():
        return []
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows = frame.to_dict(orient="records")
    for row in rows:
        for numeric in ("weight", "volume"):
            row[numeric] = float(row[numeric])
        for integer in ("priority", "priority_score", "stop_sequence"):
            row[integer] = int(float(row[integer]))
    return rows


# --------------------------------------------------------------------------- DataManager
class DataManager:
    """Owns and persists every shared dataset. Use :func:`get_data_manager` for the shared instance."""

    def __init__(
        self,
        data_dir: Optional[Union[str, Path]] = None,
        bundled_dirs: Optional[Sequence[Union[str, Path]]] = None,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_WORKING_DIR
        self.bundled_dirs = [Path(d) for d in (bundled_dirs if bundled_dirs is not None else BUNDLED_DATA_DIRS)]
        self.load_warnings: List[str] = []
        self._version = 0
        self._companies: List[Dict[str, Any]] = []
        self._shipments: List[Dict[str, Any]] = []
        self._vehicles: List[Dict[str, Any]] = []
        self._manifest: List[Dict[str, Any]] = []
        self._locations: List[Dict[str, Any]] = []
        self._roads: List[Dict[str, Any]] = []
        self.load_all()

    # ------------------------------------------------------------------ plumbing
    @property
    def version(self) -> int:
        """Increases on every change; compare it to detect stale caches / plans."""
        return self._version

    def _touch(self) -> None:
        self._version += 1

    def _path(self, name: str) -> Path:
        return self.data_dir / name

    def _bundled(self, name: str) -> Optional[Path]:
        for folder in [self.data_dir, *self.bundled_dirs]:
            candidate = folder / name
            if candidate.exists():
                return candidate
        return None

    def _seed(self, working_name: str, sample_name: Optional[str] = None) -> Path:
        """Return the working file path, copying the bundled sample into place if absent."""
        target = self._path(working_name)
        if not target.exists():
            source = self._bundled(sample_name or working_name)
            if source is not None and source != target:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        return target

    # --------------------------------------------------------------------- loading
    def load_all(self) -> None:
        """(Re)load everything from disk, seeding sample data on first run."""
        self.load_warnings = []
        self._load_companies()
        self._load_network()
        self._load_vehicles()
        self.load_shipments()
        self._manifest = load_manifest(self._path(FILE_MANIFEST))
        self._touch()

    def _load_companies(self) -> None:
        path = self._seed(FILE_COMPANIES)
        self._companies = []
        if not path.exists():
            return
        try:
            rows = read_csv_records(path, ["company_id", "company_name"])
        except CsvFormatError as exc:
            self.load_warnings.append(f"could not load {path.name}: {exc}")
            return
        for number, row in enumerate(rows, start=1):
            try:
                self._companies.append(validate_company(row, {c["company_id"]: c["company_name"] for c in self._companies}))
            except ValueError as exc:
                self.load_warnings.append(f"company row {number} skipped: {exc}")

    def _load_network(self) -> None:
        self._locations, self._roads = [], []
        loc_path, road_path = self._seed(FILE_LOCATIONS), self._seed(FILE_ROADS)
        if loc_path.exists():
            try:
                rows = read_csv_records(loc_path, ["city_id", "city_name", "state"])
                self._locations, errors = validate_locations(rows)
                self.load_warnings.extend(errors)
            except CsvFormatError as exc:
                self.load_warnings.append(f"could not load {loc_path.name}: {exc}")
        if road_path.exists():
            try:
                rows = read_csv_records(road_path, ["source", "destination", "distance"])
                self._roads, errors = validate_roads(rows, [loc["city_name"] for loc in self._locations] or None)
                self.load_warnings.extend(errors)
            except CsvFormatError as exc:
                self.load_warnings.append(f"could not load {road_path.name}: {exc}")

    def _load_vehicles(self) -> None:
        path = self._seed(FILE_VEHICLES)
        self._vehicles = []
        if not path.exists():
            return
        try:
            rows = read_csv_records(path, ["vehicle_id", "vehicle_type", "maximum_weight_capacity", "maximum_volume_capacity"])
        except CsvFormatError as exc:
            self.load_warnings.append(f"could not load {path.name}: {exc}")
            return
        for number, row in enumerate(rows, start=1):
            try:
                vehicle = Vehicle.from_any(
                    {
                        **row,
                        "current_status": row.get("current_status") or "Available",
                        "assigned_shipments": parse_id_list(row.get("assigned_shipments")),
                    }
                ).to_dict()
            except ValueError as exc:
                self.load_warnings.append(f"vehicle row {number} skipped: {exc}")
                continue
            if vehicle["current_status"] not in VEHICLE_STATUSES:
                self.load_warnings.append(f"vehicle {vehicle['vehicle_id']}: unknown status, set to Available")
                vehicle["current_status"] = "Available"
            self._vehicles.append(vehicle)

    def load_shipments(self) -> List[Dict[str, Any]]:
        """(Re)load persisted shipments (seeding the sample set the first time)."""
        path = self._seed(FILE_SHIPMENTS, FILE_SAMPLE_SHIPMENTS)
        self._shipments = []
        if path.exists():
            try:
                rows = read_csv_records(path, ["shipment_id", "origin", "destination"])
                report = validate_shipments(rows)
                self._shipments = report.accepted
                self.load_warnings.extend(
                    f"stored shipment row {issue.row_number} ({issue.shipment_id}) skipped: {'; '.join(issue.messages)}"
                    for issue in report.rejected
                )
            except CsvFormatError as exc:
                self.load_warnings.append(f"could not load {path.name}: {exc}")
        self._touch()
        return self.get_shipments()

    # ------------------------------------------------------------------- companies
    def get_companies(self) -> List[Dict[str, Any]]:
        return [{**c, **{k: list(c[k]) for k in ("branch_locations", "booking_branches", "delivery_branches")}} for c in self._companies]

    def company_names(self) -> Dict[str, str]:
        return {c["company_id"]: c["company_name"] for c in self._companies}

    def add_company(
        self,
        company_id: str,
        company_name: str,
        headquarters: str,
        booking_branches: Union[str, Sequence[str]],
        delivery_branches: Union[str, Sequence[str]],
        branch_locations: Optional[Union[str, Sequence[str]]] = None,
    ) -> Dict[str, Any]:
        """Register a PTL company. Raises ValueError for blank / duplicate ids or names."""
        if is_missing(headquarters):
            raise ValueError("company id, name and headquarters are required")
        booking = parse_hubs(booking_branches)
        if not booking:
            raise ValueError("a company needs at least one booking branch")
        company = validate_company(
            {
                "company_id": company_id,
                "company_name": company_name,
                "headquarters": headquarters,
                "booking_branches": booking,
                "delivery_branches": delivery_branches,
                "branch_locations": branch_locations,
            },
            self.company_names(),
        )
        self._companies.append(company)
        save_companies(self._companies, self._path(FILE_COMPANIES))
        self._touch()
        return dict(company)

    # ------------------------------------------------------------------- shipments
    def get_shipments(self) -> List[Dict[str, Any]]:
        """Copies of all shipments (safe to modify)."""
        return [dict(s, intermediate_hubs=list(s.get("intermediate_hubs") or [])) for s in self._shipments]

    def shipment_ids(self) -> set:
        return {s["shipment_id"] for s in self._shipments}

    def get_shipment(self, shipment_id: str) -> Optional[Dict[str, Any]]:
        for shipment in self._shipments:
            if shipment["shipment_id"] == str(shipment_id).strip():
                return dict(shipment, intermediate_hubs=list(shipment["intermediate_hubs"]))
        return None

    def _persist_shipments(self) -> None:
        save_shipments(self._shipments, self._path(FILE_SHIPMENTS))
        self._touch()

    def add_shipments(self, data: Union[Sequence[Mapping[str, Any]], pd.DataFrame]) -> Dict[str, Any]:
        """Validate and append shipments (list of dicts or DataFrame).

        Existing ids are never overwritten or duplicated: a repeated ``shipment_id`` (within the
        batch or already stored, e.g. the same file imported twice or two companies sending the
        same record) is rejected with a message. Original company and shipment ids are preserved.
        Returns ``{"accepted": n, "rejected": m, "errors": [...], "warnings": [...]}``.
        """
        records = data.to_dict(orient="records") if isinstance(data, pd.DataFrame) else list(data)
        report = validate_shipments(records, existing_ids=self.shipment_ids(), company_names=self.company_names())
        if report.accepted:
            self._shipments.extend(report.accepted)
            self._persist_shipments()
        return report.to_dict()

    def import_csv(self, source: CsvSource, filename: str = "upload") -> Dict[str, Any]:
        """Read a shipment CSV (path, bytes or file-like) and add its valid rows. File-level problems
        are reported in ``file_error`` instead of raising."""
        try:
            rows = read_csv_records(source, SHIPMENT_COLUMNS_REQUIRED)
        except CsvFormatError as exc:
            return {"accepted": 0, "rejected": 0, "errors": [], "warnings": [], "file_error": f"{filename}: {exc}"}
        report = self.add_shipments(rows)
        report["file_error"] = ""
        return report

    def update_shipment(self, shipment_id: str, **changes: Any) -> Dict[str, Any]:
        """Change fields of one shipment (never its id). The merged record is re-validated.

        Because a stored manifest may now be out of date, any generated manifest is cleared and
        vehicles are released. Raises ValueError for unknown ids or invalid values.
        """
        shipment_id = str(shipment_id).strip()
        forbidden = {"shipment_id"} & set(changes)
        if forbidden:
            raise ValueError("shipment_id cannot be changed")
        unknown = set(changes) - set(SHIPMENT_COLUMNS)
        if unknown:
            raise ValueError(f"unknown shipment field(s): {sorted(unknown)}")
        for index, stored in enumerate(self._shipments):
            if stored["shipment_id"] == shipment_id:
                merged = {**stored, **changes}
                clean, errors, _ = validate_shipment_record(merged, self.company_names())
                if clean is None:
                    raise ValueError("; ".join(errors))
                self._shipments[index] = clean
                self._persist_shipments()
                self.clear_plan()
                return dict(clean)
        raise ValueError(f"unknown shipment '{shipment_id}'")

    def remove_shipment(self, shipment_id: str) -> bool:
        """Delete one shipment (and invalidate any manifest). Returns False when it does not exist."""
        before = len(self._shipments)
        self._shipments = [s for s in self._shipments if s["shipment_id"] != str(shipment_id).strip()]
        if len(self._shipments) == before:
            return False
        self._persist_shipments()
        self.clear_plan()
        return True

    def clear_shipments(self) -> None:
        """Remove every shipment (and the manifest built from them)."""
        self._shipments = []
        self._persist_shipments()
        self.clear_plan()

    def reset_to_sample(self) -> None:
        """Discard working data and reload the bundled samples."""
        for name in (FILE_SHIPMENTS, FILE_VEHICLES, FILE_MANIFEST, FILE_COMPANIES, FILE_LOCATIONS, FILE_ROADS):
            self._path(name).unlink(missing_ok=True)
        self.load_all()

    # -------------------------------------------------------------------- vehicles
    def get_vehicles(self) -> List[Dict[str, Any]]:
        return [dict(v, assigned_shipments=list(v["assigned_shipments"])) for v in self._vehicles]

    def save_vehicles(self, vehicles: Sequence[Mapping[str, Any]]) -> None:
        """Replace the stored vehicle list (used by the planner when it assigns shipments)."""
        self._vehicles = [Vehicle.from_any(v).to_dict() for v in vehicles]
        save_vehicles(self._vehicles, self._path(FILE_VEHICLES))
        self._touch()

    def add_vehicle(self, vehicle_id: str, vehicle_type: str, max_weight: float, max_volume: float) -> Dict[str, Any]:
        vehicle_id = str(vehicle_id).strip()
        if is_missing(vehicle_id) or is_missing(vehicle_type):
            raise ValueError("vehicle id and type are required")
        if any(v["vehicle_id"] == vehicle_id for v in self._vehicles):
            raise ValueError(f"vehicle '{vehicle_id}' already exists")
        if float(max_weight) <= 0 or float(max_volume) <= 0:
            raise ValueError("capacities must be positive")
        vehicle = Vehicle(vehicle_id, str(vehicle_type).strip(), float(max_weight), float(max_volume)).to_dict()
        self._vehicles.append(vehicle)
        save_vehicles(self._vehicles, self._path(FILE_VEHICLES))
        self._touch()
        return dict(vehicle)

    def set_vehicle_status(self, vehicle_id: str, status: str) -> None:
        if status not in VEHICLE_STATUSES:
            raise ValueError(f"status must be one of {list(VEHICLE_STATUSES)}")
        for vehicle in self._vehicles:
            if vehicle["vehicle_id"] == vehicle_id:
                vehicle["current_status"] = status
                if status != "Assigned":
                    vehicle["assigned_shipments"] = []
                save_vehicles(self._vehicles, self._path(FILE_VEHICLES))
                self._touch()
                return
        raise ValueError(f"unknown vehicle '{vehicle_id}'")

    # -------------------------------------------------------------------- manifest
    def get_manifest(self) -> List[Dict[str, Any]]:
        return [dict(row) for row in self._manifest]

    def set_manifest(self, rows: Sequence[Mapping[str, Any]]) -> None:
        self._manifest = [dict(r) for r in rows]
        save_manifest(self._manifest, self._path(FILE_MANIFEST))
        self._touch()

    def clear_plan(self) -> None:
        """Release all vehicles and delete the manifest."""
        for vehicle in self._vehicles:
            if vehicle["current_status"] == "Assigned":
                vehicle["current_status"] = "Available"
            vehicle["assigned_shipments"] = []
        save_vehicles(self._vehicles, self._path(FILE_VEHICLES))
        self.set_manifest([])

    # --------------------------------------------------------------------- network
    def get_locations(self) -> List[Dict[str, Any]]:
        return [dict(loc) for loc in self._locations]

    def get_roads(self) -> List[Dict[str, Any]]:
        return [dict(road) for road in self._roads]

    def city_names(self) -> List[str]:
        return [loc["city_name"] for loc in self._locations]

    def set_road_status(self, source: str, destination: str, status: str) -> None:
        """Open / close a road (matches either direction of a bidirectional road)."""
        if status not in ROUTE_STATUSES:
            raise ValueError(f"route_status must be one of {list(ROUTE_STATUSES)}")
        s, d = normalize_city(source), normalize_city(destination)
        for road in self._roads:
            same = road["source"] == s and road["destination"] == d
            reverse = road["is_bidirectional"] and road["source"] == d and road["destination"] == s
            if same or reverse:
                road["route_status"] = status
                save_roads(self._roads, self._path(FILE_ROADS))
                self._touch()
                return
        raise ValueError(f"no road between {s} and {d}")

    def add_road(self, source: str, destination: str, distance: float, is_bidirectional: bool = True,
                 route_status: str = "Open") -> Dict[str, Any]:
        roads, errors = validate_roads(
            [*self._roads, {"source": source, "destination": destination, "distance": distance,
                            "is_bidirectional": is_bidirectional, "route_status": route_status}],
            self.city_names() or None,
        )
        if errors or len(roads) != len(self._roads) + 1:
            raise ValueError("; ".join(errors) or "road could not be added")
        self._roads = roads
        save_roads(self._roads, self._path(FILE_ROADS))
        self._touch()
        return dict(roads[-1])

    def unmapped_cities(self) -> Dict[str, List[str]]:
        """Shipment cities that are not network locations (``{}`` = everything maps to the network)."""
        return unmapped_cities(self._shipments, self.city_names())

    def summary(self) -> Dict[str, Any]:
        return {
            "companies": len(self._companies),
            "shipments": len(self._shipments),
            "consolidatable": sum(1 for s in self._shipments if s["status"] in CONSOLIDATABLE_STATUSES),
            "locations": len(self._locations),
            "roads": len(self._roads),
            "vehicles": len(self._vehicles),
            "manifest_rows": len(self._manifest),
            "version": self._version,
        }


# ------------------------------------------------------------------ shared instance
_default_manager: Optional[DataManager] = None


def get_data_manager() -> DataManager:
    """The shared DataManager used by every module (created on first use)."""
    global _default_manager
    if _default_manager is None:
        _default_manager = DataManager()
    return _default_manager


def set_data_manager(manager: Optional[DataManager]) -> Optional[DataManager]:
    """Install a specific DataManager (tests / host apps). Pass None to reset."""
    global _default_manager
    _default_manager = manager
    return manager
