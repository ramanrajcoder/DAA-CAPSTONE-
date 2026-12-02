"""Deterministic SYNTHETIC demonstration data for FreightGrid.

Run ``python -m shared.demo_data`` to (re)create the bundled CSV files:

* ``freight_operations/data``: companies, 100 shipments, vehicles, per-company upload samples
* ``transport_network/data``:  locations (12 Indian cities) and roads (21 connections)

Everything here is made up for an academic project (fictional companies, approximate road
distances). Shipment routes are generated *along the network's roads*, so freight data and the
network agree: every consecutive pair of cities on a shipment route is an existing, open road in
the right direction.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .constants import PROJECT_ROOT
from .data_manager import (
    save_companies,
    save_locations,
    save_roads,
    save_shipments,
    save_vehicles,
)
from .schemas import COMPANY_COLUMNS, SHIPMENT_COLUMNS

SEED = 2026
SHIPMENT_COUNT = 100
FREIGHT_DATA_DIR = PROJECT_ROOT / "freight_operations" / "data"
NETWORK_DATA_DIR = PROJECT_ROOT / "transport_network" / "data"

# ----------------------------------------------------------------------------- network
CITIES: List[Dict[str, Any]] = [
    {"city_id": "DEL", "city_name": "Delhi", "state": "Delhi", "hub_type": "Major Hub", "latitude": 28.6139, "longitude": 77.2090},
    {"city_id": "GGN", "city_name": "Gurugram", "state": "Haryana", "hub_type": "Local Hub", "latitude": 28.4595, "longitude": 77.0266},
    {"city_id": "JAI", "city_name": "Jaipur", "state": "Rajasthan", "hub_type": "Regional Hub", "latitude": 26.9124, "longitude": 75.7873},
    {"city_id": "AMD", "city_name": "Ahmedabad", "state": "Gujarat", "hub_type": "Major Hub", "latitude": 23.0225, "longitude": 72.5714},
    {"city_id": "BOM", "city_name": "Mumbai", "state": "Maharashtra", "hub_type": "Major Hub", "latitude": 19.0760, "longitude": 72.8777},
    {"city_id": "PNQ", "city_name": "Pune", "state": "Maharashtra", "hub_type": "Regional Hub", "latitude": 18.5204, "longitude": 73.8567},
    {"city_id": "IDR", "city_name": "Indore", "state": "Madhya Pradesh", "hub_type": "Regional Hub", "latitude": 22.7196, "longitude": 75.8577},
    {"city_id": "BPL", "city_name": "Bhopal", "state": "Madhya Pradesh", "hub_type": "Regional Hub", "latitude": 23.2599, "longitude": 77.4126},
    {"city_id": "HYD", "city_name": "Hyderabad", "state": "Telangana", "hub_type": "Major Hub", "latitude": 17.3850, "longitude": 78.4867},
    {"city_id": "BLR", "city_name": "Bengaluru", "state": "Karnataka", "hub_type": "Major Hub", "latitude": 12.9716, "longitude": 77.5946},
    {"city_id": "MAA", "city_name": "Chennai", "state": "Tamil Nadu", "hub_type": "Major Hub", "latitude": 13.0827, "longitude": 80.2707},
    {"city_id": "CCU", "city_name": "Kolkata", "state": "West Bengal", "hub_type": "Major Hub", "latitude": 22.5726, "longitude": 88.3639},
]

# (source, destination, distance_km (approximate), is_bidirectional, route_status)
ROADS: List[Tuple[str, str, float, bool, str]] = [
    ("Delhi", "Gurugram", 30, True, "Open"),
    ("Delhi", "Jaipur", 280, True, "Open"),
    ("Gurugram", "Jaipur", 240, False, "Open"),            # one-way bypass (Gurugram -> Jaipur)
    ("Jaipur", "Ahmedabad", 660, True, "Open"),
    ("Jaipur", "Bhopal", 580, True, "Open"),
    ("Delhi", "Bhopal", 780, True, "Open"),
    ("Ahmedabad", "Mumbai", 530, True, "Open"),
    ("Ahmedabad", "Indore", 400, True, "Open"),
    ("Indore", "Bhopal", 190, True, "Open"),
    ("Indore", "Mumbai", 590, True, "Open"),
    ("Mumbai", "Pune", 150, True, "Open"),
    ("Pune", "Hyderabad", 560, True, "Open"),
    ("Pune", "Bengaluru", 840, True, "Open"),
    ("Bhopal", "Hyderabad", 800, True, "Open"),
    ("Hyderabad", "Bengaluru", 570, True, "Open"),
    ("Hyderabad", "Chennai", 630, True, "Open"),
    ("Bengaluru", "Chennai", 350, True, "Open"),
    ("Hyderabad", "Kolkata", 1500, True, "Open"),
    ("Chennai", "Kolkata", 1670, True, "Open"),
    ("Bhopal", "Kolkata", 1400, True, "Open"),
    ("Indore", "Pune", 600, False, "Under Maintenance"),   # one-way, currently not usable
]

ROAD_RECORDS: List[Dict[str, Any]] = [
    {"source": s, "destination": d, "distance": km, "is_bidirectional": bi, "route_status": st}
    for s, d, km, bi, st in ROADS
]

# Highway corridors used to generate shipment routes (every hop is a road above).
CORRIDORS: List[List[str]] = [
    ["Delhi", "Jaipur", "Ahmedabad", "Mumbai", "Pune"],
    ["Gurugram", "Jaipur", "Ahmedabad", "Mumbai"],
    ["Gurugram", "Delhi", "Bhopal", "Hyderabad"],
    ["Delhi", "Bhopal", "Hyderabad", "Bengaluru", "Chennai"],
    ["Mumbai", "Pune", "Bengaluru", "Chennai"],
    ["Ahmedabad", "Indore", "Bhopal", "Hyderabad"],
    ["Jaipur", "Bhopal", "Hyderabad", "Chennai"],
    ["Delhi", "Bhopal", "Kolkata"],
    ["Hyderabad", "Kolkata"],
    ["Chennai", "Kolkata"],
    ["Mumbai", "Indore", "Bhopal"],
]

# ---------------------------------------------------------------------------- companies
COMPANIES: List[Dict[str, Any]] = [
    {"company_id": "SPC", "company_name": "Swift PTL Carriers", "headquarters": "Mumbai",
     "branch_locations": ["Mumbai", "Pune", "Ahmedabad", "Delhi", "Indore"],
     "booking_branches": ["Mumbai", "Pune", "Ahmedabad", "Delhi"], "delivery_branches": ["Mumbai", "Pune", "Ahmedabad"]},
    {"company_id": "BFL", "company_name": "Bharat Freight Lines", "headquarters": "Delhi",
     "branch_locations": ["Delhi", "Gurugram", "Jaipur", "Bhopal"],
     "booking_branches": ["Delhi", "Gurugram", "Jaipur", "Bhopal"], "delivery_branches": ["Delhi", "Gurugram", "Jaipur"]},
    {"company_id": "DCE", "company_name": "Deccan Cargo Express", "headquarters": "Hyderabad",
     "branch_locations": ["Hyderabad", "Bengaluru", "Chennai", "Pune"],
     "booking_branches": ["Hyderabad", "Bengaluru", "Chennai", "Pune"], "delivery_branches": ["Hyderabad", "Bengaluru", "Chennai"]},
    {"company_id": "ERP", "company_name": "Eastern Roadways PTL", "headquarters": "Kolkata",
     "branch_locations": ["Kolkata", "Hyderabad", "Chennai", "Bhopal"],
     "booking_branches": ["Kolkata", "Hyderabad", "Chennai", "Bhopal"], "delivery_branches": ["Kolkata", "Chennai"]},
    {"company_id": "CIM", "company_name": "Central India Movers", "headquarters": "Indore",
     "branch_locations": ["Indore", "Bhopal", "Ahmedabad", "Mumbai", "Jaipur"],
     "booking_branches": ["Indore", "Bhopal", "Ahmedabad", "Mumbai", "Jaipur"], "delivery_branches": ["Indore", "Bhopal"]},
    {"company_id": "SST", "company_name": "Southern Star Transport", "headquarters": "Chennai",
     "branch_locations": ["Chennai", "Bengaluru", "Hyderabad", "Pune"],
     "booking_branches": ["Chennai", "Bengaluru", "Hyderabad", "Pune"], "delivery_branches": ["Chennai", "Bengaluru"]},
]

VEHICLE_TYPES: List[Tuple[str, float, float]] = [
    ("Mini Truck", 1500, 9),
    ("LCV 14ft", 3500, 18),
    ("Truck 19ft", 7500, 32),
    ("Truck 24ft", 10000, 42),
    ("Container 32ft", 15000, 60),
]
VEHICLE_PLAN = [0, 1, 1, 2, 2, 3, 4, 1]  # index into VEHICLE_TYPES; the last one is in maintenance


def generate_vehicles() -> List[Dict[str, Any]]:
    vehicles = []
    for number, type_index in enumerate(VEHICLE_PLAN, start=1):
        name, weight, volume = VEHICLE_TYPES[type_index]
        vehicles.append(
            {
                "vehicle_id": f"VH-{number:03d}",
                "vehicle_type": name,
                "maximum_weight_capacity": weight,
                "maximum_volume_capacity": volume,
                "current_status": "Maintenance" if number == len(VEHICLE_PLAN) else "Available",
                "assigned_shipments": [],
            }
        )
    return vehicles


# ---------------------------------------------------------------------------- shipments
def _usable_hops() -> set:
    """Directed (a, b) pairs that are open roads."""
    hops = set()
    for source, destination, _, bidirectional, status in ROADS:
        if status != "Open":
            continue
        hops.add((source, destination))
        if bidirectional:
            hops.add((destination, source))
    return hops


def _candidates(booking_branches: List[str]) -> List[Tuple[List[str], int, int]]:
    """(route, start_index, weight) for each corridor direction a company can start from."""
    hops = _usable_hops()
    result = []
    for corridor in CORRIDORS:
        for route, weight in ((corridor, 6), (corridor[::-1], 1)):
            if not all((a, b) in hops for a, b in zip(route, route[1:])):
                continue  # e.g. the one-way Gurugram -> Jaipur road cannot be driven backwards
            for index, city in enumerate(route[:-1]):
                if city in booking_branches:
                    result.append((route, index, weight))
    return result


def generate_shipments(count: int = SHIPMENT_COUNT, seed: int = SEED) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    base_day = date(2026, 11, 24)
    sequence = {c["company_id"]: 10000 for c in COMPANIES}
    shipments: List[Dict[str, Any]] = []
    for _ in range(count):
        company = rng.choice(COMPANIES)
        options = _candidates(company["booking_branches"])
        route, start, _ = rng.choices(options, weights=[o[2] for o in options], k=1)[0]
        end = rng.randint(start + 1, len(route) - 1)
        weight = round(min(2500.0, max(20.0, rng.lognormvariate(5.6, 0.85))), 1)
        volume = round(max(0.05, weight / rng.uniform(110, 350)), 2)
        priority = rng.choices([1, 2, 3, 4, 5], weights=[15, 30, 30, 15, 10], k=1)[0]
        status = rng.choices(["Booked", "Ready for Dispatch", "In Transit", "Delivered"], weights=[62, 14, 14, 10], k=1)[0]
        if status in ("In Transit", "Delivered"):
            booking = base_day - timedelta(days=rng.randint(6, 14))
        else:
            booking = base_day + timedelta(days=rng.randint(0, 5))
        expected = booking + timedelta(days=1 + (end - start) + rng.randint(0, 2))
        sequence[company["company_id"]] += rng.randint(1, 9)
        shipments.append(
            {
                "shipment_id": f"{company['company_id']}-{sequence[company['company_id']]}",
                "company_id": company["company_id"],
                "company_name": company["company_name"],
                "origin": route[start],
                "destination": route[end],
                "intermediate_hubs": route[start + 1 : end],
                "weight": weight,
                "volume": volume,
                "priority": priority,
                "booking_date": booking.isoformat(),
                "expected_delivery_date": expected.isoformat(),
                "status": status,
            }
        )
    return shipments


def _write_invalid_demo(path: Path) -> None:
    """A CSV mixing 3 good rows with deliberately broken ones (for the upload validation demo)."""
    header = ",".join(SHIPMENT_COLUMNS)
    rows = [
        "DEMO-1001,SPC,Swift PTL Carriers,Mumbai,Delhi,Ahmedabad|Jaipur,320,1.8,3,2026-11-26,2026-11-30,Booked",
        "DEMO-1002,BFL,,Delhi,Kolkata,Bhopal,150,0.9,4,2026-11-26,2026-11-30,",
        "DEMO-1003,DCE,Deccan Cargo Express,Hyderabad,Chennai,,480,2.5,Medium,2026-11-27,2026-11-29,Ready for Dispatch",
        "DEMO-1004,SPC,Swift PTL Carriers,Mumbai,,Pune,100,1,2,2026-11-26,2026-11-29,Booked",
        "DEMO-1005,ERP,Eastern Roadways PTL,Kolkata,Chennai,,-50,1,2,2026-11-26,2026-11-29,Booked",
        "DEMO-1006,XXX,Ghost Logistics,Pune,Mumbai,,90,0.5,2,2026-11-26,2026-11-29,Booked",
        "DEMO-1007,CIM,Central India Movers,Indore,Bhopal,,200,1.1,9,2026-11-26,2026-11-29,Booked",
        "DEMO-1008,SST,Southern Star Transport,Chennai,Bengaluru,,250,1.4,2,31-02-2026,2026-11-29,Booked",
        "DEMO-1009,SST,Southern Star Transport,Chennai,Bengaluru,,250,1.4,2,2026-11-29,2026-11-26,Booked",
        "DEMO-1001,SPC,Swift PTL Carriers,Mumbai,Delhi,,320,1.8,3,2026-11-26,2026-11-30,Booked",
    ]
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")


def write_all(freight_dir: Path = FREIGHT_DATA_DIR, network_dir: Path = NETWORK_DATA_DIR) -> None:
    """Write every bundled sample file."""
    freight_dir.mkdir(parents=True, exist_ok=True)
    network_dir.mkdir(parents=True, exist_ok=True)
    shipments = generate_shipments()
    save_companies(COMPANIES, freight_dir / "companies.csv")
    save_shipments(shipments, freight_dir / "sample_shipments.csv")
    save_vehicles(generate_vehicles(), freight_dir / "vehicles.csv")
    upload_dir = freight_dir / "upload_samples"
    upload_dir.mkdir(exist_ok=True)
    for company in COMPANIES:
        own = [s for s in shipments if s["company_id"] == company["company_id"]]
        save_shipments(own, upload_dir / f"{company['company_id']}_shipments.csv")
    _write_invalid_demo(upload_dir / "invalid_shipments_demo.csv")
    save_locations(CITIES, network_dir / "locations.csv")
    save_roads(ROAD_RECORDS, network_dir / "roads.csv")


if __name__ == "__main__":
    write_all()
    print(f"Freight sample data written to {FREIGHT_DATA_DIR}\nNetwork sample data written to {NETWORK_DATA_DIR}")
