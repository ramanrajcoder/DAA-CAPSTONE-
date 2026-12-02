"""Project-wide constants shared by all FreightGrid modules (no module imports here)."""

from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "FreightGrid"
APP_FULL_NAME = "Intelligent PTL Consolidation & Route Planning System"
TAGLINE = "Multiple Networks. One Optimized Delivery System."
SYNTHETIC_DATA_NOTICE = (
    "All companies, shipments, cities' connections and vehicles in this application are synthetic "
    "demonstration data created for an academic project."
)

# ---------------------------------------------------------------- shipments
STATUS_VALUES = ("Booked", "Ready for Dispatch", "In Transit", "Delivered")
DEFAULT_STATUS = "Booked"
# Only these shipments may still be consolidated onto a new vehicle.
CONSOLIDATABLE_STATUSES = ("Booked", "Ready for Dispatch")

PRIORITY_LABELS = {1: "Low", 2: "Normal", 3: "Medium", 4: "High", 5: "Critical"}
MIN_PRIORITY, MAX_PRIORITY = 1, 5

HUB_SEPARATOR = "|"
DATE_FORMAT = "%Y-%m-%d"

# ----------------------------------------------------------------- vehicles
VEHICLE_STATUSES = ("Available", "Assigned", "Maintenance")

# ------------------------------------------------------------------ network
HUB_TYPES = ("Major Hub", "Regional Hub", "Local Hub")
ROUTE_STATUSES = ("Open", "Under Maintenance", "Closed")
DEFAULT_ROUTE_STATUS = "Open"

# --------------------------------------------------------------- file paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Where sample (bundled) data lives. DataManager copies them into the working folder on first run.
BUNDLED_DATA_DIRS = (
    PROJECT_ROOT / "freight_operations" / "data",
    PROJECT_ROOT / "transport_network" / "data",
)
# Working (mutable) data folder; override with FREIGHTGRID_DATA_DIR.
DEFAULT_WORKING_DIR = Path(os.environ.get("FREIGHTGRID_DATA_DIR", PROJECT_ROOT / "data"))

# file names inside a data folder
FILE_COMPANIES = "companies.csv"
FILE_SHIPMENTS = "shipments.csv"
FILE_SAMPLE_SHIPMENTS = "sample_shipments.csv"
FILE_VEHICLES = "vehicles.csv"
FILE_MANIFEST = "manifest.csv"
FILE_LOCATIONS = "locations.csv"
FILE_ROADS = "roads.csv"
