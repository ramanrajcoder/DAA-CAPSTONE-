"""Shared fixtures. Every test uses a temporary data folder, never the bundled/working one."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from freight_operations.service import FreightService  # noqa: E402
from shared.data_manager import DataManager, set_data_manager  # noqa: E402


@pytest.fixture
def service(tmp_path):
    """Service over a fresh temp working folder seeded with the bundled sample data."""
    manager = DataManager(tmp_path / "full")
    set_data_manager(manager)
    return FreightService(manager)


@pytest.fixture
def empty_service(tmp_path):
    """Companies and vehicles but no shipments."""
    manager = DataManager(tmp_path / "empty")
    set_data_manager(manager)
    svc = FreightService(manager)
    svc.clear_shipments()
    return svc


def make_shipment(shipment_id="T-1", origin="Mumbai", destination="Delhi", hubs=(), weight=100.0, volume=1.0,
                  priority=3, booking="2026-11-25", expected="2026-11-29", status="Booked",
                  company_id="SPC", company_name="Swift PTL Carriers"):
    return {
        "shipment_id": shipment_id, "company_id": company_id, "company_name": company_name,
        "origin": origin, "destination": destination, "intermediate_hubs": list(hubs),
        "weight": weight, "volume": volume, "priority": priority,
        "booking_date": booking, "expected_delivery_date": expected, "status": status,
    }
