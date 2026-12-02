"""FreightGrid - Module 1: Freight Operations, Shipment Management & Consolidation.

Integration contract (exact public API):

    load_shipments()                       -> list[dict]
    add_shipments(data)                    -> dict  (accepted / rejected / errors)
    get_shipments()                        -> list[dict]
    sort_shipments(data, algorithm, field) -> list[dict]
    search_shipment(shipment_id)           -> dict | None
    group_shipments(data)                  -> dict  ({"groups": [...], ...})
    select_shipments(vehicle, shipments)   -> dict
    get_consolidated_manifest()            -> list[dict]
    render_freight_operations()            -> None  (draws the Streamlit UI)

The module depends only on the ``shared`` layer (never on transport_network or dsa_lab) and defines no
Streamlit entry point of its own: the host application calls
``render_freight_operations()`` from its own page.
"""

from __future__ import annotations

from shared.constants import STATUS_VALUES
from shared.schemas import COMPANY_COLUMNS, SHIPMENT_COLUMNS, VEHICLE_COLUMNS, Vehicle
from .service import (
    FreightService,
    add_shipments,
    get_consolidated_manifest,
    get_service,
    get_shipments,
    group_shipments,
    load_shipments,
    search_shipment,
    select_shipments,
    set_data_directory,
    sort_shipments,
)


def render_freight_operations() -> None:
    """Render the Freight Operations module (all nine pages) with Streamlit.

    Imported lazily so that using the business-logic functions never requires
    Streamlit to be installed or initialised.
    """
    from .ui import render_freight_operations as _render

    _render()


__all__ = [
    "COMPANY_COLUMNS",
    "SHIPMENT_COLUMNS",
    "STATUS_VALUES",
    "VEHICLE_COLUMNS",
    "Vehicle",
    "FreightService",
    "add_shipments",
    "get_consolidated_manifest",
    "get_service",
    "get_shipments",
    "group_shipments",
    "load_shipments",
    "render_freight_operations",
    "search_shipment",
    "select_shipments",
    "set_data_directory",
    "sort_shipments",
]
