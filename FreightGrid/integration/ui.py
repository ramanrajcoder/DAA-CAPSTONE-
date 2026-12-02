"""FreightGrid navigation: one sidebar, 21 sections, each delegating to its module's renderer."""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import pandas as pd
import plotly.express as px
import streamlit as st

import dsa_lab
from freight_operations import ui as fo_ui
from integration.workflow import run_delivery_workflow
from shared.data_manager import get_data_manager
from transport_network import ui as tn_ui
from transport_network.data import network_graph
from transport_network.visualization import network_figure, route_figure

APP_NAME = "FreightGrid"
TAGLINE = "Multiple Networks. One Optimized Delivery System."
SYNTHETIC_NOTE = ("All bundled data is synthetic demo data created for this academic DSA project. "
                  "Nothing here models prices, costs, revenue or payments.")


def _table(data) -> None:
    try:
        st.dataframe(data, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(data, use_container_width=True, hide_index=True)


def _plot(fig) -> None:
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def _tabs(names: List[str]) -> Callable[[], None]:
    """Section made of several DSA Lab sections shown as tabs."""
    def render() -> None:
        for tab, name in zip(st.tabs(names), names):
            with tab:
                dsa_lab.render_dsa_lab_section(name, shipments=get_data_manager().get_shipments())
    return render


def section_dashboard() -> None:
    dm = get_data_manager()
    st.header("FreightGrid Dashboard")
    st.caption(SYNTHETIC_NOTE)
    info = dm.summary()
    cols = st.columns(5)
    for col, (label, key) in zip(cols, [("Companies", "companies"), ("Shipments", "shipments"), ("Cities", "locations"),
                                        ("Roads", "roads"), ("Vehicles", "vehicles")]):
        col.metric(label, info[key])
    shipments = dm.get_shipments()
    left, right = st.columns(2)
    if shipments:
        frame = pd.DataFrame(shipments)
        by_status = frame.groupby("status").size().reset_index(name="shipments")
        left.plotly_chart(px.bar(by_status, x="status", y="shipments", title="Shipments by status"))
        by_company = frame.groupby("company_name").size().reset_index(name="shipments")
        right.plotly_chart(px.bar(by_company, x="company_name", y="shipments", title="Shipments by company"))
    graph = network_graph(dm)
    st.subheader("Road network")
    _plot(network_figure(graph, dm.get_locations(), title="Cities and open roads (km)"))
    st.info("Use the sidebar to open any section. Data you change in one section is visible in all the others.")


def section_workflow() -> None:
    st.header("End-to-End Delivery Workflow")
    st.caption("Import → processing → consolidation → Knapsack vehicle selection → network matching → route planning → output.")
    replan = st.checkbox("Re-run consolidation before planning routes", value=True, key="fg_replan")
    if st.button("Run complete workflow", key="fg_run"):
        st.session_state["fg_result"] = run_delivery_workflow(replan=replan)
    result = st.session_state.get("fg_result")
    if result is None:
        st.info("Press **Run complete workflow** to execute all seven steps on the current data.")
        return
    imp = result.import_summary
    st.subheader("1. Import")
    st.write(f"{imp['shipments']} shipments from {imp['companies']} companies; duplicate ids: {imp['duplicate_ids']}.")
    _table(pd.DataFrame([{"company": k, "shipments": v} for k, v in imp["shipments_per_company"].items()]))
    st.subheader("2. Processing (merge sort by priority)")
    _table(pd.DataFrame(result.processing["sorted_top"])[["shipment_id", "company_name", "origin", "destination", "priority", "priority_score"]])
    st.subheader("3-4. Consolidation and Knapsack vehicle selection")
    _table(pd.DataFrame(result.consolidation["summary"]))
    st.subheader("5. Network matching and connectivity")
    net = result.network
    c = st.columns(4)
    c[0].metric("Valid routes", net["valid_routes"]); c[1].metric("Invalid routes", len(net["invalid_routes"]))
    c[2].metric("Components", net["components"]); c[3].metric("Strongly connected", "yes" if net["strongly_connected"] else "no")
    _table(pd.DataFrame(net["matching"]))
    st.subheader("6. Delivery route planning")
    dm = get_data_manager()
    for item in result.routes:
        plan = item["plan"]
        with st.expander(f"{item['manifest_id']} - depot {item['depot']} - {plan.total_distance:.0f} km ({plan.best_algorithm})"):
            _table(pd.DataFrame(plan.legs))
            _plot(route_figure(dm.get_locations(), dm.get_roads(), plan.full_path, plan.final_order, item["depot"]))
    st.subheader("7. Final output")
    if result.final_rows:
        _table(pd.DataFrame(result.final_rows))
    else:
        st.warning("No manifests to route - add shipments and vehicles first.")
    for warning in result.warnings:
        st.warning(warning)


def _fo(page: str) -> Callable[[], None]:
    return lambda: fo_ui.render_page(page)


def _tn(page: str) -> Callable[[], None]:
    return lambda: tn_ui.render_transport_network(page)


SECTIONS: Dict[str, Callable[[], None]] = {
    "1. Dashboard": section_dashboard,
    "2. Company Management": _fo("Company Management"),
    "3. Shipment Management": _fo("Shipment Management"),
    "4. Shipment Upload": _fo("Shipment Upload"),
    "5. Sorting Laboratory": _fo("Sorting Laboratory"),
    "6. Searching Laboratory": _fo("Searching Laboratory"),
    "7. Shipment Consolidation": _fo("Shipment Consolidation"),
    "8. Vehicle Capacity & Packing": _fo("Vehicle Capacity & Packing"),
    "9. Consolidated Manifest": _fo("Consolidated Manifest"),
    "10. Transportation Network": _tn("Transportation Network"),
    "11. Shortest Path Algorithms": _tn("Shortest Path Algorithms"),
    "12. Route Optimization": _tn("Route Optimization"),
    "13. Delivery Workflow": section_workflow,
    "14. Advanced Data Structures": _tabs(["Advanced Data Structures"]),
    "15. Randomized Algorithms": _tabs(["Randomized Algorithms"]),
    "16. Backtracking & Branch and Bound": _tabs(["Backtracking", "Branch & Bound"]),
    "17. Approximation Algorithms": _tabs(["Approximation Algorithms"]),
    "18. Divide & Conquer, Greedy, Huffman": _tabs(["Divide & Conquer", "Greedy Algorithms", "Huffman Encoding"]),
    "19. Parallel Processing & MapReduce": _tabs(["Parallel Processing", "MapReduce"]),
    "20. Complexity, Amortized & Cache": _tabs(["Complexity Analysis", "Amortized Analysis", "Cache-aware Algorithms"]),
    "21. Engineering, Theory & Benchmarks": _tabs(["Algorithm Engineering", "Real-World Use Cases (Theory)", "Benchmark Dashboard"]),
}


def render_app() -> None:
    """Draw the whole FreightGrid application (the caller owns st.set_page_config)."""
    st.sidebar.title(APP_NAME)
    st.sidebar.caption(TAGLINE)
    section = st.sidebar.radio("Section", list(SECTIONS), key="fg_section")
    SECTIONS[section]()
