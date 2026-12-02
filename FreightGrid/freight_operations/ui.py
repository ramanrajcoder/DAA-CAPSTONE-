"""Streamlit UI for Freight Operations (presentation only; logic is in service.py).

The host application calls ``render_freight_operations()`` from its own page.
For stand-alone development this file can also be run directly:

    streamlit run freight_operations/ui.py
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence

import pandas as pd
import plotly.express as px
import streamlit as st

from shared.constants import PRIORITY_LABELS, STATUS_VALUES, VEHICLE_STATUSES
from shared.data_manager import shipments_to_csv_text, shipments_to_rows
from shared.schemas import SHIPMENT_COLUMNS, route_text

from . import service as freight_service
from .dynamic_programming import longest_common_subsequence, matrix_chain_order
from .hashing import universal_hashing_demo
from .knapsack import knapsack_memoization, knapsack_tabulation
from .sorting import ALGORITHM_COMPLEXITY, SORT_ALGORITHMS, SORTABLE_FIELDS, benchmark_algorithms


def manifest_to_json_text(rows: Sequence[Dict[str, Any]]) -> str:
    return json.dumps(list(rows), indent=2, default=str)


PAGES = [
    "Main Dashboard",
    "Company Management",
    "Shipment Management",
    "Shipment Upload",
    "Sorting Laboratory",
    "Searching Laboratory",
    "Shipment Consolidation",
    "Vehicle Capacity & Packing",
    "Consolidated Manifest",
]
KEY = "fo_"  # prefix for every session-state / widget key, to avoid clashes with the host app


# ------------------------------------------------------------------ helpers
def _svc() -> freight_service.FreightService:
    return freight_service.get_service()


def _table(data: Any, **kwargs: Any) -> None:
    """st.dataframe that works on old and new Streamlit versions."""
    try:
        st.dataframe(data, width="stretch", hide_index=True, **kwargs)
    except TypeError:
        st.dataframe(data, use_container_width=True, hide_index=True, **kwargs)


def _plot(figure: Any) -> None:
    try:
        st.plotly_chart(figure, width="stretch")
    except TypeError:
        st.plotly_chart(figure, use_container_width=True)


def _shipment_frame(records: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(shipments_to_rows(records), columns=SHIPMENT_COLUMNS)


def _download(label: str, text: str, file_name: str, mime: str = "text/csv", key: str = "") -> None:
    st.download_button(label, text.encode("utf-8"), file_name=file_name, mime=mime, key=KEY + (key or file_name))


def _vehicle_label(vehicle: Dict[str, Any]) -> str:
    return (
        f"{vehicle['vehicle_id']} · {vehicle['vehicle_type']} · "
        f"{vehicle['maximum_weight_capacity']:g} kg / {vehicle['maximum_volume_capacity']:g} m³ · "
        f"{vehicle['current_status']}"
    )


def _get_groups(force: bool = False) -> Dict[str, Any]:
    """Grouping result stored in session state (recomputed on demand)."""
    if force or KEY + "grouping" not in st.session_state:
        st.session_state[KEY + "grouping"] = _svc().group_shipments()
    return st.session_state[KEY + "grouping"]


# -------------------------------------------------------------------- pages
def page_dashboard() -> None:
    st.header("Freight Operations Dashboard")
    st.caption("Academic DSA simulation of a shared PTL network. No pricing, revenue or cost logic is included.")
    service = _svc()
    summary = service.dashboard_summary()
    for warning in service.load_warnings:
        st.warning(warning)

    cols = st.columns(4)
    cols[0].metric("PTL companies", summary["companies"])
    cols[1].metric("Shipments", summary["shipments"])
    cols[2].metric("Total weight (kg)", f"{summary['total_weight_kg']:,.0f}")
    cols[3].metric("Total volume (m³)", f"{summary['total_volume_m3']:,.1f}")
    cols = st.columns(4)
    cols[0].metric("Open for consolidation", summary["consolidatable"])
    cols[1].metric("Vehicles", summary["vehicles"])
    cols[2].metric("Vehicles available", summary["vehicles_available"])
    cols[3].metric("Manifests generated", summary["manifests"])

    shipments = service.get_shipments()
    if not shipments:
        st.info("No shipments loaded yet. Open **Shipment Upload** to add some.")
        return
    frame = _shipment_frame(shipments)
    left, right = st.columns(2)
    with left:
        counts = frame["status"].value_counts().reindex(STATUS_VALUES, fill_value=0).reset_index()
        counts.columns = ["status", "shipments"]
        _plot(px.bar(counts, x="status", y="shipments", title="Shipments by status"))
    with right:
        by_company = frame.groupby("company_name").size().reset_index(name="shipments")
        _plot(px.bar(by_company, x="company_name", y="shipments", title="Shipments by company"))
    left, right = st.columns(2)
    with left:
        by_priority = frame.groupby("priority").size().reset_index(name="shipments")
        by_priority["priority"] = by_priority["priority"].map(lambda p: f"{p} - {PRIORITY_LABELS[p]}")
        _plot(px.bar(by_priority, x="priority", y="shipments", title="Shipments by priority"))
    with right:
        corridors = service.route_corridors(shipments)[:10]
        if corridors:
            _plot(px.bar(pd.DataFrame(corridors), x="shipment_count", y="corridor", orientation="h",
                         title="Busiest route segments (shipments sharing them)"))


def page_companies() -> None:
    st.header("Company Management")
    service = _svc()
    companies = service.get_companies()
    st.subheader("Registered PTL companies")
    _table(pd.DataFrame(
        [{**c, "booking_branches": ", ".join(c["booking_branches"]),
          "delivery_branches": ", ".join(c["delivery_branches"])} for c in companies]
    ))

    st.subheader("Branch coverage")
    st.caption("B = booking branch, D = delivery branch, B+D = both. Blank cells show where a company cannot "
               "deliver: the reason a shared network helps.")
    cities = sorted({city for c in companies for city in c["booking_branches"] + c["delivery_branches"]})
    matrix = []
    for company in companies:
        row = {"company": company["company_name"]}
        for city in cities:
            b, d = city in company["booking_branches"], city in company["delivery_branches"]
            row[city] = "B+D" if b and d else "B" if b else "D" if d else ""
        matrix.append(row)
    _table(pd.DataFrame(matrix))

    st.subheader("Register a new company")
    with st.form(KEY + "add_company"):
        c1, c2, c3 = st.columns(3)
        company_id = c1.text_input("Company ID (e.g. NTL)")
        name = c2.text_input("Company name")
        hq = c3.text_input("Headquarters city")
        booking = st.text_input("Booking branches (comma separated)")
        delivery = st.text_input("Delivery branches (comma separated)")
        if st.form_submit_button("Add company"):
            try:
                service.add_company(
                    company_id, name, hq,
                    [b for b in booking.replace(",", "|").split("|")],
                    [d for d in delivery.replace(",", "|").split("|")],
                )
                st.success(f"Registered {name}.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))


def page_shipments() -> None:
    st.header("Shipment Management")
    service = _svc()
    all_shipments = service.get_shipments()
    if not all_shipments:
        st.info("No shipments yet. Use **Shipment Upload**.")
        return
    origins = sorted({s["origin"] for s in all_shipments})
    destinations = sorted({s["destination"] for s in all_shipments})
    c1, c2, c3, c4 = st.columns(4)
    origin = c1.selectbox("Origin", ["(any)"] + origins, key=KEY + "f_origin")
    destination = c2.selectbox("Destination", ["(any)"] + destinations, key=KEY + "f_dest")
    status = c3.selectbox("Status", ["(any)"] + list(STATUS_VALUES), key=KEY + "f_status")
    company = c4.selectbox("Company", ["(any)"] + sorted({s["company_id"] for s in all_shipments}), key=KEY + "f_company")
    filtered = service.get_shipments(
        origin=None if origin == "(any)" else origin,
        destination=None if destination == "(any)" else destination,
        status=None if status == "(any)" else status,
        company_id=None if company == "(any)" else company,
    )
    st.write(f"**{len(filtered)}** of {len(all_shipments)} shipments match.")
    _table(_shipment_frame(filtered))
    if filtered:
        _download("Download filtered shipments (CSV)", shipments_to_csv_text(filtered), "filtered_shipments.csv")

    st.subheader("Look up one shipment")
    lookup = st.text_input("Shipment ID (hash index, O(1) average)", key=KEY + "lookup")
    if lookup:
        found = service.search_shipment(lookup)
        if found:
            st.success("Found")
            st.json({**found, "route": route_text([found["origin"], *found["intermediate_hubs"], found["destination"]])})
        else:
            st.warning(f"No shipment with id '{lookup.strip()}'.")


def page_upload() -> None:
    st.header("Shipment Upload")
    st.write(
        "Upload one or more shipment CSV files (one per PTL company is typical). Rows are validated "
        "individually: good rows are added, bad rows are listed with the reason. Required columns: "
        "`shipment_id, company_id, origin, destination, weight, volume, priority, booking_date, "
        "expected_delivery_date` (plus optional `company_name, intermediate_hubs, status`)."
    )
    service = _svc()
    files = st.file_uploader("Shipment CSV files", type=["csv"], accept_multiple_files=True, key=KEY + "uploader")
    if files and st.button("Validate and import", key=KEY + "import"):
        for uploaded in files:
            with st.expander(uploaded.name, expanded=True):
                report = service.import_csv(uploaded.getvalue(), uploaded.name)
                if report.get("file_error"):
                    st.error(report["file_error"])
                    continue
                st.success(f"{report['accepted']} rows added") if report["accepted"] else st.info("0 rows added")
                if report["rejected"]:
                    st.warning(f"{report['rejected']} rows rejected")
                    _table(pd.DataFrame([
                        {"row": e["row_number"], "shipment_id": e["shipment_id"], "problems": "; ".join(e["messages"])}
                        for e in report["errors"]
                    ]))
                if report["warnings"]:
                    with st.container():
                        st.caption("Notes")
                        for note in report["warnings"][:20]:
                            st.write("•", note)
        st.session_state.pop(KEY + "grouping", None)

    st.subheader("Combined network data")
    st.metric("Shipments currently in the network", len(service.get_shipments()))
    left, right = st.columns(2)
    with left:
        confirm_clear = st.checkbox("I want to remove ALL shipments (and the manifest)", key=KEY + "confirm_clear")
        if st.button("Clear all shipments", disabled=not confirm_clear, key=KEY + "clear"):
            service.clear_shipments()
            st.session_state.pop(KEY + "grouping", None)
            st.rerun()
    with right:
        if st.button("Reset to bundled sample data", key=KEY + "reset"):
            service.reset_to_sample_data()
            st.session_state.pop(KEY + "grouping", None)
            st.rerun()
    st.caption("Sample files to try are in `freight_operations/data/upload_samples/` "
               "(clear shipments first, then upload the six company files; `invalid_shipments_demo.csv` shows validation).")


def page_sorting() -> None:
    st.header("Sorting Laboratory")
    service = _svc()
    shipments = service.get_shipments()
    if not shipments:
        st.info("No shipments to sort.")
        return
    c1, c2, c3 = st.columns([2, 3, 1])
    field = c1.selectbox("Sort by field", SORTABLE_FIELDS, key=KEY + "sort_field")
    algorithms = c2.multiselect("Algorithms", list(SORT_ALGORITHMS), default=list(SORT_ALGORITHMS), key=KEY + "sort_algos")
    descending = c3.checkbox("Descending", key=KEY + "sort_desc")
    repeats = st.slider("Timing repeats (best time is reported)", 1, 20, 5, key=KEY + "sort_repeats")

    if st.button("Run and compare", key=KEY + "sort_run") and algorithms:
        results = benchmark_algorithms(shipments, field, algorithms, repeats, descending)
        st.session_state[KEY + "bench"] = (field, results)
    if KEY + "bench" in st.session_state:
        bench_field, results = st.session_state[KEY + "bench"]
        st.subheader(f"Comparison on {len(shipments)} shipments, field '{bench_field}'")
        frame = pd.DataFrame(results)
        _table(frame)
        usable = frame[frame["time_ms"].notna()]
        if not usable.empty:
            _plot(px.bar(usable, x="algorithm", y="time_ms", title="Best measured time (ms) - this machine, this run"))
        for row in results:
            if row["error"]:
                st.warning(f"{row['algorithm']}: {row['error']}")
        st.caption("Timings are measured live and vary with hardware and data size; with only ~100 records "
                   "differences are tiny and not a general ranking. Use the complexity table below for theory.")

    if algorithms:
        st.subheader("Sorted preview")
        chosen = st.selectbox("Show output of", algorithms, key=KEY + "sort_show")
        try:
            ordered = service.sort_shipments(shipments, chosen, field, descending)
            _table(_shipment_frame(ordered[:25]))
        except (ValueError, TypeError) as exc:
            st.error(str(exc))

    st.subheader("Complexity")
    _table(pd.DataFrame(ALGORITHM_COMPLEXITY))
    st.markdown(
        "* **Counting Sort** needs integer keys with a small range *k*; weights/volumes are scaled ×100, dates "
        "become day numbers. Text fields (e.g. `shipment_id`) have an astronomically large range, so it refuses them.\n"
        "* **Radix Sort** (base 256) handles all integer-encoded fields including text.\n"
        "* **Quick Sort** and **Heap Sort** are not stable; Merge, Counting and Radix are."
    )


def page_searching() -> None:
    st.header("Searching Laboratory")
    service = _svc()
    shipments = service.get_shipments()
    tab_search, tab_sorted, tab_hash = st.tabs(["Search shipments", "Why sorted data?", "Universal hashing"])

    with tab_search:
        if not shipments:
            st.info("No shipments loaded.")
        else:
            c1, c2, c3 = st.columns(3)
            field = c1.selectbox("Field", ["shipment_id", "weight", "volume", "priority", "booking_date",
                                           "expected_delivery_date"], key=KEY + "s_field")
            algorithm = c2.selectbox("Algorithm", ["hash", "binary", "interpolation", "linear"], key=KEY + "s_algo")
            sample = shipments[0][field]
            value = c3.text_input(f"Value (e.g. {sample})", key=KEY + "s_value")
            presort = st.checkbox("Merge-sort the data first (required for binary / interpolation)", value=True,
                                  key=KEY + "s_presort")
            if value:
                try:
                    report = service.search_in_field(field, value, algorithm, presort=presort)
                    if report.get("warning"):
                        st.error(report["warning"])
                    st.write(f"**{len(report['matches'])}** match(es), **{report['comparisons']}** comparison(s)/probe(s).")
                    if report["matches"]:
                        _table(_shipment_frame(report["matches"]))
                    if "hash_stats" in report:
                        st.caption(f"Hash index: {report['hash_stats']}")
                except ValueError as exc:
                    st.error(str(exc))
            st.markdown(
                "| Algorithm | Best | Average | Worst | Space | Needs sorted data |\n|---|---|---|---|---|---|\n"
                "| Linear | O(1) | O(n) | O(n) | O(1) | No |\n"
                "| Binary | O(1) | O(log n) | O(log n) | O(1) | **Yes** |\n"
                "| Interpolation | O(1) | O(log log n)* | O(n) | O(1) | **Yes** (numeric, ~uniform) |\n"
                "| Hash (chaining) | O(1) | O(1) | O(n) | O(n) | No |\n\n"
                "\\* for uniformly distributed keys."
            )

    with tab_sorted:
        st.markdown(
            "**Binary and Interpolation Search require sorted data.** After checking one element they throw away "
            "part of the list. Binary Search assumes everything left of the middle is smaller and everything right is "
            "larger; Interpolation Search assumes values grow in proportion to position. If the list is not sorted, the "
            "discarded part may contain the answer, so a value that *is* present gets reported as missing.\n\n"
            "Try it below on the real shipment weights."
        )
        if shipments:
            weights = [s["weight"] for s in shipments]
            target = st.selectbox("Pick a weight that exists in the data", weights, key=KEY + "demo_weight")
            unsorted = service.search_in_field("weight", str(target), "binary", presort=False)
            ordered = service.search_in_field("weight", str(target), "binary", presort=True)
            interp = service.search_in_field("weight", str(target), "interpolation", presort=True)
            _table(pd.DataFrame([
                {"run": "Binary on UNSORTED data", "found": bool(unsorted["matches"]), "comparisons": unsorted["comparisons"]},
                {"run": "Binary on sorted data", "found": bool(ordered["matches"]), "comparisons": ordered["comparisons"]},
                {"run": "Interpolation on sorted data", "found": bool(interp["matches"]), "comparisons": interp["comparisons"]},
            ]))
            st.caption("The unsorted run may succeed by luck for some targets; pick different weights to see it fail.")

    with tab_hash:
        st.markdown(
            "A **universal hash family** picks `h(k) = ((a·k + b) mod p) mod m` with random `a, b`. For any two "
            "different keys the collision probability is at most 1/m, so no fixed key set can force bad behaviour. "
            "The demo uses an adversarial key set (all multiples of the table size) that breaks the naive `k mod m` hash."
        )
        c1, c2, c3 = st.columns(3)
        num_keys = c1.number_input("Keys", 10, 2000, 200, step=10, key=KEY + "h_keys")
        buckets = c2.number_input("Buckets (m)", 5, 1009, 101, step=2, key=KEY + "h_buckets")
        trials = c3.number_input("Random functions drawn", 5, 500, 50, step=5, key=KEY + "h_trials")
        if st.button("Run demonstration", key=KEY + "h_run"):
            demo = universal_hashing_demo(int(num_keys), int(buckets), int(trials))
            _table(pd.DataFrame([
                {"hash function": "Naive: k mod m", "longest chain": demo["naive_longest_chain"],
                 "colliding pairs": demo["naive_colliding_pairs"]},
                {"hash function": f"Universal (mean of {demo['trials']})", "longest chain": demo["universal_mean_longest_chain"],
                 "colliding pairs": demo["universal_mean_colliding_pairs"]},
                {"hash function": "Universal (worst draw)", "longest chain": demo["universal_max_longest_chain"],
                 "colliding pairs": demo["universal_max_colliding_pairs"]},
            ]))
            st.caption(f"Theory: expected colliding pairs ≤ C(n,2)/m ≈ {demo['expected_colliding_pairs_bound']}.")


def page_consolidation() -> None:
    st.header("Shipment Consolidation")
    service = _svc()
    shipments = service.get_shipments()
    if not shipments:
        st.info("No shipments loaded.")
        return
    tab_dest, tab_corr, tab_groups = st.tabs(["Same destination", "Shared corridors", "Compatible groups"])

    with tab_dest:
        buckets = service.shipments_by_destination(shipments)
        rows = [{"destination": d, "shipments": len(m), "total_weight_kg": round(sum(s["weight"] for s in m), 1),
                 "distinct_origins": len({s["origin"] for s in m})} for d, m in buckets.items()]
        rows.sort(key=lambda r: -r["shipments"])
        _table(pd.DataFrame(rows))
        st.warning("Sharing a destination does **not** make shipments compatible: they may arrive via different "
                   "corridors, directions or dates. See *Compatible groups*.")
        pick = st.selectbox("Inspect destination", [r["destination"] for r in rows], key=KEY + "dest_pick")
        _table(_shipment_frame(buckets[pick]))

    with tab_corr:
        minimum = st.slider("Minimum shipments sharing a segment", 2, 10, 3, key=KEY + "corr_min")
        corridors = service.route_corridors(shipments, minimum)
        _table(pd.DataFrame([{k: (", ".join(v) if isinstance(v, list) and k == "companies" else v)
                              for k, v in c.items() if k != "shipment_ids"} for c in corridors]))
        if corridors:
            chosen = st.selectbox("Shipments on segment", [c["corridor"] for c in corridors], key=KEY + "corr_pick")
            ids = next(c["shipment_ids"] for c in corridors if c["corridor"] == chosen)
            _table(_shipment_frame([s for s in shipments if s["shipment_id"] in set(ids)]))

    with tab_groups:
        st.markdown(
            "Shipments are grouped only when they share a **same-direction route corridor**, have **close booking and "
            "delivery dates**, are still **Booked / Ready for Dispatch**, and (optionally) the group stays within a "
            "**weight / volume cap**. Unloading order follows each destination's position along the route."
        )
        c1, c2, c3, c4 = st.columns(4)
        booking_gap = c1.number_input("Max booking gap (days)", 0, 30, 5, key=KEY + "g_book")
        delivery_gap = c2.number_input("Max delivery gap (days)", 0, 30, 3, key=KEY + "g_deliv")
        min_nodes = c3.number_input("Min shared cities", 2, 6, 2, key=KEY + "g_nodes")
        use_caps = c4.checkbox("Cap group size", key=KEY + "g_caps")
        max_weight = max_volume = None
        if use_caps:
            vehicles = service.get_vehicles()
            largest_w = max((v["maximum_weight_capacity"] for v in vehicles), default=15000.0)
            largest_v = max((v["maximum_volume_capacity"] for v in vehicles), default=60.0)
            max_weight = st.number_input("Max group weight (kg)", 100.0, 100000.0, float(largest_w), key=KEY + "g_mw")
            max_volume = st.number_input("Max group volume (m³)", 1.0, 1000.0, float(largest_v), key=KEY + "g_mv")
        if st.button("Group compatible shipments", key=KEY + "g_run"):
            st.session_state[KEY + "grouping"] = service.group_shipments(
                max_booking_gap_days=int(booking_gap), max_delivery_gap_days=int(delivery_gap),
                min_corridor_nodes=int(min_nodes), max_weight=max_weight, max_volume=max_volume)
        result = _get_groups()
        groups = result["groups"]
        multi = [g for g in groups if g["shipment_count"] > 1]
        same_dest_clusters = len({s["destination"] for g in groups for s in g["shipments"]})
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Eligible shipments", sum(g["shipment_count"] for g in groups))
        m2.metric("Groups with ≥2 shipments", len(multi))
        m3.metric("Lone shipments", len(groups) - len(multi))
        m4.metric("Excluded (in transit / delivered)", len(result["ineligible"]))
        st.caption(f"{same_dest_clusters} distinct destinations vs {len(groups)} compatible groups: "
                   "destination alone would have over-merged.")
        _table(pd.DataFrame([{
            "group": g["group_id"], "shipments": g["shipment_count"], "corridor": g["corridor_text"],
            "stops": " → ".join(g["stops"]), "weight_kg": g["total_weight"], "volume_m3": g["total_volume"],
            "companies": ", ".join(g["companies"]), "deliver_from": g["earliest_delivery"],
            "deliver_to": g["latest_delivery"], "over_cap": g["exceeds_cap"],
        } for g in groups]))
        if groups:
            pick = st.selectbox("Inspect group", [g["group_id"] for g in groups], key=KEY + "g_pick")
            group = next(g for g in groups if g["group_id"] == pick)
            frame = _shipment_frame(group["shipments"])
            frame.insert(0, "stop", [s["stop_sequence"] for s in group["shipments"]])
            _table(frame)


def page_packing() -> None:
    st.header("Vehicle Capacity & Packing")
    service = _svc()
    vehicles = service.get_vehicles()
    st.subheader("Fleet")
    _table(pd.DataFrame([{**v, "assigned_shipments": ", ".join(v["assigned_shipments"])} for v in vehicles]))

    with st.expander("Add a vehicle / change status"):
        c1, c2, c3, c4 = st.columns(4)
        vid = c1.text_input("Vehicle ID", key=KEY + "v_id")
        vtype = c2.text_input("Type", "Truck 19ft", key=KEY + "v_type")
        vw = c3.number_input("Max weight (kg)", 100.0, 50000.0, 7500.0, key=KEY + "v_w")
        vv = c4.number_input("Max volume (m³)", 1.0, 200.0, 32.0, key=KEY + "v_v")
        if st.button("Add vehicle", key=KEY + "v_add"):
            try:
                service.add_vehicle(vid, vtype, vw, vv)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        if vehicles:
            s1, s2 = st.columns(2)
            which = s1.selectbox("Vehicle", [v["vehicle_id"] for v in vehicles], key=KEY + "v_pick")
            new_status = s2.selectbox("New status", VEHICLE_STATUSES, key=KEY + "v_status")
            if st.button("Update status", key=KEY + "v_update"):
                service.set_vehicle_status(which, new_status)
                st.rerun()

    st.subheader("Select shipments for a vehicle (0/1 Knapsack)")
    if not vehicles:
        st.info("Add a vehicle first.")
    else:
        vehicle = vehicles[[_vehicle_label(v) for v in vehicles].index(
            st.selectbox("Vehicle", [_vehicle_label(v) for v in vehicles], key=KEY + "p_vehicle"))]
        groups = _get_groups()["groups"]
        source = st.radio("Candidate shipments", ["A compatible group", "All open shipments (ignores route compatibility)"],
                          horizontal=True, key=KEY + "p_source")
        if source.startswith("A compatible") and groups:
            gid = st.selectbox("Group", [f"{g['group_id']} - {g['shipment_count']} shipments - {g['corridor_text']}" for g in groups],
                               key=KEY + "p_group").split(" - ")[0]
            candidates = next(g for g in groups if g["group_id"] == gid)["shipments"]
        else:
            candidates = [s for s in service.get_shipments() if s["status"] in ("Booked", "Ready for Dispatch")]
        st.write(f"{len(candidates)} candidate shipments, total "
                 f"{sum(s['weight'] for s in candidates):,.0f} kg / {sum(s['volume'] for s in candidates):,.1f} m³.")
        if candidates and st.button("Select best load", key=KEY + "p_run"):
            outcome = service.select_shipments(vehicle, candidates)
            c1, c2, c3 = st.columns(3)
            c1.metric("Priority score packed", outcome["total_priority_score"])
            c2.metric("Weight used", f"{outcome['total_weight']:,.0f} kg", f"{outcome['weight_utilization_pct']}%", delta_color="off")
            c3.metric("Volume used", f"{outcome['total_volume']:,.1f} m³", f"{outcome['volume_utilization_pct']}%", delta_color="off")
            st.write("**Selected**")
            _table(_shipment_frame(outcome["selected"]))
            if outcome["rejected"]:
                st.write("**Left behind**")
                _table(_shipment_frame(outcome["rejected"]))
            st.session_state[KEY + "p_compare"] = service.compare_single_capacity(vehicle, candidates)
        if KEY + "p_compare" in st.session_state:
            cmp = st.session_state[KEY + "p_compare"]
            with st.expander("Single-capacity (weight-only) Knapsack comparison and limitations", expanded=True):
                _table(pd.DataFrame([{"method": "Tabulation", **cmp["tabulation"]}, {"method": "Memoization", **cmp["memoization"]}]
                                    ).assign(selected_ids=lambda d: d["selected_ids"].map(", ".join)))
                st.write("Both methods give the same optimum value." if cmp["same_best_value"] else "Methods disagree!")
                st.info(cmp["note"])
                st.markdown(
                    "**Limitations of a single-capacity Knapsack:** it sees only weight, so bulky light cargo can exceed "
                    "volume; sizes must be integers (we round up weights/volumes and round capacities down); it ignores "
                    "stop order; and maximising total score can leave a small low-priority parcel behind even though it fits."
                )
        st.caption("Value = priority × 20 + urgency bonus (shorter delivery window → higher). No money is involved.")

    st.subheader("DP Laboratory (standalone demonstrations)")
    st.caption("Matrix Chain Multiplication and LCS are classic DP exercises kept separate from freight logic.")
    t_knap, t_mcm, t_lcs = st.tabs(["Knapsack: tabulation vs memoization", "Matrix Chain Multiplication", "Longest Common Subsequence"])
    with t_knap:
        weights = st.text_input("Item weights", "1, 3, 4, 5", key=KEY + "k_w")
        values = st.text_input("Item values", "1, 4, 5, 7", key=KEY + "k_v")
        capacity = st.number_input("Capacity", 0, 5000, 7, key=KEY + "k_c")
        try:
            w = [int(x) for x in weights.split(",") if x.strip()]
            v = [int(x) for x in values.split(",") if x.strip()]
            tab = knapsack_tabulation(w, v, int(capacity), keep_table=True)
            memo = knapsack_memoization(w, v, int(capacity))
            st.write(f"Tabulation: best value **{tab.best_value}**, items {tab.selected_indices}, "
                     f"{tab.subproblems_computed} table cells.")
            st.write(f"Memoization: best value **{memo.best_value}**, items {memo.selected_indices}, "
                     f"{memo.subproblems_computed} sub-problems actually visited.")
            if len(w) <= 15 and capacity <= 60:
                st.dataframe(pd.DataFrame(tab.table, index=[f"i={i}" for i in range(len(w) + 1)]))
        except ValueError as exc:
            st.error(f"Check your input: {exc}")
    with t_mcm:
        dims = st.text_input("Dimensions (n+1 numbers for n matrices)", "30, 35, 15, 5, 10, 20, 25", key=KEY + "m_d")
        try:
            result = matrix_chain_order([int(x) for x in dims.split(",") if x.strip()])
            st.write(f"Minimum multiplications: **{result.minimum_multiplications:,}**")
            st.code(result.parenthesization)
        except ValueError as exc:
            st.error(f"Check your input: {exc}")
    with t_lcs:
        a = st.text_input("Sequence A", "ABCBDAB", key=KEY + "l_a")
        b = st.text_input("Sequence B", "BDCABA", key=KEY + "l_b")
        lcs = longest_common_subsequence(a, b)
        st.write(f"LCS length **{lcs.length}**, one LCS: `{lcs.subsequence}`")
        st.dataframe(pd.DataFrame(
            lcs.table,
            index=["∅"] + [f"{ch}{i}" for i, ch in enumerate(a, 1)],
            columns=["∅"] + [f"{ch}{j}" for j, ch in enumerate(b, 1)],
        ))


def page_manifest() -> None:
    st.header("Consolidated Manifest")
    service = _svc()
    st.write("Builds manifests automatically: each compatible group gets the smallest available vehicle that holds "
             "it; if it is too big, the largest vehicle is packed by the Knapsack and the rest goes to the next vehicle.")
    c1, c2 = st.columns([1, 3])
    min_size = c1.number_input("Minimum group size", 1, 20, 2, key=KEY + "m_min")
    if c2.button("Generate consolidated manifests", key=KEY + "m_gen"):
        plan = service.plan_consolidation(min_group_size=int(min_size))
        st.session_state[KEY + "plan"] = plan
        st.session_state.pop(KEY + "grouping", None)
    plan = st.session_state.get(KEY + "plan")
    rows = service.get_consolidated_manifest()
    if not rows:
        st.info("No manifest yet. Click **Generate consolidated manifests**.")
        return
    if plan:
        m1, m2, m3 = st.columns(3)
        m1.metric("Vehicles used", plan["vehicles_used"])
        m2.metric("Shipments assigned", plan["shipments_assigned"])
        m3.metric("Not assigned", plan["shipments_unassigned"])
    st.subheader("Manifest summary")
    _table(pd.DataFrame(service.manifest_summary()))
    st.subheader("Manifest lines")
    frame = pd.DataFrame(rows)
    chosen = st.selectbox("Vehicle manifest", ["(all)"] + sorted(frame["manifest_id"].unique()), key=KEY + "m_pick")
    shown = frame if chosen == "(all)" else frame[frame["manifest_id"] == chosen]
    _table(shown)
    d1, d2 = st.columns(2)
    with d1:
        _download("Download manifest (CSV)", service.export_manifest_csv(), "consolidated_manifest.csv")
    with d2:
        _download("Download manifest (JSON)", manifest_to_json_text(rows), "consolidated_manifest.json", "application/json")
    if plan and plan["unassigned"]:
        with st.expander(f"Shipments not assigned ({plan['shipments_unassigned']})"):
            _table(pd.DataFrame([{k: (", ".join(v) if isinstance(v, list) else v) for k, v in s.items()
                                  if k in ("shipment_id", "company_name", "origin", "destination", "weight",
                                           "volume", "priority", "group_id", "reason")} for s in plan["unassigned"]]))
    if st.button("Clear manifest and release vehicles", key=KEY + "m_clear"):
        service.clear_plan()
        st.session_state.pop(KEY + "plan", None)
        st.rerun()


PAGE_FUNCTIONS = {
    "Main Dashboard": page_dashboard,
    "Company Management": page_companies,
    "Shipment Management": page_shipments,
    "Shipment Upload": page_upload,
    "Sorting Laboratory": page_sorting,
    "Searching Laboratory": page_searching,
    "Shipment Consolidation": page_consolidation,
    "Vehicle Capacity & Packing": page_packing,
    "Consolidated Manifest": page_manifest,
}


def render_page(page: str) -> None:
    """Draw one Freight Operations page by name (see ``PAGES``); the host owns the sidebar."""
    PAGE_FUNCTIONS[page]()


def render_freight_operations() -> None:
    """Stand-alone use: own sidebar navigation plus the chosen page."""
    st.sidebar.title("Freight Operations")
    page = st.sidebar.radio("Page", PAGES, key=KEY + "page")
    render_page(page)


if __name__ == "__main__":  # `streamlit run freight_operations/ui.py` needs the project root on sys.path
    st.set_page_config(page_title="FreightGrid - Freight Operations", layout="wide")
    render_freight_operations()
