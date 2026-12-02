"""Cross-module integration tests: shared data flow, workflow, 21-section UI, DSA purity, no-finance rule."""
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from freight_operations.service import FreightService
from integration import run_delivery_workflow, route_stops_for_manifest
from integration.ui import SECTIONS
from shared.data_manager import DataManager, set_data_manager
from shared.schemas import to_dsa_lab_records
from conftest import make_shipment

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def dm(tmp_path):
    manager = DataManager(tmp_path / "work")
    set_data_manager(manager)
    return manager


def test_demo_data_minimums(dm):
    s = dm.summary()
    assert s["companies"] >= 5 and s["shipments"] >= 100 and s["locations"] >= 12 and s["roads"] >= 20 and s["vehicles"] >= 5
    assert {"Delhi", "Gurugram", "Jaipur", "Ahmedabad", "Mumbai", "Pune", "Indore", "Bhopal", "Hyderabad",
            "Bengaluru", "Chennai", "Kolkata"} <= set(dm.city_names())


def test_workflow_runs_all_steps(dm):
    r = run_delivery_workflow(dm)
    assert r.import_summary["duplicate_ids"] == 0 and r.import_summary["shipments"] == 100
    assert r.consolidation["shipments_assigned"] > 0
    assert r.network["valid_routes"] == 100 and not r.network["unmapped_cities"]
    assert r.final_rows and all(row["total_km"] > 0 for row in r.final_rows)
    for item in r.routes:  # every manifest destination is visited by its route
        assert set(route_stops_for_manifest(dm.get_manifest())[item["manifest_id"]]["stops"]) <= set(item["plan"].final_order)


def test_freight_update_is_reflected_in_routes(dm):
    first = run_delivery_workflow(dm)
    assigned = dm.get_manifest()[0]["shipment_id"]
    dm.update_shipment(assigned, status="Delivered")  # no longer consolidatable -> manifest invalidated
    assert dm.get_manifest() == []
    second = run_delivery_workflow(dm)
    assert assigned not in {r["shipment_id"] for r in second.consolidation["rows"]}
    assert first.final_rows != [] and second.final_rows != []


def test_duplicate_shipments_are_rejected(dm):
    svc = FreightService(dm)
    existing = dm.get_shipments()[0]
    report = svc.add_shipments([existing])
    assert report["accepted"] == 0 and report["rejected"] == 1
    assert len(dm.get_shipments()) == 100


def test_shipment_ids_preserved_and_adapter(dm):
    records = to_dsa_lab_records(dm.get_shipments())
    assert {r["shipment_id"] for r in records} == set(dm.shipment_ids()) and len(records) == 100
    assert all(r["weight_kg"] > 0 for r in records)


def test_all_21_sections_render(tmp_path, monkeypatch):
    monkeypatch.setenv("FREIGHTGRID_DATA_DIR", str(tmp_path / "ui_data"))
    assert len(SECTIONS) == 21
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not at.exception
    for name in SECTIONS:
        at.sidebar.radio[0].set_value(name).run()
        assert not at.exception, f"{name}: {[e.value for e in at.exception]}"


def test_workflow_button_runs_in_ui(tmp_path, monkeypatch):
    monkeypatch.setenv("FREIGHTGRID_DATA_DIR", str(tmp_path / "ui_data2"))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    at.sidebar.radio[0].set_value("13. Delivery Workflow").run()
    at.button(key="fg_run").click().run()
    assert not at.exception and at.session_state["fg_result"].final_rows


def test_modules_do_not_import_each_other():
    rules = {"freight_operations": ("transport_network", "dsa_lab", "integration"),
             "transport_network": ("freight_operations", "dsa_lab", "integration"),
             "dsa_lab": ("freight_operations", "transport_network", "integration"),
             "shared": ("freight_operations", "transport_network", "dsa_lab", "integration")}
    for package, forbidden in rules.items():
        for path in (ROOT / package).rglob("*.py"):
            text = path.read_text()
            for name in forbidden:
                assert not re.search(rf"^\s*(from|import)\s+{name}\b", text, re.M), f"{path} imports {name}"


def test_algorithm_cores_avoid_builtin_sort_and_heapq():
    allowed_checkers = {"btree.py", "splaytree.py", "skiplist.py", "bplustree.py", "ui.py", "profiling.py", "runner.py", "suites.py"}
    offenders = []
    for package in ("dsa_lab", "freight_operations", "transport_network"):
        for path in (ROOT / package).rglob("*.py"):
            if path.name in allowed_checkers or "benchmarks" in path.name:
                continue
            text = path.read_text()
            if re.search(r"\bheapq\b|(?<![_.\w])sorted\(|\.sort\(", text):
                offenders.append(str(path.relative_to(ROOT)))
    assert offenders == [], offenders


def test_no_financial_logic_in_source():
    pattern = re.compile(r"\b(price|pricing|revenue|profit|commission|invoice|billing|payment)\b", re.I)
    for package in ("freight_operations", "transport_network", "shared", "integration", "dsa_lab"):
        for path in (ROOT / package).rglob("*.py"):
            for number, line in enumerate(path.read_text().splitlines(), 1):
                if pattern.search(line):
                    # allowed only inside prose that states the absence of such logic
                    assert re.search(r"\bno\b|\bnot\b|never|without|NO |nothing|neither|\bor cost\b|cost data", line, re.I), \
                        f"{path}:{number}: {line.strip()}"


def test_parallel_demo_on_live_shipments(tmp_path, monkeypatch):
    monkeypatch.setenv("FREIGHTGRID_DATA_DIR", str(tmp_path / "ui_data3"))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    at.sidebar.radio[0].set_value("19. Parallel Processing & MapReduce").run()
    at.checkbox(key="dsa_par_live").check().run()
    at.button(key="dsa_par_btn").click().run()
    assert not at.exception
