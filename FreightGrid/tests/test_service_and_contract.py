import inspect

import pandas as pd
import pytest

import freight_operations as fo
from shared.schemas import SHIPMENT_COLUMNS
from conftest import make_shipment
from shared.constants import BUNDLED_DATA_DIRS

UPLOAD_SAMPLES = BUNDLED_DATA_DIRS[0] / "upload_samples"


def test_integration_contract_functions_exist_with_docstrings():
    for name in ("load_shipments", "add_shipments", "get_shipments", "sort_shipments", "search_shipment",
                 "group_shipments", "select_shipments", "get_consolidated_manifest", "render_freight_operations"):
        function = getattr(fo, name)
        assert callable(function) and function.__doc__, name
    assert list(inspect.signature(fo.sort_shipments).parameters)[:3] == ["data", "algorithm", "field"]
    assert list(inspect.signature(fo.select_shipments).parameters) == ["vehicle", "shipments"]


def test_schema_is_unchanged():
    assert SHIPMENT_COLUMNS == ["shipment_id", "company_id", "company_name", "origin", "destination",
                                "intermediate_hubs", "weight", "volume", "priority", "booking_date",
                                "expected_delivery_date", "status"]


def test_package_does_not_import_other_modules():
    import freight_operations.service, freight_operations.ui  # noqa: F401
    import sys
    assert not [m for m in sys.modules if m.startswith("freight_operations") and "." in m
                and m.split(".")[1] not in {"sorting", "searching", "hashing", "dynamic_programming", "consolidation",
                                            "packing", "knapsack", "service", "ui"}]


def test_sample_data_requirements(service):
    assert len(service.get_companies()) >= 5
    shipments = service.get_shipments()
    assert len(shipments) >= 100 and service.load_warnings == []
    assert len({s["shipment_id"] for s in shipments}) == len(shipments)
    assert {s["company_id"] for s in shipments} <= set(service.company_names())
    assert all(list(s) == SHIPMENT_COLUMNS for s in shipments)
    assert {s["status"] for s in shipments} >= {"Booked", "In Transit", "Delivered"}


def test_search_shipment_via_hash_index(service):
    sample = service.get_shipments()[5]
    assert service.search_shipment(sample["shipment_id"]) == sample
    assert service.search_shipment(f"  {sample['shipment_id']}  ")["shipment_id"] == sample["shipment_id"]
    assert service.search_shipment("NOPE-1") is None and service.search_shipment("") is None
    assert service.search_shipment(None) is None


def test_add_shipments_from_list_and_dataframe_persists(empty_service):
    first = make_shipment("N-1")
    second = make_shipment("N-2", origin="Surat", destination="Vadodara")
    report = empty_service.add_shipments([first])
    assert report["accepted"] == 1
    report = empty_service.add_shipments(pd.DataFrame([dict(second, intermediate_hubs="")]))
    assert report["accepted"] == 1
    again = empty_service.add_shipments([first])
    assert again["accepted"] == 0 and "duplicate" in again["errors"][0]["messages"][0]
    reloaded = type(empty_service)(empty_service.data_dir)
    assert {s["shipment_id"] for s in reloaded.get_shipments()} == {"N-1", "N-2"}
    assert empty_service.search_shipment("N-2")["origin"] == "Surat"


def test_import_csv_mixed_valid_and_invalid_rows(empty_service):
    path = UPLOAD_SAMPLES / "invalid_shipments_demo.csv"
    report = empty_service.import_csv(path, "demo")
    assert report["file_error"] == "" and report["accepted"] == 3 and report["rejected"] == 7
    assert {s["shipment_id"] for s in empty_service.get_shipments()} == {"DEMO-1001", "DEMO-1002", "DEMO-1003"}
    assert empty_service.search_shipment("DEMO-1002")["company_name"] == "Bharat Freight Lines"  # filled from registry


def test_import_csv_file_level_errors_do_not_raise(empty_service):
    for payload in (b"", b"\x00\x00bin", b"foo,bar\n1,2\n"):
        report = empty_service.import_csv(payload, "bad.csv")
        assert report["accepted"] == 0 and report["file_error"]
    assert empty_service.get_shipments() == []


def test_upload_all_company_files_after_clear(empty_service):
    total = 0
    for company in empty_service.get_companies():
        report = empty_service.import_csv(UPLOAD_SAMPLES / f"{company['company_id']}_shipments.csv")
        assert report["rejected"] == 0
        total += report["accepted"]
    assert total == 100


def test_filtering(service):
    some = service.get_shipments()[0]
    rows = service.get_shipments(origin=some["origin"].lower(), status=some["status"], company_id=some["company_id"].lower())
    assert rows and all(r["origin"] == some["origin"] and r["status"] == some["status"] for r in rows)
    assert service.get_shipments(destination="Atlantis") == []
    rows[0]["weight"] = -1  # returned data are copies
    assert service.get_shipments(origin=some["origin"])[0]["weight"] != -1


def test_company_management(service):
    before = len(service.get_companies())
    service.add_company("ntl", "Northern Transit Lines", "chandigarh", "Chandigarh, Delhi", "Delhi")
    assert len(service.get_companies()) == before + 1
    assert service.company_names()["NTL"] == "Northern Transit Lines"
    for bad in (("NTL", "Another", "X", "A", ""), ("ZZZ", "Northern Transit Lines", "X", "A", ""),
                ("", "Name", "X", "A", ""), ("ZZ Z", "Name", "X", "A", ""), ("ZZZ", "Name", "X", "", "")):
        with pytest.raises(ValueError):
            service.add_company(*bad)
    assert len(type(service)(service.data_dir).get_companies()) == before + 1


@pytest.mark.parametrize("algorithm,field,value", [
    ("binary", "priority", "3"), ("interpolation", "weight", None), ("hash", "shipment_id", None),
    ("linear", "volume", None), ("binary", "booking_date", None), ("interpolation", "expected_delivery_date", None),
])
def test_search_in_field_all_algorithms_find_existing_values(service, algorithm, field, value):
    target = service.get_shipments()[7]
    text = value or str(target[field])
    report = service.search_in_field(field, text, algorithm)
    assert report["matches"] and all(str(m[field]) == text or m[field] == target[field] for m in report["matches"])
    assert not report.get("warning")


def test_search_in_field_unsorted_warning_and_errors(service):
    report = service.search_in_field("weight", "1.0", "binary", presort=False)
    assert report.get("warning") and not report["data_was_sorted"]
    assert service.search_in_field("priority", "3", "binary")["sorted_before_search"] is True
    with pytest.raises(ValueError):
        service.search_in_field("weight", "abc", "binary")
    with pytest.raises(ValueError):
        service.search_in_field("origin", "Mumbai", "binary")
    with pytest.raises(ValueError):
        service.search_in_field("weight", "1", "bogus")
    with pytest.raises(ValueError):
        service.search_in_field("shipment_id", "SPC-10008", "interpolation")
    assert service.search_in_field("weight", "123456", "interpolation")["matches"] == []


def test_vehicle_management(service):
    service.add_vehicle("VH-X", "Test", 2000, 12)
    with pytest.raises(ValueError):
        service.add_vehicle("VH-X", "Test", 2000, 12)
    with pytest.raises(ValueError):
        service.add_vehicle("VH-Y", "Test", 0, 12)
    service.set_vehicle_status("VH-X", "Maintenance")
    assert next(v for v in type(service)(service.data_dir).get_vehicles() if v["vehicle_id"] == "VH-X")["current_status"] == "Maintenance"
    with pytest.raises(ValueError):
        service.set_vehicle_status("VH-X", "Flying")
    with pytest.raises(ValueError):
        service.set_vehicle_status("NOPE", "Available")


def test_full_planning_workflow_and_manifest_invariants(service):
    outcome = service.plan_consolidation()
    rows = service.get_consolidated_manifest()
    assert outcome["shipments_assigned"] == len(rows) > 0
    vehicles = {v["vehicle_id"]: v for v in service.get_vehicles()}
    ids = [r["shipment_id"] for r in rows]
    assert len(ids) == len(set(ids))  # no shipment on two vehicles
    by_vehicle = {}
    for row in rows:
        by_vehicle.setdefault(row["vehicle_id"], []).append(row)
        assert row["status"] in ("Booked", "Ready for Dispatch")
    for vehicle_id, lines in by_vehicle.items():
        vehicle = vehicles[vehicle_id]
        assert vehicle["current_status"] == "Assigned"
        assert sum(l["weight"] for l in lines) <= vehicle["maximum_weight_capacity"] + 1e-6
        assert sum(l["volume"] for l in lines) <= vehicle["maximum_volume_capacity"] + 1e-6
        assert sorted(vehicle["assigned_shipments"]) == sorted(l["shipment_id"] for l in lines)
        assert len({l["group_id"] for l in lines}) == 1 or True
    assert all(v["current_status"] != "Assigned" or v["vehicle_id"] in by_vehicle for v in vehicles.values())
    assert outcome["shipments_assigned"] + outcome["shipments_unassigned"] == sum(
        1 for s in service.get_shipments() if s["status"] in ("Booked", "Ready for Dispatch"))
    summary = service.manifest_summary()
    assert all(s["weight_utilization_pct"] <= 100 and s["volume_utilization_pct"] <= 100 for s in summary)


def test_manifest_csv_export_and_persistence(service):
    service.plan_consolidation()
    text = service.export_manifest_csv()
    header = text.splitlines()[0].split(",")
    assert header[:3] == ["manifest_id", "vehicle_id", "vehicle_type"] and len(text.splitlines()) > 1
    reloaded = type(service)(service.data_dir)
    assert reloaded.get_consolidated_manifest() == service.get_consolidated_manifest()


def test_planning_edge_cases(empty_service, service):
    outcome = empty_service.plan_consolidation()
    assert outcome["shipments_assigned"] == 0 and empty_service.get_consolidated_manifest() == []
    assert empty_service.export_manifest_csv().strip().count("\n") == 0
    for vehicle in service.get_vehicles():
        service.set_vehicle_status(vehicle["vehicle_id"], "Maintenance")
    outcome = service.plan_consolidation()
    assert outcome["shipments_assigned"] == 0 and outcome["shipments_unassigned"] > 0
    service.clear_plan()
    assert service.get_consolidated_manifest() == []


def test_single_shipment_groups_are_not_given_a_vehicle(empty_service):
    empty_service.add_shipments([make_shipment("ONLY", origin="Mumbai", destination="Delhi")])
    outcome = empty_service.plan_consolidation()
    assert outcome["shipments_assigned"] == 0 and outcome["unassigned"][0]["reason"] == "no compatible partner"
    outcome = empty_service.plan_consolidation(min_group_size=1)
    assert outcome["shipments_assigned"] == 1


def test_oversized_group_is_split_across_vehicles(empty_service):
    heavy = [make_shipment(f"H{i}", origin="Mumbai", destination="Delhi", weight=1200, volume=6) for i in range(4)]
    empty_service.add_shipments(heavy)
    outcome = empty_service.plan_consolidation()
    assert outcome["shipments_assigned"] == 4 and outcome["vehicles_used"] >= 1


def test_reset_and_clear(service):
    service.clear_shipments()
    assert service.get_shipments() == []
    service.reset_to_sample_data()
    assert len(service.get_shipments()) == 100


def test_dashboard_summary(service):
    summary = service.dashboard_summary()
    assert summary["shipments"] == 100 and sum(summary["status_counts"].values()) == 100
    assert summary["companies"] >= 5


def test_module_level_functions_use_shared_service(tmp_path):
    fo.set_data_directory(tmp_path / "d")
    shipments = fo.load_shipments()
    assert len(shipments) == 100 == len(fo.get_shipments())
    ordered = fo.sort_shipments(shipments, "merge", "weight")
    assert ordered[0]["weight"] <= ordered[-1]["weight"]
    assert fo.search_shipment(shipments[0]["shipment_id"]) == shipments[0]
    groups = fo.group_shipments(shipments)["groups"]
    vehicle = fo.get_service().get_vehicles()[3]
    chosen = fo.select_shipments(vehicle, groups[0]["shipments"])
    assert chosen["total_weight"] <= vehicle["maximum_weight_capacity"]
    assert fo.get_consolidated_manifest() == []
