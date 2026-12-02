import pytest

from shared.schemas import SHIPMENT_COLUMNS, parse_date, parse_hubs, priority_score
from shared.data_manager import CsvFormatError, read_csv_records, SHIPMENT_COLUMNS_REQUIRED
from shared.validators import validate_shipment_record, validate_shipments

COMPANIES = {"SPC": "Swift PTL Carriers"}
GOOD = {
    "shipment_id": "X-1", "company_id": "spc", "company_name": "", "origin": " mumbai ", "destination": "DELHI",
    "intermediate_hubs": "surat|Jaipur", "weight": "120.5", "volume": "0.8", "priority": "High",
    "booking_date": "2026-11-25", "expected_delivery_date": "28-11-2026", "status": "",
}


def test_good_record_is_normalised_and_defaults_applied():
    clean, errors, warnings = validate_shipment_record(GOOD, COMPANIES)
    assert errors == [] and list(clean) == SHIPMENT_COLUMNS
    assert clean["company_id"] == "SPC" and clean["company_name"] == "Swift PTL Carriers"
    assert clean["origin"] == "Mumbai" and clean["intermediate_hubs"] == ["Surat", "Jaipur"]
    assert clean["priority"] == 4 and clean["expected_delivery_date"] == "2026-11-28"
    assert clean["status"] == "Booked" and any("status" in w for w in warnings)


@pytest.mark.parametrize("field,value,fragment", [
    ("shipment_id", "", "shipment_id"), ("destination", None, "destination"), ("weight", "NaN", "weight"),
    ("weight", "-5", "positive"), ("weight", "abc", "not a number"), ("volume", "0", "positive"),
    ("priority", "9", "priority"), ("priority", "2.5", "priority"), ("booking_date", "31-02-2026", "booking_date"),
    ("expected_delivery_date", "2026-11-20", "earlier"), ("status", "Lost", "status"),
    ("company_id", "ZZZ", "not a registered"), ("destination", "Mumbai", "different cities"),
    ("intermediate_hubs", "Delhi", "origin or destination"), ("intermediate_hubs", "Surat|Surat", "repeated"),
])
def test_invalid_records_are_rejected_with_reason(field, value, fragment):
    record = dict(GOOD, **{field: value})
    clean, errors, _ = validate_shipment_record(record, COMPANIES)
    assert clean is None and any(fragment in e for e in errors), errors


def test_missing_company_name_without_registry_is_an_error():
    clean, errors, _ = validate_shipment_record(GOOD)
    assert clean is None and any("company_name" in e for e in errors)


def test_registry_name_overrides_mismatch_with_warning():
    clean, _, warnings = validate_shipment_record(dict(GOOD, company_name="Wrong Name"), COMPANIES)
    assert clean["company_name"] == "Swift PTL Carriers" and warnings


def test_duplicates_within_batch_and_against_existing():
    second = dict(GOOD, shipment_id="X-2")
    report = validate_shipments([GOOD, GOOD, second], existing_ids={"X-2"}, company_names=COMPANIES)
    assert report.accepted_count == 1 and report.rejected_count == 2
    assert all("duplicate" in issue.messages[0] for issue in report.rejected)


def test_parse_helpers():
    assert parse_hubs(None) == [] and parse_hubs("") == [] and parse_hubs("nan") == []
    assert parse_hubs("a ; b -> c|d") == ["A", "B", "C", "D"]
    assert parse_date("2026-01-02").isoformat() == "2026-01-02"
    with pytest.raises(ValueError):
        parse_date("tomorrow")


def test_priority_score_is_positive_integer_and_nonfinancial():
    low = priority_score({"priority": 1, "booking_date": "2026-11-01", "expected_delivery_date": "2026-11-20"})
    urgent = priority_score({"priority": 1, "booking_date": "2026-11-01", "expected_delivery_date": "2026-11-02"})
    assert isinstance(low, int) and low > 0 and urgent > low


# --------------------------- CSV reading edge cases -----------------------
def test_csv_empty_binary_and_garbage():
    for payload in (b"", b"   \n  ", b"\x00\x01\x02\x03binary"):
        with pytest.raises(CsvFormatError):
            read_csv_records(payload, SHIPMENT_COLUMNS_REQUIRED)


def test_csv_missing_columns_and_header_only():
    with pytest.raises(CsvFormatError, match="missing required"):
        read_csv_records(b"a,b\n1,2\n", SHIPMENT_COLUMNS_REQUIRED)
    with pytest.raises(CsvFormatError, match="no data rows"):
        read_csv_records((",".join(SHIPMENT_COLUMNS) + "\n").encode(), SHIPMENT_COLUMNS_REQUIRED)
    with pytest.raises(CsvFormatError, match="not found"):
        read_csv_records("/nonexistent/file.csv", SHIPMENT_COLUMNS_REQUIRED)


def test_csv_header_variants_bom_and_latin1():
    header = "Shipment ID,Company-ID,Origin,Destination,Weight,Volume,Priority,Booking Date,Expected Delivery Date"
    row = "A1,SPC,Mumbai,Delhi,10,1,3,2026-11-25,2026-11-27"
    rows = read_csv_records(("﻿" + header + "\n" + row + "\n").encode("utf-8"), SHIPMENT_COLUMNS_REQUIRED)
    assert rows[0]["shipment_id"] == "A1" and rows[0]["booking_date"] == "2026-11-25"
    latin = (header + "\nA2,SPC,Mumbai,Delhi,10,1,3,2026-11-25,2026-11-27,caf\xe9\n").encode("cp1252")
    assert read_csv_records(latin, SHIPMENT_COLUMNS_REQUIRED)
