"""Unit tests for deterministic lab value flagging logic."""

from __future__ import annotations

import pytest

from flagger import compute_flag, flag_results, parse_value_with_comparator


def test_standard_normal_high_low() -> None:
    assert compute_flag(14.0, 13.5, 17.5) == "Normal"
    assert compute_flag(13.5, 13.5, 17.5) == "Normal"
    assert compute_flag(17.5, 13.5, 17.5) == "Normal"
    assert compute_flag(10.8, 13.5, 17.5) == "Low"
    assert compute_flag(18.2, 13.5, 17.5) == "High"


def test_missing_reference_range_returns_unknown() -> None:
    assert compute_flag(42.0, None, None) == "Unknown"
    assert compute_flag(None, 10.0, 20.0) == "Unknown"
    assert compute_flag(float("nan"), 10.0, 20.0) == "Unknown"


def test_inverted_reference_range_returns_unknown() -> None:
    assert compute_flag(15.0, 30.0, 10.0) == "Unknown"


def test_single_sided_reference_ranges() -> None:
    # Upper-bounded only, e.g. LDL < 100 or CRP <= 5.0
    assert compute_flag(95.0, None, 100.0) == "Normal"
    assert compute_flag(100.0, None, 100.0) == "Normal"
    assert compute_flag(145.0, None, 100.0) == "High"

    # Lower-bounded only, e.g. eGFR >= 60
    assert compute_flag(78.0, 60.0, None) == "Normal"
    assert compute_flag(60.0, 60.0, None) == "Normal"
    assert compute_flag(48.0, 60.0, None) == "Low"


def test_comparator_string_values_less_than_and_greater_than() -> None:
    # "<5" when ref_low is 15 -> strictly below lower bound -> Low
    assert compute_flag("<5", 15.0, 150.0) == "Low"
    # "<0.5" when ref is 0.0 - 5.0 -> Normal (non-negative analyte within upper bound)
    assert compute_flag("<0.5", 0.0, 5.0) == "Normal"
    # "<0.5" when upper-bounded only <= 5.0 -> Normal
    assert compute_flag("<0.5", None, 5.0) == "Normal"
    # "<20" when ref is 15 - 150 -> ambiguous (could be <15 or 15..20) -> Unknown
    assert compute_flag("<20", 15.0, 150.0) == "Unknown"

    # ">100" when ref_high is 40 -> strictly above upper bound -> High
    assert compute_flag(">100", 0.0, 40.0) == "High"
    # ">60" when ref_low is 60 and no upper bound -> Normal
    assert compute_flag(">60", 60.0, None) == "Normal"
    # ">100" when ref is 50 - 200 -> ambiguous -> Unknown
    assert compute_flag(">100", 50.0, 200.0) == "Unknown"


def test_comparator_extracted_from_raw_text_when_value_is_null() -> None:
    assert (
        compute_flag(
            None,
            15.0,
            150.0,
            raw_text="Ferritin: <5 ng/mL (Ref: 15 - 150)",
        )
        == "Low"
    )
    assert (
        compute_flag(
            None,
            200.0,
            900.0,
            raw_text="Vitamin B12 >1000 pg/mL  Ref Range: 200 - 900",
        )
        == "High"
    )
    assert (
        compute_flag(
            0.5,
            0.0,
            5.0,
            raw_text="CRP <0.5 mg/L  0.0 - 5.0",
        )
        == "Normal"
    )


def test_parse_value_with_comparator_avoids_ref_range_comparator() -> None:
    # Ensure "<200" in the Ref section is NOT mistaken for the test value
    op, num = parse_value_with_comparator(
        None, raw_text="Cholesterol: Not performed  Ref: <200 mg/dL"
    )
    assert op is None
    assert num is None

    # Even without explicit "Ref:" keyword, "< 200" after a numeric result belongs to ref_high
    assert (
        compute_flag(
            None,
            None,
            200.0,
            raw_text="Total Cholesterol       242        mg/dL     < 200",
        )
        == "Unknown"
    )


def test_flag_results_batch() -> None:
    rows = [
        {"test_name": "Hemoglobin", "value": 10.5, "unit": "g/dL", "ref_low": 13.5, "ref_high": 17.5, "raw_text": ""},
        {"test_name": "Platelets", "value": 250.0, "unit": "10^3/uL", "ref_low": 150.0, "ref_high": 400.0, "raw_text": ""},
        {"test_name": "WBC", "value": 15.2, "unit": "10^3/uL", "ref_low": 4.0, "ref_high": 11.0, "raw_text": ""},
        {"test_name": "Misc", "value": None, "unit": "", "ref_low": None, "ref_high": None, "raw_text": "Reactive"},
    ]
    flagged = flag_results(rows)
    assert [r["flag"] for r in flagged] == ["Low", "Normal", "High", "Unknown"]
