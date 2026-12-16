"""Unit tests for evaluation matching and unit normalization."""

from __future__ import annotations

from evaluate import _match_predictions_to_gt, _normalize_unit


def test_normalize_unit_aliases() -> None:
    assert _normalize_unit("K/uL") == "10^3/ul"
    assert _normalize_unit("10^3/µL") == "10^3/ul"
    assert _normalize_unit("mIU/L") == "uiu/ml"
    assert _normalize_unit("IU/L") == "u/l"


def test_match_predictions_to_gt_counts_matches() -> None:
    gt = [
        {"test_name": "Hemoglobin", "value": 10.8, "unit": "g/dL", "expected_flag": "Low"},
        {"test_name": "WBC Count", "value": 13.4, "unit": "10^3/uL", "expected_flag": "High"},
    ]
    pred = [
        {"test_name": "WBC", "value": 13.4, "unit": "K/uL", "flag": "High"},
        {"test_name": "Hemoglobin", "value": 10.8, "unit": "g/dL", "flag": "Low"},
    ]
    n, v, u, f = _match_predictions_to_gt(gt, pred)
    assert (n, v, u, f) == (2, 2, 2, 2)
