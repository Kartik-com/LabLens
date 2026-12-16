"""Deterministic reference-range flagging logic for extracted lab results."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

FlagStatus = Literal["Normal", "High", "Low", "Unknown"]

FLAG_COLORS: dict[str, tuple[str, str]] = {
    "Normal": ("#d4edda", "#155724"),
    "High": ("#f8d7da", "#721c24"),
    "Low": ("#cce5ff", "#004085"),
    "Unknown": ("#e2e3e5", "#383d41"),
}

_COMPARATOR_PATTERN = re.compile(
    r"(?P<op><=|>=|<|>)\s*(?P<num>[-+]?\d+(?:[.,]\d+)?)"
)
_NUMBER_PATTERN = re.compile(r"[-+]?\d+(?:[.,]\d+)?")


def _to_float(val: Any) -> float | None:
    """Safely convert a value to a finite float if possible."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return None if math.isnan(fval) or math.isinf(fval) else fval
    if isinstance(val, str):
        cleaned = val.strip().replace(",", "")
        if not cleaned:
            return None
        try:
            fval = float(cleaned)
            return None if math.isnan(fval) or math.isinf(fval) else fval
        except ValueError:
            return None
    return None


def parse_value_with_comparator(
    value: Any, raw_text: str = ""
) -> tuple[str | None, float | None]:
    """Extract an optional comparator operator and numeric value.

    Checks `value` first (handles strings like "<5" or ">100" as well as floats),
    then falls back to `raw_text` if `value` is None.
    Returns `(operator, number)` where `operator` is one of `"<"`, `"<="`,
    `">"`, `">="`, `"=="`, or `None` if unparseable.
    """
    num = _to_float(value)
    if num is not None:
        # Even when value is numeric, check if raw_text prefixes that same value
        # with a comparator like "<0.5" or ">100" when value was extracted as 0.5/100.
        if isinstance(raw_text, str) and raw_text.strip():
            for match in _COMPARATOR_PATTERN.finditer(raw_text):
                matched_num = _to_float(match.group("num"))
                if matched_num is not None and math.isclose(
                    matched_num, num, rel_tol=1e-6, abs_tol=1e-9
                ):
                    # Avoid mistaking reference-range bounds like "Ref: <200" for the value.
                    prefix = raw_text[: match.start()].lower()
                    if not any(
                        tok in prefix[-20:]
                        for tok in ("ref", "range", "normal", "target", "limit")
                    ):
                        return match.group("op"), num
        return "==", num

    if isinstance(value, str):
        match = _COMPARATOR_PATTERN.search(value.strip())
        if match:
            parsed = _to_float(match.group("num"))
            if parsed is not None:
                return match.group("op"), parsed

    if isinstance(raw_text, str) and raw_text.strip():
        # Look for comparator-prefixed value before any obvious reference-range label.
        candidate_segment = re.split(
            r"\b(?:ref|reference|range|normal)\b", raw_text, flags=re.IGNORECASE
        )[0]
        match = _COMPARATOR_PATTERN.search(candidate_segment)
        if match:
            parsed = _to_float(match.group("num"))
            if parsed is not None:
                return match.group("op"), parsed

        # If value was None and raw_text starts with or has a standalone number before range
        stripped = candidate_segment.strip()
        num_match = _NUMBER_PATTERN.search(stripped)
        if num_match and value is None:
            # Only use standalone fallback if raw_text isn't purely text like "Negative"
            pass

    return None, None


def compute_flag(
    value: Any,
    ref_low: float | None,
    ref_high: float | None,
    raw_text: str = "",
) -> FlagStatus:
    """Compare a lab test result against reference bounds in deterministic code.

    Args:
        value: Numeric result or string like "<5" / ">100", or None.
        ref_low: Lower bound of reference range, or None if unbounded below.
        ref_high: Upper bound of reference range, or None if unbounded above.
        raw_text: Raw line snippet used to disambiguate comparator values.

    Returns:
        One of "Normal", "High", "Low", or "Unknown".
    """
    low = _to_float(ref_low)
    high = _to_float(ref_high)

    if low is None and high is None:
        return "Unknown"
    if low is not None and high is not None and low > high:
        return "Unknown"

    op, num = parse_value_with_comparator(value, raw_text=raw_text)
    if op is None or num is None:
        return "Unknown"

    # Guard against mistaking a reference-range bound (e.g. "< 200" at the end of
    # "Total Cholesterol 242 mg/dL < 200") for the test value when value was None.
    if value is None and isinstance(raw_text, str) and raw_text.strip():
        if (op in ("<", "<=") and high is not None and math.isclose(num, high, rel_tol=1e-6, abs_tol=1e-9)) or (
            op in (">", ">=") and low is not None and math.isclose(num, low, rel_tol=1e-6, abs_tol=1e-9)
        ):
            # If another distinct number appears earlier in raw_text before this comparator,
            # the comparator belongs to the reference range column, not the result value.
            comp_match = _COMPARATOR_PATTERN.search(raw_text)
            if comp_match:
                prefix_nums = _NUMBER_PATTERN.findall(raw_text[: comp_match.start()])
                if prefix_nums:
                    return "Unknown"

    if op == "==":
        if low is not None and num < low:
            return "Low"
        if high is not None and num > high:
            return "High"
        return "Normal"

    if op in ("<", "<="):
        # Strictly or non-strictly below `num`
        if low is not None:
            if (op == "<" and num <= low) or (op == "<=" and num < low):
                return "Low"
            # Special case: non-negative lower bound (0.0) with upper bound
            if low == 0.0 and (high is None or num <= high):
                return "Normal"
            # Otherwise value could lie either below ref_low or inside [ref_low, num]
            return "Unknown"
        # No lower bound: upper-bounded only (e.g. ref "< 5.0" or "<= 200")
        if high is not None:
            if (op == "<" and num <= high) or (op == "<=" and num <= high):
                return "Normal"
            return "Unknown"
        return "Unknown"

    if op in (">", ">="):
        if high is not None:
            if (op == ">" and num >= high) or (op == ">=" and num > high):
                return "High"
            return "Unknown"
        # No upper bound: lower-bounded only (e.g. eGFR ">= 60")
        if low is not None:
            if (op == ">" and num >= low) or (op == ">=" and num >= low):
                return "Normal"
            return "Unknown"
        return "Unknown"

    return "Unknown"


def flag_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Annotate a list of extracted result dicts with a computed `flag` field."""
    flagged: list[dict[str, Any]] = []
    for item in results:
        row = dict(item)
        row["flag"] = compute_flag(
            value=row.get("value"),
            ref_low=row.get("ref_low"),
            ref_high=row.get("ref_high"),
            raw_text=str(row.get("raw_text") or ""),
        )
        flagged.append(row)
    return flagged
