"""Plain-language summary generation for flagged lab results only."""

from __future__ import annotations

from typing import Any

import config
from model_client import BaseModelClient, ModelClientError, get_model_client


def _format_flagged_items(flagged_results: list[dict[str, Any]]) -> str:
    """Format only High/Low flagged results into concise text lines for the summary prompt."""
    lines: list[str] = []
    for row in flagged_results:
        test_name = row.get("test_name", "Unknown test")
        val = row.get("value")
        unit = row.get("unit") or ""
        ref_low = row.get("ref_low")
        ref_high = row.get("ref_high")
        flag = row.get("flag", "Unknown")
        raw_text = row.get("raw_text") or ""

        val_display = f"{val} {unit}".strip() if val is not None else raw_text or "N/A"
        if ref_low is not None and ref_high is not None:
            range_display = f"{ref_low} - {ref_high} {unit}".strip()
        elif ref_high is not None:
            range_display = f"<= {ref_high} {unit}".strip()
        elif ref_low is not None:
            range_display = f">= {ref_low} {unit}".strip()
        else:
            range_display = "Not specified"

        lines.append(
            f"- {test_name}: {val_display} (Flag: {flag}; Reference range: {range_display})"
        )
    return "\n".join(lines)


def ensure_disclaimer(summary_text: str) -> str:
    """Guarantee the summary ends with the exact required clinical disclaimer."""
    cleaned = summary_text.strip()
    disclaimer = config.REQUIRED_DISCLAIMER
    if cleaned.lower().endswith(disclaimer.lower()):
        # Normalize casing/punctuation to exact string.
        prefix = cleaned[: len(cleaned) - len(disclaimer)].rstrip()
        return f"{prefix}\n\n{disclaimer}" if prefix else disclaimer
    if disclaimer.lower() in cleaned.lower():
        idx = cleaned.lower().rfind(disclaimer.lower())
        prefix = cleaned[:idx].strip()
        return f"{prefix}\n\n{disclaimer}" if prefix else disclaimer
    return f"{cleaned}\n\n{disclaimer}" if cleaned else disclaimer


def summarize_flagged_results(
    flagged_results: list[dict[str, Any]],
    client: BaseModelClient | None = None,
) -> str:
    """Generate a 3-4 line plain-language summary covering flagged (High/Low) results only."""
    abnormal = [
        row for row in flagged_results if row.get("flag") in ("High", "Low")
    ]
    if not abnormal:
        if not flagged_results:
            return (
                "No laboratory test results were extracted from this report, "
                "so there are no flagged values to summarize.\n\n"
                f"{config.REQUIRED_DISCLAIMER}"
            )
        unknown_count = sum(1 for row in flagged_results if row.get("flag") == "Unknown")
        note = (
            f" ({unknown_count} result(s) had missing ranges or non-numeric values and could not be checked.)"
            if unknown_count
            else ""
        )
        return (
            "None of the extracted laboratory results with known reference ranges fell "
            f"outside their listed limits.{note} Review the full table for exact numbers "
            "and units.\n\n"
            f"{config.REQUIRED_DISCLAIMER}"
        )

    active_client = client or get_model_client()
    prompt = f"{config.SUMMARY_USER_PROMPT}{_format_flagged_items(abnormal)}"
    try:
        response = active_client.generate(
            prompt=prompt,
            system_prompt=config.SUMMARY_SYSTEM_PROMPT,
            temperature=config.SUMMARY_TEMPERATURE,
            json_mode=False,
        )
    except ModelClientError as exc:
        raise RuntimeError(f"Summary generation failed: {exc}") from exc

    return ensure_disclaimer(response)
