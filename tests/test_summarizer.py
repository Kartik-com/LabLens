"""Unit tests for plain-language flagged summary generation."""

from __future__ import annotations

import config
from model_client import BaseModelClient
from summarizer import ensure_disclaimer, summarize_flagged_results


class _CaptureMockClient(BaseModelClient):
    """Mock client that captures prompts passed to it."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.last_prompt = ""

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        images: list[bytes] | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str:
        self.last_prompt = prompt
        return self.response


def test_summary_only_sends_flagged_rows_and_appends_disclaimer() -> None:
    flagged_rows = [
        {"test_name": "Platelets", "value": 240, "unit": "10^3/uL", "ref_low": 150, "ref_high": 400, "flag": "Normal"},
        {"test_name": "Hemoglobin", "value": 10.2, "unit": "g/dL", "ref_low": 13.5, "ref_high": 17.5, "flag": "Low"},
    ]
    client = _CaptureMockClient(
        "Your hemoglobin result was below the listed reference range. Hemoglobin is the protein in red blood cells that carries oxygen."
    )
    summary = summarize_flagged_results(flagged_rows, client=client)
    assert "Hemoglobin" in client.last_prompt
    assert "Platelets" not in client.last_prompt
    assert summary.endswith(config.REQUIRED_DISCLAIMER)


def test_summary_when_no_abnormal_flags() -> None:
    flagged_rows = [
        {"test_name": "Sodium", "value": 140, "unit": "mmol/L", "ref_low": 135, "ref_high": 145, "flag": "Normal"},
    ]
    summary = summarize_flagged_results(flagged_rows, client=None)
    assert summary.endswith(config.REQUIRED_DISCLAIMER)


def test_ensure_disclaimer_normalizes_ending() -> None:
    text = "Summary line 1. " + config.REQUIRED_DISCLAIMER.lower()
    normalized = ensure_disclaimer(text)
    assert normalized.endswith(config.REQUIRED_DISCLAIMER)
