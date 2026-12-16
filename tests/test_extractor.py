"""Unit tests for JSON extraction, fence stripping, retry logic, and input edge cases."""

from __future__ import annotations

import pymupdf
import pytest

from extractor import (
    ExtractionError,
    extract_lab_results,
    parse_and_validate_extraction_json,
    prepare_report_input,
    strip_code_fences,
)
from model_client import BaseModelClient


class _SequenceMockClient(BaseModelClient):
    """Mock model client returning predefined responses in order."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        images: list[bytes] | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str:
        self.calls += 1
        return self._responses.pop(0)


def test_strip_code_fences_handles_markdown_and_preamble() -> None:
    fenced = '```json\n{"patient_info_present": true, "results": []}\n```'
    assert strip_code_fences(fenced) == '{"patient_info_present": true, "results": []}'

    wrapped = 'Here is the JSON:\n{"patient_info_present": false, "results": []}\nDone.'
    assert strip_code_fences(wrapped) == '{"patient_info_present": false, "results": []}'


def test_parse_and_validate_normalizes_missing_units_and_comparators() -> None:
    payload = """```json
    {
      "patient_info_present": true,
      "results": [
        {
          "test_name": "CRP",
          "value": "<0.5",
          "unit": null,
          "ref_low": 0,
          "ref_high": 5.0,
          "raw_text": ""
        },
        {
          "test_name": "Sodium",
          "value": "138",
          "unit": "mmol/L",
          "ref_low": 135,
          "ref_high": 145,
          "raw_text": "Sodium 138 mmol/L"
        }
      ]
    }
    ```"""
    patient_present, results = parse_and_validate_extraction_json(payload)
    assert patient_present is True
    assert len(results) == 2
    assert results[0]["value"] is None
    assert results[0]["unit"] == ""
    assert "<0.5" in results[0]["raw_text"]
    assert results[1]["value"] == 138.0
    assert results[1]["ref_low"] == 135.0


def test_extract_retries_once_on_invalid_json_then_succeeds() -> None:
    client = _SequenceMockClient(
        [
            "Not valid JSON at all!",
            '{"patient_info_present": false, "results": [{"test_name": "Glucose", "value": 105, "unit": "mg/dL", "ref_low": 70, "ref_high": 99, "raw_text": "Glucose 105"}]}',
        ]
    )
    prepared = prepare_report_input(text="Glucose 105 mg/dL (70-99)")
    result = extract_lab_results(prepared, client=client)
    assert client.calls == 2
    assert result.retried is True
    assert len(result.results) == 1
    assert result.results[0]["test_name"] == "Glucose"


def test_extract_raises_after_second_invalid_json() -> None:
    client = _SequenceMockClient(["{bad json", "still bad"])
    prepared = prepare_report_input(text="Glucose 105 mg/dL")
    with pytest.raises(ExtractionError, match="failed to produce valid JSON after 1 retry"):
        extract_lab_results(prepared, client=client)
    assert client.calls == 2


def test_prepare_report_empty_file_and_empty_text() -> None:
    with pytest.raises(ExtractionError, match="empty"):
        prepare_report_input(file_bytes=b"", filename="empty.pdf")
    with pytest.raises(ExtractionError, match="empty"):
        prepare_report_input(file_bytes=b"   \n ", filename="empty.txt")
    with pytest.raises(ExtractionError, match="paste lab report text"):
        prepare_report_input(text="   ")


def test_prepare_report_scanned_pdf_falls_back_to_vision() -> None:
    # Build a 1-page PDF with only a blank/image canvas and zero embedded text
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    page.draw_rect(pymupdf.Rect(20, 20, 380, 280), color=(0, 0, 0))
    pdf_bytes = doc.tobytes()
    doc.close()

    prepared = prepare_report_input(file_bytes=pdf_bytes, filename="scanned.pdf")
    assert prepared.source_type == "pdf_vision"
    assert len(prepared.images) == 1
    assert prepared.warnings
