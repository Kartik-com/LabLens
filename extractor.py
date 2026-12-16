"""Lab report input parsing (PDF, image, text) and MedGemma JSON extraction."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import pymupdf
import pdfplumber

import config
from model_client import BaseModelClient, ModelClientError, get_model_client

_CODE_FENCE_RE = re.compile(
    r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", re.DOTALL | re.IGNORECASE
)


class ExtractionError(RuntimeError):
    """Raised when report loading or JSON extraction fails."""


@dataclass
class PreparedReport:
    """Normalized report input ready for extraction and display."""

    source_type: str  # "text" | "pdf_text" | "pdf_vision" | "image"
    text: str = ""
    images: list[bytes] = field(default_factory=list)
    preview_text: str = ""
    warnings: list[str] = field(default_factory=list)


@dataclass
class ExtractionResult:
    """Validated structured extraction output."""

    patient_info_present: bool
    results: list[dict[str, Any]]
    raw_model_output: str = ""
    retried: bool = False


def strip_code_fences(raw: str) -> str:
    """Remove surrounding markdown code fences and isolate JSON payload if wrapped."""
    text = raw.strip()
    match = _CODE_FENCE_RE.match(text)
    if match:
        text = match.group(1).strip()

    # If the model still wrapped JSON with brief preamble/postamble, extract outermost object.
    if not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    elif not text.endswith("}"):
        end = text.rfind("}")
        if end != -1:
            text = text[: end + 1]

    return text.strip()


def _coerce_float_or_none(val: Any) -> float | None:
    """Coerce numeric value to float, returning None if null/empty/non-numeric."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        cleaned = val.strip().replace(",", "")
        if not cleaned:
            return None
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def parse_and_validate_extraction_json(raw: str) -> tuple[bool, list[dict[str, Any]]]:
    """Parse raw model output into validated `(patient_info_present, results)`.

    Raises:
        ValueError: If JSON cannot be parsed or does not match the expected schema.
    """
    cleaned = strip_code_fences(raw)
    if not cleaned:
        raise ValueError("Model returned an empty response instead of JSON.")

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON returned by model: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Root JSON value must be an object.")

    if "results" not in data or not isinstance(data["results"], list):
        raise ValueError("JSON object must contain a 'results' list.")

    patient_info_present = bool(data.get("patient_info_present", False))
    normalized_results: list[dict[str, Any]] = []

    for idx, item in enumerate(data["results"]):
        if not isinstance(item, dict):
            raise ValueError(f"Result entry at index {idx} is not an object.")

        test_name = str(item.get("test_name") or "").strip()
        if not test_name:
            raise ValueError(f"Result entry at index {idx} is missing 'test_name'.")

        raw_val = item.get("value")
        # Preserve comparator strings like "<0.5" or ">100" inside raw_text while keeping
        # schema field `value` as float | None (or allowing string fallback if comparator).
        parsed_val = _coerce_float_or_none(raw_val)
        raw_text = str(item.get("raw_text") or "").strip()
        if isinstance(raw_val, str) and raw_val.strip() and parsed_val is None:
            if not raw_text:
                raw_text = raw_val.strip()
            elif raw_val.strip() not in raw_text:
                raw_text = f"{raw_val.strip()} | {raw_text}"

        unit = str(item.get("unit") or "").strip()
        ref_low = _coerce_float_or_none(item.get("ref_low"))
        ref_high = _coerce_float_or_none(item.get("ref_high"))

        normalized_results.append(
            {
                "test_name": test_name,
                "value": parsed_val,
                "unit": unit,
                "ref_low": ref_low,
                "ref_high": ref_high,
                "raw_text": raw_text,
            }
        )

    return patient_info_present, normalized_results


def extract_text_from_pdf(pdf_bytes: bytes) -> tuple[str, int]:
    """Extract embedded text from PDF bytes using pdfplumber, with PyMuPDF fallback.

    Returns `(extracted_text, page_count)`.
    """
    if not pdf_bytes:
        raise ExtractionError("Uploaded PDF file is empty.")

    pages_text: list[str] = []
    page_count = 0

    try:
        with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
            page_count = len(pdf.pages)
            for page in pdf.pages:
                text = page.extract_text() or ""
                if text.strip():
                    pages_text.append(text.strip())
    except Exception:
        pages_text = []

    combined = "\n\n".join(pages_text).strip()
    if combined:
        return combined, page_count

    # Fallback to PyMuPDF text extraction before treating PDF as scanned.
    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ExtractionError(f"Unable to open PDF file: {exc}") from exc

    try:
        page_count = len(doc)
        fitz_pages = [page.get_text("text").strip() for page in doc]
        combined = "\n\n".join(p for p in fitz_pages if p).strip()
    finally:
        doc.close()

    return combined, page_count


def render_pdf_to_images(
    pdf_bytes: bytes, max_pages: int = config.MAX_PDF_PAGES_FOR_VISION
) -> list[bytes]:
    """Render PDF pages as PNG bytes for multimodal vision extraction."""
    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ExtractionError(f"Unable to render PDF pages: {exc}") from exc

    rendered: list[bytes] = []
    try:
        if len(doc) == 0:
            raise ExtractionError("Uploaded PDF has 0 pages.")
        for page_idx in range(min(len(doc), max_pages)):
            page = doc[page_idx]
            pix = page.get_pixmap(dpi=180)
            rendered.append(pix.tobytes("png"))
    finally:
        doc.close()
    return rendered


def prepare_report_input(
    *,
    text: str | None = None,
    file_bytes: bytes | None = None,
    filename: str | None = None,
) -> PreparedReport:
    """Prepare pasted text, PDF, or image bytes into a normalized `PreparedReport`."""
    if file_bytes is not None:
        if len(file_bytes) == 0:
            raise ExtractionError("Uploaded file is empty (0 bytes).")

        ext = Path(filename or "").suffix.lower()
        if ext == ".pdf":
            extracted_text, page_count = extract_text_from_pdf(file_bytes)
            if page_count == 0:
                raise ExtractionError("Uploaded PDF contains 0 pages.")
            if len(extracted_text.strip()) >= 20:
                return PreparedReport(
                    source_type="pdf_text",
                    text=extracted_text,
                    preview_text=extracted_text,
                )
            images = render_pdf_to_images(file_bytes)
            warnings = [
                "No embedded text found in PDF (scanned or image-only PDF detected). "
                "Using rendered page images for vision extraction."
            ]
            if page_count > config.MAX_PDF_PAGES_FOR_VISION:
                warnings.append(
                    f"PDF has {page_count} pages; processed the first "
                    f"{config.MAX_PDF_PAGES_FOR_VISION} pages."
                )
            return PreparedReport(
                source_type="pdf_vision",
                images=images,
                warnings=warnings,
            )

        if ext in {".png", ".jpg", ".jpeg", ".webp"}:
            return PreparedReport(
                source_type="image",
                images=[file_bytes],
            )

        if ext in {".txt", ".csv", ".md"}:
            decoded = file_bytes.decode("utf-8", errors="replace").strip()
            if not decoded:
                raise ExtractionError("Uploaded text file is empty.")
            return PreparedReport(
                source_type="text",
                text=decoded,
                preview_text=decoded,
            )

        raise ExtractionError(
            f"Unsupported file type '{ext or 'unknown'}'. Please upload PDF, PNG, JPG, or TXT."
        )

    cleaned_text = (text or "").strip()
    if not cleaned_text:
        raise ExtractionError("Please upload a report file or paste lab report text.")

    return PreparedReport(
        source_type="text",
        text=cleaned_text,
        preview_text=cleaned_text,
    )


def extract_lab_results(
    prepared: PreparedReport,
    client: BaseModelClient | None = None,
    json_mode: bool = False,
) -> ExtractionResult:
    """Call MedGemma 2 E4B to extract structured results, retrying once on invalid JSON."""
    active_client = client or get_model_client()

    if prepared.images:
        prompt = config.EXTRACTION_IMAGE_PROMPT
        if prepared.text:
            prompt = f"{prompt}\n\nAdditional extracted text:\n{prepared.text}"
        images = prepared.images
    else:
        prompt = f"{config.EXTRACTION_USER_PROMPT}{prepared.text}"
        images = None

    try:
        raw_output = active_client.generate(
            prompt=prompt,
            system_prompt=config.EXTRACTION_SYSTEM_PROMPT,
            images=images,
            temperature=config.EXTRACTION_TEMPERATURE,
            json_mode=json_mode,
        )
    except ModelClientError as exc:
        raise ExtractionError(str(exc)) from exc

    try:
        patient_info, results = parse_and_validate_extraction_json(raw_output)
        return ExtractionResult(
            patient_info_present=patient_info,
            results=results,
            raw_model_output=raw_output,
            retried=False,
        )
    except ValueError as first_err:
        # Retry once with explicit JSON correction prompt.
        retry_prompt = (
            f"{config.EXTRACTION_RETRY_PROMPT}\n\n"
            f"Previous invalid output:\n{raw_output}\n\n"
            f"Original prompt:\n{prompt}"
        )
        try:
            retry_output = active_client.generate(
                prompt=retry_prompt,
                system_prompt=config.EXTRACTION_SYSTEM_PROMPT,
                images=images,
                temperature=config.EXTRACTION_TEMPERATURE,
                json_mode=json_mode,
            )
        except ModelClientError as exc:
            raise ExtractionError(str(exc)) from exc

        try:
            patient_info, results = parse_and_validate_extraction_json(retry_output)
            return ExtractionResult(
                patient_info_present=patient_info,
                results=results,
                raw_model_output=retry_output,
                retried=True,
            )
        except ValueError as second_err:
            raise ExtractionError(
                f"Model failed to produce valid JSON after 1 retry. "
                f"Initial error: {first_err}. Retry error: {second_err}"
            ) from second_err
