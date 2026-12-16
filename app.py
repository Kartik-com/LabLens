"""Streamlit UI for LabLens — local MedGemma 2 E4B lab report reader."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image

import config
from extractor import (
    ExtractionError,
    PreparedReport,
    extract_lab_results,
    prepare_report_input,
    render_pdf_to_images,
)
from flagger import FLAG_COLORS, flag_results
from model_client import get_model_client
from summarizer import summarize_flagged_results

SAMPLE_FALLBACK_REPORT = """METRO DIAGNOSTICS LABORATORY
Patient Name: Alex Morgan   DOB: 1984-07-19   ID: MD-90421
Collected: 2026-11-10       Report: Complete Blood Count (CBC)

Test Name             Result     Unit        Reference Range
Hemoglobin            10.8       g/dL        13.5 - 17.5
WBC Count             13.4       10^3/uL     4.0 - 11.0
Platelets             245        10^3/uL     150 - 400
RBC Count             3.9        10^6/uL     4.5 - 5.9
MCV                   88.0       fL          80.0 - 100.0
CRP (High-Sens)       <0.5       mg/L        0.0 - 5.0
"""


def _load_built_in_sample() -> str:
    """Load the first sample text report if available, else return fallback."""
    sample_dir = Path(__file__).parent / "sample_reports"
    if sample_dir.exists():
        for candidate in sorted(sample_dir.glob("*.txt")):
            content = candidate.read_text(encoding="utf-8").strip()
            if content:
                return content
    return SAMPLE_FALLBACK_REPORT


def _format_ref_range(row: dict[str, Any]) -> str:
    low = row.get("ref_low")
    high = row.get("ref_high")
    unit = row.get("unit") or ""
    if low is not None and high is not None:
        base = f"{low:g} - {high:g}"
    elif low is not None:
        base = f">= {low:g}"
    elif high is not None:
        base = f"<= {high:g}"
    else:
        return "Not specified"
    return f"{base} {unit}".strip()


def _build_display_dataframe(flagged_rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Create a clean pandas DataFrame for display and CSV export."""
    records: list[dict[str, Any]] = []
    for row in flagged_rows:
        val = row.get("value")
        records.append(
            {
                "Test Name": row.get("test_name", ""),
                "Value": val if val is not None else (row.get("raw_text") or "N/A"),
                "Unit": row.get("unit", ""),
                "Reference Range": _format_ref_range(row),
                "Flag": row.get("flag", "Unknown"),
                "Ref Low": row.get("ref_low"),
                "Ref High": row.get("ref_high"),
                "Raw Text": row.get("raw_text", ""),
            }
        )
    return pd.DataFrame(records)


def _style_flag_row(row: pd.Series) -> list[str]:
    """Apply background/text colors per row based on its Flag column."""
    flag = str(row.get("Flag", "Unknown"))
    bg, fg = FLAG_COLORS.get(flag, FLAG_COLORS["Unknown"])
    style = f"background-color: {bg}; color: {fg}; font-weight: 500;"
    return [style] * len(row)


def _render_left_preview(
    uploaded_file: Any,
    pasted_text: str,
    prepared: PreparedReport | None,
) -> None:
    """Render the original uploaded report (PDF, image, or text) in the left column."""
    st.subheader("Uploaded Report")

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        name = uploaded_file.name
        ext = Path(name).suffix.lower()
        st.caption(f"File: `{name}` ({len(file_bytes):,} bytes)")

        if len(file_bytes) == 0:
            st.error("The uploaded file is empty (0 bytes).")
            return

        if ext in {".png", ".jpg", ".jpeg", ".webp"}:
            try:
                img = Image.open(BytesIO(file_bytes))
                st.image(img, caption=name, use_container_width=True)
            except Exception as exc:
                st.error(f"Could not display image: {exc}")
        elif ext == ".pdf":
            if prepared and prepared.images:
                for idx, img_bytes in enumerate(prepared.images, start=1):
                    st.image(
                        Image.open(BytesIO(img_bytes)),
                        caption=f"{name} — Page {idx}",
                        use_container_width=True,
                    )
            else:
                # Render first pages for visual preview alongside extracted text tab
                try:
                    preview_imgs = render_pdf_to_images(file_bytes, max_pages=2)
                except ExtractionError:
                    preview_imgs = []
                extracted_txt = prepared.preview_text if prepared else ""
                if preview_imgs and extracted_txt:
                    tab_img, tab_txt = st.tabs(["PDF Preview", "Extracted Text"])
                    with tab_img:
                        for idx, img_bytes in enumerate(preview_imgs, start=1):
                            st.image(
                                Image.open(BytesIO(img_bytes)),
                                caption=f"{name} — Page {idx}",
                                use_container_width=True,
                            )
                    with tab_txt:
                        st.text_area(
                            "PDF Text",
                            value=extracted_txt,
                            height=420,
                            disabled=True,
                            label_visibility="collapsed",
                        )
                elif extracted_txt:
                    st.text_area(
                        "PDF Text",
                        value=extracted_txt,
                        height=420,
                        disabled=True,
                        label_visibility="collapsed",
                    )
                else:
                    st.info("Click **Analyze Report** to extract and preview this PDF.")
        else:
            st.code(file_bytes.decode("utf-8", errors="replace"), language="text")
    elif pasted_text.strip():
        st.code(pasted_text, language="text")
    else:
        st.info("Upload a PDF/image or paste lab report text above to preview it here.")


def main() -> None:
    """Run the LabLens Streamlit application."""
    st.set_page_config(
        page_title="LabLens — Local Lab Report Reader",
        page_icon="🧪",
        layout="wide",
    )

    st.warning("Demo only. Not for clinical use.")
    st.title("LabLens")
    st.caption(
        "Local laboratory report extraction and reference-range flagging powered by MedGemma 2 E4B."
    )

    with st.sidebar:
        st.header("Privacy & Runtime")
        st.info("Runs locally. No data is sent to any server.")
        st.markdown(f"**Backend:** `{config.MODEL_BACKEND}`")
        if config.MODEL_BACKEND == "ollama":
            active_model = config.OLLAMA_MODEL_NAME
        elif config.MODEL_BACKEND in ("llamacpp_server", "llama_server"):
            active_model = config.LLAMACPP_MODEL_NAME
        else:
            active_model = config.HF_MODEL_ID
        st.markdown(f"**Model:** `{active_model}`")

        client = get_model_client()
        ok, status_msg = client.health_check()
        if ok:
            st.success(status_msg)
        else:
            st.error(status_msg)

        st.divider()
        st.markdown(
            "**How flagging works**\n\n"
            "1. MedGemma extracts test names, numeric values, units, and reference ranges as JSON.\n"
            "2. Deterministic Python code compares each value against `ref_low` / `ref_high`.\n"
            "3. A second model call summarizes only flagged results."
        )

    if "pasted_report" not in st.session_state:
        st.session_state["pasted_report"] = ""
    if "analysis_state" not in st.session_state:
        st.session_state["analysis_state"] = None

    # Input Controls
    ctrl_col1, ctrl_col2 = st.columns([1, 1])
    with ctrl_col1:
        uploaded_file = st.file_uploader(
            "Upload lab report (PDF, PNG, JPG)",
            type=["pdf", "png", "jpg", "jpeg", "txt"],
            help="All files are processed strictly on your local machine.",
        )
    with ctrl_col2:
        st.write("")
        st.write("")
        btn_sample, btn_clear = st.columns(2)
        with btn_sample:
            if st.button("Load sample report", use_container_width=True):
                st.session_state["pasted_report"] = _load_built_in_sample()
                st.session_state["analysis_state"] = None
        with btn_clear:
            if st.button("Clear text", use_container_width=True):
                st.session_state["pasted_report"] = ""
                st.session_state["analysis_state"] = None

    pasted_text = st.text_area(
        "Or paste lab report text",
        key="pasted_report",
        height=180,
        placeholder="Paste raw lab report text here...",
    )

    analyze_clicked = st.button("Analyze Report", type="primary")

    if analyze_clicked:
        try:
            with st.spinner("Preparing report input..."):
                if uploaded_file is not None:
                    prepared = prepare_report_input(
                        file_bytes=uploaded_file.getvalue(),
                        filename=uploaded_file.name,
                    )
                else:
                    prepared = prepare_report_input(text=pasted_text)

            with st.spinner("Extracting structured results with MedGemma 2 E4B..."):
                extraction = extract_lab_results(prepared, client=client)

            flagged_rows = flag_results(extraction.results)

            with st.spinner("Generating plain-language summary of flagged results..."):
                summary_text = summarize_flagged_results(flagged_rows, client=client)

            st.session_state["analysis_state"] = {
                "prepared": prepared,
                "extraction": extraction,
                "flagged_rows": flagged_rows,
                "summary_text": summary_text,
                "error": None,
            }
        except (ExtractionError, RuntimeError, ValueError) as exc:
            st.session_state["analysis_state"] = {
                "prepared": None,
                "extraction": None,
                "flagged_rows": [],
                "summary_text": "",
                "error": str(exc),
            }

    state = st.session_state.get("analysis_state")
    prepared_preview = state["prepared"] if state else None

    left_col, right_col = st.columns([1, 1.25], gap="large")

    with left_col:
        _render_left_preview(uploaded_file, pasted_text, prepared_preview)

    with right_col:
        st.subheader("Extracted Results & Summary")
        if state is None:
            st.info("Click **Analyze Report** to extract results and flag out-of-range values.")
            return

        if state.get("error"):
            st.error(state["error"])
            return

        prepared_obj: PreparedReport = state["prepared"]
        for w in prepared_obj.warnings:
            st.warning(w)

        extraction = state["extraction"]
        if extraction.retried:
            st.info("Initial JSON response needed formatting repair; succeeded on retry.")

        if extraction.patient_info_present:
            st.caption("Patient identifiers detected in report (processed locally only).")

        flagged_rows: list[dict[str, Any]] = state["flagged_rows"]
        if not flagged_rows:
            st.warning("No laboratory test rows were found in this report.")
        else:
            df = _build_display_dataframe(flagged_rows)
            display_cols = ["Test Name", "Value", "Unit", "Reference Range", "Flag"]
            styled_df = df[display_cols].style.apply(_style_flag_row, axis=1)
            st.dataframe(styled_df, use_container_width=True, hide_index=True)

            # Summary metrics row
            counts = {
                label: sum(1 for r in flagged_rows if r.get("flag") == label)
                for label in ("Normal", "High", "Low", "Unknown")
            }
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Normal", counts["Normal"])
            m2.metric("High", counts["High"])
            m3.metric("Low", counts["Low"])
            m4.metric("Unknown", counts["Unknown"])

            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download results as CSV",
                data=csv_bytes,
                file_name="lablens_results.csv",
                mime="text/csv",
            )

        st.divider()
        st.subheader("Plain-Language Summary (Flagged Results Only)")
        st.write(state["summary_text"])


if __name__ == "__main__":
    main()
