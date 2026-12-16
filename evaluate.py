"""Batch evaluation script for LabLens extraction and flagging accuracy."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import config
from extractor import ExtractionError, extract_lab_results, prepare_report_input
from flagger import flag_results
from model_client import get_model_client

BASE_DIR = Path(__file__).parent
DEFAULT_SAMPLES_DIR = BASE_DIR / "sample_reports"
DEFAULT_GT_DIR = BASE_DIR / "ground_truth"
DEFAULT_RESULTS_PATH = BASE_DIR / "results" / "eval_results.md"


@dataclass
class SampleEvalMetrics:
    """Evaluation metrics for a single sample report."""

    sample_name: str
    file_type: str
    gt_count: int
    extracted_count: int
    test_name_matches: int
    value_matches: int
    unit_matches: int
    flag_matches: int
    json_failed: bool
    retried: bool
    elapsed_seconds: float
    error: str = ""


def _normalize_text(text: str) -> str:
    """Normalize test name or unit string for tolerant comparison."""
    cleaned = text.strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", "", cleaned)
    return cleaned


def _normalize_unit(unit: str) -> str:
    """Normalize common lab unit variants for fair matching."""
    u = unit.strip().lower().replace(" ", "")
    u = u.replace("µ", "u").replace("μ", "u")
    aliases = {
        "k/ul": "10^3/ul",
        "10e3/ul": "10^3/ul",
        "x10^3/ul": "10^3/ul",
        "m/ul": "10^6/ul",
        "10e6/ul": "10^6/ul",
        "x10^6/ul": "10^6/ul",
        "miu/l": "uiu/ml",
        "mu/l": "uiu/ml",
        "iu/l": "u/l",
    }
    return aliases.get(u, u)


def _names_match(gt_name: str, pred_name: str) -> bool:
    """Check whether a predicted test name matches ground truth (exact or substring)."""
    a = _normalize_text(gt_name)
    b = _normalize_text(pred_name)
    if not a or not b:
        return False
    return a == b or a in b or b in a


def _values_match(gt_val: float | None, pred_val: float | None) -> bool:
    """Compare numeric values with tolerance."""
    if gt_val is None and pred_val is None:
        return True
    if gt_val is None or pred_val is None:
        return False
    return math.isclose(float(gt_val), float(pred_val), rel_tol=1e-3, abs_tol=1e-3)


def _match_predictions_to_gt(
    gt_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
) -> tuple[int, int, int, int]:
    """Match predicted rows to ground-truth rows and count field matches."""
    used_pred_indices: set[int] = set()
    name_matches = 0
    value_matches = 0
    unit_matches = 0
    flag_matches = 0

    for gt in gt_rows:
        gt_name = str(gt.get("test_name", ""))
        matched_idx: int | None = None
        for idx, pred in enumerate(pred_rows):
            if idx in used_pred_indices:
                continue
            if _names_match(gt_name, str(pred.get("test_name", ""))):
                matched_idx = idx
                break

        if matched_idx is None:
            continue

        used_pred_indices.add(matched_idx)
        pred = pred_rows[matched_idx]
        name_matches += 1

        if _values_match(gt.get("value"), pred.get("value")):
            value_matches += 1
        if _normalize_unit(str(gt.get("unit", ""))) == _normalize_unit(
            str(pred.get("unit", ""))
        ):
            unit_matches += 1
        if str(gt.get("expected_flag", "")) == str(pred.get("flag", "")):
            flag_matches += 1

    return name_matches, value_matches, unit_matches, flag_matches


def run_evaluation(
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    gt_dir: Path = DEFAULT_GT_DIR,
    results_path: Path = DEFAULT_RESULTS_PATH,
    backend: str | None = None,
) -> list[SampleEvalMetrics]:
    """Evaluate extraction and flagging across all sample reports with ground truth."""
    client = get_model_client(backend=backend)
    ok, status_msg = client.health_check()
    if not ok:
        raise RuntimeError(f"Model backend not ready: {status_msg}")

    sample_files = sorted(
        p for p in samples_dir.iterdir() if p.is_file() and not p.name.startswith(".")
    )
    if not sample_files:
        raise RuntimeError(f"No sample reports found in {samples_dir}")

    metrics_list: list[SampleEvalMetrics] = []
    total = len(sample_files)

    for idx, sample_path in enumerate(sample_files, start=1):
        gt_path = gt_dir / f"{sample_path.stem}.json"
        if not gt_path.exists():
            continue

        print(f"[{idx}/{total}] Evaluating {sample_path.name}...", flush=True)
        gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
        gt_rows = gt_data.get("results", [])

        start = time.perf_counter()
        json_failed = False
        retried = False
        error_msg = ""
        flagged_preds: list[dict[str, Any]] = []

        try:
            prepared = prepare_report_input(
                file_bytes=sample_path.read_bytes(),
                filename=sample_path.name,
            )
            extraction = extract_lab_results(prepared, client=client)
            retried = extraction.retried
            flagged_preds = flag_results(extraction.results)
        except ExtractionError as exc:
            json_failed = True
            error_msg = str(exc)
        except Exception as exc:
            json_failed = True
            error_msg = str(exc)

        elapsed = time.perf_counter() - start
        n_match, v_match, u_match, f_match = _match_predictions_to_gt(
            gt_rows, flagged_preds
        )
        print(
            f"  -> done in {elapsed:.1f}s | extracted={len(flagged_preds)}/{len(gt_rows)} "
            f"| flags={f_match}/{len(gt_rows)} | fail={json_failed}",
            flush=True,
        )

        metrics_list.append(
            SampleEvalMetrics(
                sample_name=sample_path.name,
                file_type=sample_path.suffix.lstrip(".").upper(),
                gt_count=len(gt_rows),
                extracted_count=len(flagged_preds),
                test_name_matches=n_match,
                value_matches=v_match,
                unit_matches=u_match,
                flag_matches=f_match,
                json_failed=json_failed,
                retried=retried,
                elapsed_seconds=elapsed,
                error=error_msg,
            )
        )

    _write_eval_markdown(metrics_list, results_path)
    return metrics_list


def _pct(num: int, den: int) -> str:
    if den == 0:
        return "0.0%"
    return f"{(100.0 * num / den):.1f}%"


def _write_eval_markdown(
    metrics: list[SampleEvalMetrics], output_path: Path
) -> None:
    """Save evaluation breakdown and aggregate metrics to markdown."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_samples = len(metrics)
    total_gt = sum(m.gt_count for m in metrics)
    total_names = sum(m.test_name_matches for m in metrics)
    total_vals = sum(m.value_matches for m in metrics)
    total_units = sum(m.unit_matches for m in metrics)
    total_flags = sum(m.flag_matches for m in metrics)
    total_json_fail = sum(1 for m in metrics if m.json_failed)
    avg_time = (
        sum(m.elapsed_seconds for m in metrics) / total_samples
        if total_samples
        else 0.0
    )

    if config.MODEL_BACKEND == "ollama":
        model_label = config.OLLAMA_MODEL_NAME
    elif config.MODEL_BACKEND in ("llamacpp_server", "llama_server"):
        model_label = config.LLAMACPP_MODEL_NAME
    else:
        model_label = config.HF_MODEL_ID

    lines = [
        "# LabLens Evaluation Results",
        "",
        f"- **Backend:** `{config.MODEL_BACKEND}`",
        f"- **Model:** `{model_label}`",
        f"- **Temperature:** `{config.EXTRACTION_TEMPERATURE}`",
        f"- **Samples evaluated:** {total_samples}",
        f"- **Total ground-truth tests:** {total_gt}",
        "",
        "## Aggregate Metrics",
        "",
        "| Metric | Score |",
        "| --- | --- |",
        f"| Test Name Match Accuracy | {total_names}/{total_gt} ({_pct(total_names, total_gt)}) |",
        f"| Value Match Accuracy | {total_vals}/{total_gt} ({_pct(total_vals, total_gt)}) |",
        f"| Unit Match Accuracy | {total_units}/{total_gt} ({_pct(total_units, total_gt)}) |",
        f"| Flag Accuracy (Code vs Ground Truth) | {total_flags}/{total_gt} ({_pct(total_flags, total_gt)}) |",
        f"| JSON Failure Rate | {total_json_fail}/{total_samples} ({_pct(total_json_fail, total_samples)}) |",
        f"| Average Time per Report | {avg_time:.2f}s |",
        "",
        "## Per-Report Breakdown",
        "",
        "| Sample | Type | GT Tests | Extracted | Name Match | Value Match | Unit Match | Flag Match | JSON Failed | Retried | Time (s) | Notes |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |",
    ]

    for m in metrics:
        note = m.error.replace("\n", " ")[:80] if m.error else "OK"
        lines.append(
            f"| {m.sample_name} | {m.file_type} | {m.gt_count} | {m.extracted_count} | "
            f"{m.test_name_matches}/{m.gt_count} | {m.value_matches}/{m.gt_count} | "
            f"{m.unit_matches}/{m.gt_count} | {m.flag_matches}/{m.gt_count} | "
            f"{'Yes' if m.json_failed else 'No'} | {'Yes' if m.retried else 'No'} | "
            f"{m.elapsed_seconds:.2f} | {note} |"
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_summary_table(metrics: list[SampleEvalMetrics]) -> None:
    """Print an ASCII summary table to stdout."""
    total_samples = len(metrics)
    total_gt = sum(m.gt_count for m in metrics)
    total_names = sum(m.test_name_matches for m in metrics)
    total_vals = sum(m.value_matches for m in metrics)
    total_units = sum(m.unit_matches for m in metrics)
    total_flags = sum(m.flag_matches for m in metrics)
    total_json_fail = sum(1 for m in metrics if m.json_failed)
    avg_time = (
        sum(m.elapsed_seconds for m in metrics) / total_samples
        if total_samples
        else 0.0
    )

    print("\n=== LabLens Evaluation Summary ===")
    header = (
        f"{'Sample':<34} {'Type':<5} {'GT':>3} {'Pred':>4} "
        f"{'Name':>6} {'Val':>6} {'Unit':>6} {'Flag':>6} {'Fail':>5} {'Time(s)':>8}"
    )
    print(header)
    print("-" * len(header))
    for m in metrics:
        print(
            f"{m.sample_name:<34} {m.file_type:<5} {m.gt_count:>3} {m.extracted_count:>4} "
            f"{m.test_name_matches:>2}/{m.gt_count:<3} {m.value_matches:>2}/{m.gt_count:<3} "
            f"{m.unit_matches:>2}/{m.gt_count:<3} {m.flag_matches:>2}/{m.gt_count:<3} "
            f"{('YES' if m.json_failed else 'NO'):>5} {m.elapsed_seconds:>8.2f}"
        )
    print("-" * len(header))
    print(f"Test Name Match : {total_names}/{total_gt} ({_pct(total_names, total_gt)})")
    print(f"Value Match     : {total_vals}/{total_gt} ({_pct(total_vals, total_gt)})")
    print(f"Unit Match      : {total_units}/{total_gt} ({_pct(total_units, total_gt)})")
    print(f"Flag Accuracy   : {total_flags}/{total_gt} ({_pct(total_flags, total_gt)})")
    print(f"JSON Fail Rate  : {total_json_fail}/{total_samples} ({_pct(total_json_fail, total_samples)})")
    print(f"Avg Time/Report : {avg_time:.2f}s\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LabLens on sample reports.")
    parser.add_argument("--backend", default=None, help="Override MODEL_BACKEND")
    args = parser.parse_args()
    metrics = run_evaluation(backend=args.backend)
    print_summary_table(metrics)
    print(f"Saved detailed results to {DEFAULT_RESULTS_PATH}")


if __name__ == "__main__":
    main()
