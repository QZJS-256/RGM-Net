#!/usr/bin/env python3
"""Aggregate the 13 SefMIC OFAT runs into paper-ready tables.

Reads each run's *_metrics.json file and extracts metrics from its "test" split.
For multi-class experiments, AUC is macro one-vs-rest (auc_macro_ovr).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

EXPERIMENTS = [
    {
        "tag": "baseline_K2_M5_sigma1_p0p1_ld0p1_ls1e-4",
        "experiment": "Baseline",
        "parameter": "Baseline",
        "value": "Default",
        "K": 2, "M": 5, "sigma": 1.0, "p": 0.1,
        "lambda_d": 0.1, "lambda_s": 1e-4,
    },
    {
        "tag": "K3", "experiment": "K = 3",
        "parameter": "Cluster number (K)", "value": "3",
        "K": 3, "M": 5, "sigma": 1.0, "p": 0.1,
        "lambda_d": 0.1, "lambda_s": 1e-4,
    },
    {
        "tag": "K4", "experiment": "K = 4",
        "parameter": "Cluster number (K)", "value": "4",
        "K": 4, "M": 5, "sigma": 1.0, "p": 0.1,
        "lambda_d": 0.1, "lambda_s": 1e-4,
    },
    {
        "tag": "M3", "experiment": "M = 3",
        "parameter": "Target-guiding instances (M)", "value": "3",
        "K": 2, "M": 3, "sigma": 1.0, "p": 0.1,
        "lambda_d": 0.1, "lambda_s": 1e-4,
    },
    {
        "tag": "M7", "experiment": "M = 7",
        "parameter": "Target-guiding instances (M)", "value": "7",
        "K": 2, "M": 7, "sigma": 1.0, "p": 0.1,
        "lambda_d": 0.1, "lambda_s": 1e-4,
    },
    {
        "tag": "sigma0p5", "experiment": "sigma = 0.5",
        "parameter": "Gaussian sigma", "value": "0.5",
        "K": 2, "M": 5, "sigma": 0.5, "p": 0.1,
        "lambda_d": 0.1, "lambda_s": 1e-4,
    },
    {
        "tag": "sigma1p5", "experiment": "sigma = 1.5",
        "parameter": "Gaussian sigma", "value": "1.5",
        "K": 2, "M": 5, "sigma": 1.5, "p": 0.1,
        "lambda_d": 0.1, "lambda_s": 1e-4,
    },
    {
        "tag": "drop_path0", "experiment": "p = 0",
        "parameter": "DropPath probability (p)", "value": "0",
        "K": 2, "M": 5, "sigma": 1.0, "p": 0.0,
        "lambda_d": 0.1, "lambda_s": 1e-4,
    },
    {
        "tag": "drop_path0p2", "experiment": "p = 0.2",
        "parameter": "DropPath probability (p)", "value": "0.2",
        "K": 2, "M": 5, "sigma": 1.0, "p": 0.2,
        "lambda_d": 0.1, "lambda_s": 1e-4,
    },
    {
        "tag": "lambda_d0p05", "experiment": "lambda_d = 0.05",
        "parameter": "Distance loss weight (lambda_d)", "value": "0.05",
        "K": 2, "M": 5, "sigma": 1.0, "p": 0.1,
        "lambda_d": 0.05, "lambda_s": 1e-4,
    },
    {
        "tag": "lambda_d0p2", "experiment": "lambda_d = 0.2",
        "parameter": "Distance loss weight (lambda_d)", "value": "0.2",
        "K": 2, "M": 5, "sigma": 1.0, "p": 0.1,
        "lambda_d": 0.2, "lambda_s": 1e-4,
    },
    {
        "tag": "lambda_s1e-5", "experiment": "lambda_s = 1e-5",
        "parameter": "Sparsity loss weight (lambda_s)", "value": "1e-5",
        "K": 2, "M": 5, "sigma": 1.0, "p": 0.1,
        "lambda_d": 0.1, "lambda_s": 1e-5,
    },
    {
        "tag": "lambda_s1e-3", "experiment": "lambda_s = 1e-3",
        "parameter": "Sparsity loss weight (lambda_s)", "value": "1e-3",
        "K": 2, "M": 5, "sigma": 1.0, "p": 0.1,
        "lambda_d": 0.1, "lambda_s": 1e-3,
    },
]

FIELDS = [
    "Experiment", "Changed parameter", "Value",
    "K", "M", "Gaussian sigma", "DropPath p",
    "Distance loss weight", "Sparsity loss weight",
    "Accuracy", "AUC (macro OVR)", "Macro-F1",
    "Balanced Accuracy", "Status",
]
METRIC_KEYS = {
    "Accuracy": "accuracy",
    "AUC (macro OVR)": "auc_macro_ovr",
    "Macro-F1": "macro_f1",
    "Balanced Accuracy": "balanced_accuracy",
}


def finite_or_blank(value):
    if value is None:
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return number if math.isfinite(number) else ""


def load_metrics(json_path: Path):
    with json_path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)

    # Current SefMIC evaluator writes a dictionary with train/val/test splits.
    test_metrics = payload.get("test", payload)
    if not isinstance(test_metrics, dict):
        raise ValueError(f"Unexpected metrics JSON structure: {json_path}")
    return test_metrics


def build_rows(output_dir: Path, dataset_name: str):
    rows = []
    missing = []
    for spec in EXPERIMENTS:
        filename = f"{dataset_name}_RGM_sens_{spec['tag']}_metrics.json"
        metrics_path = output_dir / filename
        row = {
            "Experiment": spec["experiment"],
            "Changed parameter": spec["parameter"],
            "Value": spec["value"],
            "K": spec["K"],
            "M": spec["M"],
            "Gaussian sigma": spec["sigma"],
            "DropPath p": spec["p"],
            "Distance loss weight": spec["lambda_d"],
            "Sparsity loss weight": spec["lambda_s"],
        }

        if not metrics_path.is_file():
            missing.append(str(metrics_path))
            row.update({key: "" for key in METRIC_KEYS})
            row["Status"] = "MISSING"
        else:
            metrics = load_metrics(metrics_path)
            for column, key in METRIC_KEYS.items():
                value = metrics.get(key)
                # AUC is reported as macro OVR for this multi-class task.
                if column == "AUC (macro OVR)" and value is None:
                    value = metrics.get("auc")
                row[column] = finite_or_blank(value)

            absent = [name for name in METRIC_KEYS if row[name] == ""]
            row["Status"] = (
                "OK" if not absent else "INCOMPLETE: " + ", ".join(absent)
            )
        rows.append(row)
    return rows, missing


def write_csv(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows, path: Path):
    columns = [
        "Experiment", "Accuracy", "AUC (macro OVR)",
        "Macro-F1", "Balanced Accuracy",
    ]
    lines = [
        "# Six-parameter sensitivity analysis",
        "",
        "Test-set metrics. AUC is macro one-vs-rest (OVR) for the multi-class task.",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column, "")
            if isinstance(value, float):
                value = f"{value:.4f}"
            values.append(str(value) if value != "" else "N/A")
        lines.append("| " + " | ".join(values) + " |")
    lines.extend([
        "",
        "Detailed parameter settings are available in the companion CSV/Excel file.",
        "Metrics are stored as proportions on a 0-1 scale.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_xlsx(rows, path: Path):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill, Alignment
        from openpyxl.utils import get_column_letter
    except ImportError:
        print("WARNING: openpyxl is not installed; Excel file was skipped.")
        return False

    workbook = Workbook()
    paper = workbook.active
    paper.title = "Paper Table"
    paper_headers = [
        "Experiment", "Accuracy", "AUC (macro OVR)",
        "Macro-F1", "Balanced Accuracy",
    ]
    paper.append(paper_headers)
    for row in rows:
        paper.append([
            row["Experiment"],
            row["Accuracy"],
            row["AUC (macro OVR)"],
            row["Macro-F1"],
            row["Balanced Accuracy"],
        ])

    detail = workbook.create_sheet("Detailed Results")
    detail.append(FIELDS)
    for row in rows:
        detail.append([row.get(field, "") for field in FIELDS])

    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    for sheet in workbook.worksheets:
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center")
        for column_cells in sheet.columns:
            max_length = max(
                len(str(cell.value)) if cell.value is not None else 0
                for cell in column_cells
            )
            sheet.column_dimensions[
                get_column_letter(column_cells[0].column)
            ].width = min(max(max_length + 2, 12), 34)
        for row_cells in sheet.iter_rows(min_row=2):
            for cell in row_cells:
                if isinstance(cell.value, float):
                    cell.number_format = "0.0000"

    workbook.save(path)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-name", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    rows, missing = build_rows(output_dir, args.dataset_name)

    csv_path = output_dir / "Sensitivity_Analysis_Results.csv"
    md_path = output_dir / "Sensitivity_Analysis_Results.md"
    xlsx_path = output_dir / "Sensitivity_Analysis_Results.xlsx"

    write_csv(rows, csv_path)
    write_markdown(rows, md_path)
    xlsx_written = write_xlsx(rows, xlsx_path)

    print("\n================ PAPER-READY TEST RESULTS ================")
    print(
        f"{'Experiment':<20} {'Accuracy':>10} {'AUC-OVR':>10} "
        f"{'Macro-F1':>10} {'Bal.Acc.':>10}"
    )
    for row in rows:
        def fmt(value):
            return f"{value:.4f}" if isinstance(value, float) else "N/A"
        print(
            f"{row['Experiment']:<20} "
            f"{fmt(row['Accuracy']):>10} "
            f"{fmt(row['AUC (macro OVR)']):>10} "
            f"{fmt(row['Macro-F1']):>10} "
            f"{fmt(row['Balanced Accuracy']):>10}"
        )

    print("\nReports saved:")
    print(f"CSV: {csv_path}")
    print(f"Markdown: {md_path}")
    if xlsx_written:
        print(f"Excel: {xlsx_path}")

    if missing:
        print("\nWARNING: Metrics JSON files are missing:")
        for item in missing:
            print(f"  - {item}")
    incomplete = [row for row in rows if row["Status"] != "OK"]
    if incomplete:
        raise SystemExit(
            f"Summary contains {len(incomplete)} missing/incomplete experiment(s). "
            "Check the corresponding training logs and metrics JSON files."
        )


if __name__ == "__main__":
    main()
