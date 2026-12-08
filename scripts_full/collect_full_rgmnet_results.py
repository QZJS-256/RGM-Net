#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

SEEDS_DEFAULT = [1, 42, 100]

METRICS = [
    ("AUC", "auc"),
    ("ACC", "accuracy"),
    ("Balanced ACC", "balanced_accuracy"),
    ("M-F1", "macro_f1"),
    ("W-F1", "weighted_f1"),
    ("M-P", "macro_precision"),
    ("W-P", "weighted_precision"),
    ("M-R", "macro_recall"),
    ("W-R", "weighted_recall"),
]

def load_results(root: Path, seeds):
    rows = []
    for seed in seeds:
        run_dir = root / f"seed_{seed}"
        files = sorted(run_dir.glob("*_metrics.json"))
        if len(files) != 1:
            raise FileNotFoundError(
                f"Expected exactly one *_metrics.json under {run_dir}; found {len(files)}."
            )
        data = json.loads(files[0].read_text(encoding="utf-8"))
        test = data["test"]
        row = {"Model": "Full RGM-Net", "Seed": seed, "Metrics JSON": str(files[0])}
        for display, key in METRICS:
            value = float(test[key])
            if not math.isfinite(value):
                raise ValueError(f"Non-finite {key} in {files[0]}: {value}")
            row[display] = value
        rows.append(row)
    return rows

def summarize(rows, digits):
    summary = {"Model": "Full RGM-Net"}
    for display, _ in METRICS:
        values = [float(r[display]) for r in rows]
        mu = mean(values)
        sd = stdev(values) if len(values) > 1 else 0.0
        summary[display] = f"{mu:.{digits}f} ± {sd:.{digits}f}"
        summary[f"{display} Mean"] = mu
        summary[f"{display} SD"] = sd
    return summary

def write_csvs(root: Path, rows, summary):
    per_seed_path = root / "Full_RGMNet_per_seed.csv"
    fields = ["Model", "Seed"] + [m[0] for m in METRICS] + ["Metrics JSON"]
    with per_seed_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    summary_path = root / "Full_RGMNet_summary_mean_sd.csv"
    summary_fields = ["Model"] + [m[0] for m in METRICS]
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=summary_fields)
        w.writeheader()
        w.writerow({k: summary[k] for k in summary_fields})
    return per_seed_path, summary_path

def write_excel(root: Path, rows, summary, seeds, digits):
    path = root / "Full_RGMNet_statistics.xlsx"
    wb = Workbook()

    ws = wb.active
    ws.title = "Paper_Ready"
    ws.sheet_view.showGridLines = False

    headers = ["Model"] + [m[0] for m in METRICS]
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(headers))
    c = ws.cell(1, 1, "FULL RGM-NET PERFORMANCE ACROSS RANDOM SEEDS")
    c.font = Font(name="Times New Roman", size=11, bold=True, color="FFFFFF")
    c.fill = PatternFill("solid", fgColor="1F4E78")
    c.alignment = Alignment(horizontal="center")

    for j, h in enumerate(headers, 1):
        c = ws.cell(2, j, h)
        c.font = Font(name="Times New Roman", size=10, bold=True)
        c.fill = PatternFill("solid", fgColor="D9EAF7")
        c.alignment = Alignment(horizontal="center")

    values = [summary["Model"]] + [summary[m[0]] for m in METRICS]
    for j, value in enumerate(values, 1):
        c = ws.cell(3, j, value)
        c.font = Font(name="Times New Roman", size=10, bold=True)
        c.fill = PatternFill("solid", fgColor="DDEBF7")
        c.alignment = Alignment(horizontal="center")

    ws.merge_cells(start_row=5, start_column=1, end_row=5, end_column=len(headers))
    c = ws.cell(5, 1, "Values are mean ± SD over seeds " + ", ".join(map(str, seeds)) + ".")
    c.font = Font(name="Times New Roman", size=9, italic=True, color="666666")

    for i, width in enumerate([22] + [18] * len(METRICS), 1):
        ws.column_dimensions[get_column_letter(i)].width = width

    wp = wb.create_sheet("Per_Seed")
    pheaders = ["Model", "Seed"] + [m[0] for m in METRICS] + ["Metrics JSON"]
    for j, h in enumerate(pheaders, 1):
        c = wp.cell(1, j, h)
        c.font = Font(name="Times New Roman", size=10, bold=True)
        c.fill = PatternFill("solid", fgColor="D9EAF7")
        c.alignment = Alignment(horizontal="center")
    for i, row in enumerate(rows, 2):
        for j, h in enumerate(pheaders, 1):
            c = wp.cell(i, j, row[h])
            if h in [m[0] for m in METRICS]:
                c.number_format = "0." + "0" * digits

    wn = wb.create_sheet("Mean_SD_Numeric")
    nheaders = ["Model"]
    for display, _ in METRICS:
        nheaders += [f"{display} Mean", f"{display} SD"]
    for j, h in enumerate(nheaders, 1):
        c = wn.cell(1, j, h)
        c.font = Font(name="Times New Roman", size=10, bold=True)
        c.fill = PatternFill("solid", fgColor="D9EAF7")
    wn.cell(2, 1, "Full RGM-Net")
    col = 2
    for display, _ in METRICS:
        wn.cell(2, col, summary[f"{display} Mean"]).number_format = "0." + "0" * digits
        wn.cell(2, col + 1, summary[f"{display} SD"]).number_format = "0." + "0" * digits
        col += 2

    wb.save(path)
    return path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS_DEFAULT)
    parser.add_argument("--digits", type=int, default=4)
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    rows = load_results(root, args.seeds)
    summary = summarize(rows, args.digits)
    per_seed_csv, summary_csv = write_csvs(root, rows, summary)
    excel_path = write_excel(root, rows, summary, args.seeds, args.digits)

    print("\nFull RGM-Net summary:")
    print(" | ".join(["Model"] + [m[0] for m in METRICS]))
    print(" | ".join(["---"] * (1 + len(METRICS))))
    print(" | ".join([summary["Model"]] + [summary[m[0]] for m in METRICS]))

    print("\nGenerated:")
    print(per_seed_csv)
    print(summary_csv)
    print(excel_path)

if __name__ == "__main__":
    main()
