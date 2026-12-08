#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
from statistics import mean, stdev

EXPERIMENTS = [
    ("E0", "Swin-T base"),
    ("E1", "+ Gaussian Guidance"),
    ("E2", "+ Gaussian Guidance + DropPath"),
    ("E3", "+ GME only"),
    ("E4", "+ RGE only"),
    ("E5", "+ RGE + GME (Parallel)"),
]

METRICS = [
    ("AUC", "auc"),
    ("ACC", "accuracy"),
    ("M-F1", "macro_f1"),
    ("W-F1", "weighted_f1"),
    ("M-P", "macro_precision"),
    ("W-P", "weighted_precision"),
    ("M-R", "macro_recall"),
    ("W-R", "weighted_recall"),
]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 42, 100])
    p.add_argument("--digits", type=int, default=4)
    args = p.parse_args()

    root = args.root.expanduser().resolve()
    grouped = {e: {m[0]: [] for m in METRICS} for e, _ in EXPERIMENTS}
    per_seed = []

    for exp_id, method in EXPERIMENTS:
        for seed in args.seeds:
            run_dir = root / exp_id / f"seed_{seed}"
            files = sorted(run_dir.glob("*_metrics.json"))
            if len(files) != 1:
                raise FileNotFoundError(
                    f"Expected exactly one metrics JSON under {run_dir}; found {len(files)}"
                )
            data = json.loads(files[0].read_text(encoding="utf-8"))
            test = data["test"]

            row = {"Experiment": exp_id, "Method": method, "Seed": seed}
            for display, key in METRICS:
                value = float(test[key])
                if not math.isfinite(value):
                    raise ValueError(f"{key} is non-finite in {files[0]}")
                row[display] = value
                grouped[exp_id][display].append(value)
            per_seed.append(row)

    fields = ["Experiment", "Method", "Seed"] + [m[0] for m in METRICS]
    with (root / "Table_III_ablation_per_seed.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(per_seed)

    paper_rows = []
    for exp_id, method in EXPERIMENTS:
        row = {"Experiment": exp_id, "Method": method}
        for display, _ in METRICS:
            vals = grouped[exp_id][display]
            mu = mean(vals)
            sd = stdev(vals) if len(vals) > 1 else 0.0
            row[display] = f"{mu:.{args.digits}f} ± {sd:.{args.digits}f}"
        paper_rows.append(row)

    paper_fields = ["Experiment", "Method"] + [m[0] for m in METRICS]
    with (root / "Table_III_ablation_paper_ready.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        w = csv.DictWriter(f, fieldnames=paper_fields)
        w.writeheader()
        w.writerows(paper_rows)

    print(" | ".join(paper_fields))
    print(" | ".join(["---"] * len(paper_fields)))
    for row in paper_rows:
        print(" | ".join(str(row[k]) for k in paper_fields))

if __name__ == "__main__":
    main()
