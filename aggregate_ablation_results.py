#!/usr/bin/env python3
"""Aggregate all completed CPGNet ablation runs into paper-ready CSV/Markdown tables."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


VARIANT_ORDER = [
    "base_mil",
    "hard_center",
    "wo_target_guidance",
    "wo_distance_reweight",
    "wo_distance_loss",
    "wo_entropy_reg",
    "wo_distance_module",
    "full",
]
VARIANT_LABELS = {
    "base_mil": "CPGNet w/o PSL",
    "hard_center": "CPGNet w/ Hard Center",
    "wo_target_guidance": "CPGNet w/o Target Guidance",
    "wo_distance_reweight": "CPGNet w/o Distance Reweighting",
    "wo_distance_loss": "CPGNet w/o Distance Loss",
    "wo_entropy_reg": "CPGNet w/o Entropy Regularization",
    "wo_distance_module": "CPGNet w/o Distance Module",
    "full": "CPGNet",
}
METRICS = [
    "auc",
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "weighted_precision",
    "macro_precision",
    "weighted_recall",
    "macro_recall",
    "balanced_accuracy",
    "brier",
    "ece",
    "loss",
]
PAPER_METRICS = [
    ("auc", "AUC"),
    ("accuracy", "ACC"),
    ("macro_f1", "MF1"),
    ("weighted_f1", "WF1"),
    ("weighted_precision", "WP"),
    ("brier", "Brier"),
    ("ece", "ECE"),
]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Aggregate CPGNet ablation results")
    p.add_argument("--results_root", type=str, required=True)
    p.add_argument("--digits", type=int, default=4)
    return p


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect_runs(root: Path):
    rows: List[dict] = []
    incomplete: List[dict] = []
    for status_path in sorted(root.rglob("status.json")):
        run_dir = status_path.parent
        try:
            status = read_json(status_path)
        except Exception as exc:
            incomplete.append({"run_dir": str(run_dir), "status": "invalid_status", "reason": repr(exc)})
            continue
        if status.get("status") != "completed":
            incomplete.append({
                "run_dir": str(run_dir),
                "status": status.get("status", "unknown"),
                "reason": status.get("error", "not completed"),
            })
            continue

        summary_path = run_dir / "summary.json"
        config_path = run_dir / "config.json"
        if not summary_path.exists() or not config_path.exists():
            incomplete.append({"run_dir": str(run_dir), "status": "missing_files", "reason": "summary.json or config.json absent"})
            continue
        try:
            summary = read_json(summary_path)
            config = read_json(config_path)
            test = summary["test"]
            row = {
                "run_dir": str(run_dir),
                "dataset": summary.get("dataset", config.get("dataset_name")),
                "variant": summary.get("variant", config.get("variant")),
                "run_tag": config.get("run_tag", ""),
                "paper_name": config.get("paper_name", VARIANT_LABELS.get(config.get("variant"), config.get("variant"))),
                "seed": summary.get("seed", config.get("seed")),
                "best_epoch": summary.get("best_epoch"),
                "checkpoint_metric": summary.get("checkpoint_metric"),
                "best_metric": summary.get("best_metric"),
                "val_equals_test": config.get("val_equals_test"),
                "gmvae_k": config.get("gmvae_k"),
                "distance_scale": config.get("distance_scale"),
                "distance_loss_weight": config.get("distance_loss_weight"),
                "entropy_weight": config.get("entropy_weight"),
            }
            for metric in METRICS:
                row[metric] = test.get(metric)
            rows.append(row)
        except Exception as exc:
            incomplete.append({"run_dir": str(run_dir), "status": "parse_error", "reason": repr(exc)})
    return pd.DataFrame(rows), pd.DataFrame(incomplete)


def fmt(mean, std, digits: int) -> str:
    if pd.isna(mean):
        return "NA"
    if pd.isna(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f}±{std:.{digits}f}"


def dataframe_to_markdown_no_tabulate(df: pd.DataFrame) -> str:
    """
    不依赖 tabulate，将 DataFrame 转换为 Markdown 表格。
    """
    df = df.copy()

    def format_cell(value) -> str:
        # 缺失值显示为空字符串
        if value is None:
            return ""

        try:
            if pd.isna(value):
                return ""
        except (TypeError, ValueError):
            pass

        # 转换为字符串，并处理 Markdown 特殊字符
        text = str(value)
        text = text.replace("|", r"\|")
        text = text.replace("\n", " ")
        text = text.replace("\r", " ")
        return text

    columns = [format_cell(column) for column in df.columns]

    lines = []

    # Markdown 表头
    lines.append(
        "| " + " | ".join(columns) + " |"
    )

    # Markdown 分隔线
    lines.append(
        "| " + " | ".join(["---"] * len(columns)) + " |"
    )

    # Markdown 数据行
    for row in df.itertuples(index=False, name=None):
        row_text = [format_cell(value) for value in row]
        lines.append(
            "| " + " | ".join(row_text) + " |"
        )

    return "\n".join(lines)


def make_markdown(formatted: pd.DataFrame) -> str:
    """
    按数据集生成论文消融实验 Markdown 表格。
    不依赖 pandas.DataFrame.to_markdown 和 tabulate。
    """
    if formatted.empty:
        return "No completed runs were found.\n"

    lines = []

    for dataset, subset in formatted.groupby("Dataset", sort=False):
        lines.append(f"## {dataset}")
        lines.append("")

        table_df = subset.drop(columns=["Dataset"])
        lines.append(dataframe_to_markdown_no_tabulate(table_df))
        lines.append("")

    return "\n".join(lines)



def main() -> int:
    args = parser().parse_args()
    root = Path(args.results_root)
    output_dir = root / "Aggregated"
    output_dir.mkdir(parents=True, exist_ok=True)

    runs, incomplete = collect_runs(root)
    runs.to_csv(output_dir / "all_completed_runs.csv", index=False)
    incomplete.to_csv(output_dir / "failed_or_incomplete_runs.csv", index=False)

    if runs.empty:
        print(f"No completed runs found under {root}")
        return 1

    runs["variant_order"] = runs["variant"].map({v: i for i, v in enumerate(VARIANT_ORDER)}).fillna(999)
    runs = runs.sort_values(["dataset", "variant_order", "seed"])
    runs.to_csv(output_dir / "all_completed_runs.csv", index=False)

    runs["experiment_key"] = runs.apply(lambda r: r["variant"] if not str(r.get("run_tag", "")) else f"{r['variant']}__{r['run_tag']}", axis=1)
    runs["display_name"] = runs.apply(lambda r: r["paper_name"] if not str(r.get("run_tag", "")) else f"{r['paper_name']} [{r['run_tag']}]", axis=1)
    grouped = runs.groupby(["dataset", "experiment_key", "display_name"], dropna=False)
    numeric_rows = []
    formatted_rows = []
    for (dataset, variant, paper_name), group in grouped:
        row = {
            "dataset": dataset,
            "variant": variant,
            "paper_name": paper_name,
            "n_runs": int(group.shape[0]),
            "seeds": ",".join(str(int(v)) for v in sorted(group["seed"].dropna().unique())),
        }
        formatted_row = {
            "Dataset": dataset,
            "Method": paper_name or VARIANT_LABELS.get(variant, variant),
            "N": int(group.shape[0]),
        }
        for metric in METRICS:
            values = pd.to_numeric(group[metric], errors="coerce")
            mean = values.mean()
            std = values.std(ddof=1) if values.notna().sum() > 1 else np.nan
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
        for metric, label in PAPER_METRICS:
            formatted_row[label] = fmt(row[f"{metric}_mean"], row[f"{metric}_std"], args.digits)
        numeric_rows.append(row)
        formatted_rows.append(formatted_row)

    numeric = pd.DataFrame(numeric_rows)
    numeric["variant_order"] = numeric["variant"].map({v: i for i, v in enumerate(VARIANT_ORDER)}).fillna(999)
    numeric = numeric.sort_values(["dataset", "variant_order"]).drop(columns=["variant_order"])
    numeric.to_csv(output_dir / "ablation_summary_numeric.csv", index=False)

    formatted = pd.DataFrame(formatted_rows)
    method_order = {VARIANT_LABELS.get(v, v): i for i, v in enumerate(VARIANT_ORDER)}
    formatted["variant_order"] = formatted["Method"].map(method_order).fillna(999)
    formatted = formatted.sort_values(["Dataset", "variant_order"]).drop(columns=["variant_order"])
    formatted.to_csv(output_dir / "ablation_table_paper.csv", index=False)
    (output_dir / "ablation_table_paper.md").write_text(make_markdown(formatted), encoding="utf-8")

    # One wide table with the original paper's five main metrics for easy copy/paste.
    wide_rows = []
    for _, row in formatted.iterrows():
        wide_rows.append({
            "Dataset": row["Dataset"],
            "Method": row["Method"],
            "AUC": row["AUC"],
            "ACC": row["ACC"],
            "MF1": row["MF1"],
            "WF1": row["WF1"],
            "WP": row["WP"],
        })
    pd.DataFrame(wide_rows).to_csv(output_dir / "table_II_copy_ready.csv", index=False)

    # Per-dataset files are convenient when the journal table is too wide.
    for dataset, subset in formatted.groupby("Dataset", sort=False):
        safe_name = str(dataset).replace("/", "_").replace(" ", "_")
        subset.drop(columns=["Dataset"]).to_csv(output_dir / f"ablation_table_{safe_name}.csv", index=False)

    print(f"Collected {len(runs)} completed runs.")
    print(f"Paper-ready table: {output_dir / 'ablation_table_paper.csv'}")
    print(f"Copy-ready Table II: {output_dir / 'table_II_copy_ready.csv'}")
    if not incomplete.empty:
        print(f"Incomplete runs: {output_dir / 'failed_or_incomplete_runs.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
