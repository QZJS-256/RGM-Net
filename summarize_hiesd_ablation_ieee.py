#!/usr/bin/env python3
"""Summarize HiESD ablation runs into paper-ready IEEE tables.

The script recursively reads prediction CSV files and recomputes:
Macro-P, Macro-R, Macro-F1, Weighted-P, Weighted-R, Weighted-F1, ACC, and AUC.

Outputs:
  - HiESD_ablation_all_runs.csv
  - HiESD_ablation_summary_numeric.csv
  - HiESD_ablation_paper_table.csv
  - HiESD_ablation_paper_table.md
  - HiESD_ablation_paper_table.tex
  - HiESD_metric_glossary.csv
  - HiESD_metric_glossary.tex
  - HiESD_ablation_paired_tests.csv (when SciPy is available)
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

METRICS = [
    ("macro_p", "Macro-P"),
    ("macro_r", "Macro-R"),
    ("macro_f1", "Macro-F1"),
    ("weighted_p", "Weighted-P"),
    ("weighted_r", "Weighted-R"),
    ("weighted_f1", "Weighted-F1"),
    ("acc", "ACC"),
    ("auc", "AUC"),
]

CONFIG_ORDER = [
    "swin_meanpool",
    "no_sefmic",
    "no_leg",
    "no_reweight",
    "no_distance_loss",
    "no_sparsity",
    "full",
    "k3",
    "k4",
    "noncluster0",
    "noncluster10",
    "leg_stage0",
    "leg_full",
    "leg_learnable_filter",
]

CONFIG_LABELS = {
    "swin_meanpool": "Swin-T + Mean Pooling",
    "no_sefmic": "LEG + Mean Pooling",
    "no_leg": "SefMIC (w/o LEG)",
    "no_reweight": "Full w/o Distance Reweighting",
    "no_distance_loss": "Full w/o Distance Loss",
    "no_sparsity": "Full w/o Sparsity Regularization",
    "full": "Full SefMIC+LEG",
    "k3": "Full, K=3",
    "k4": "Full, K=4",
    "noncluster0": "Full, Non-cluster Length=0",
    "noncluster10": "Full, Non-cluster Length=10",
    "leg_stage0": "Full, Scharr LEG",
    "leg_full": "Full, Non-lightweight LEG",
    "leg_learnable_filter": "Full, Learnable LEG Filters",
}

CONFIG_GROUPS = {
    "swin_meanpool": "Core ablations",
    "no_sefmic": "Core ablations",
    "no_leg": "Core ablations",
    "no_reweight": "Core ablations",
    "no_distance_loss": "Core ablations",
    "no_sparsity": "Core ablations",
    "full": "Core ablations",
    "k3": "Cluster-number sensitivity",
    "k4": "Cluster-number sensitivity",
    "noncluster0": "Instance-partition sensitivity",
    "noncluster10": "Instance-partition sensitivity",
    "leg_stage0": "LEG variants",
    "leg_full": "LEG variants",
    "leg_learnable_filter": "LEG variants",
}

GLOSSARY = [
    ("Macro-P", "Macro Average Precision", "宏平均精确率"),
    ("Macro-R", "Macro Average Recall", "宏平均召回率"),
    ("Macro-F1", "Macro Average F1-score", "宏平均 F1 值"),
    ("Weighted-P", "Weighted Average Precision", "加权平均精确率"),
    ("Weighted-R", "Weighted Average Recall", "加权平均召回率"),
    ("Weighted-F1", "Weighted Average F1-score", "加权平均 F1 值"),
    ("ACC", "Accuracy", "准确率"),
    ("AUC", "Area Under the ROC Curve", "ROC 曲线下面积"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Ablation root, usually .../HiESD_S82_R42/Ablation_5seeds",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--positive-class-index", type=int, default=0)
    parser.add_argument(
        "--class-names",
        nargs="+",
        default=["carcinoma", "non_carcinoma"],
    )
    parser.add_argument(
        "--expected-seeds",
        nargs="+",
        type=int,
        default=[1, 7, 42, 123, 2026],
    )
    parser.add_argument("--digits", type=int, default=2)
    parser.add_argument(
        "--percentage",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Report metrics as percentages in paper tables.",
    )
    return parser.parse_args()


def clean_label_text(value: object) -> str:
    text = str(value).strip()
    text = re.sub(r"^\d+[_\-\s]*", "", text)
    return text


def coerce_labels(series: pd.Series, class_names: Sequence[str]) -> np.ndarray:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        return numeric.astype(int).to_numpy()

    mapping: Dict[str, int] = {}
    for index, name in enumerate(class_names):
        mapping[str(name).strip().lower()] = index
        mapping[clean_label_text(name).lower()] = index

    values: List[int] = []
    for value in series:
        key = clean_label_text(value).lower()
        if key not in mapping:
            raise ValueError(
                f"Unable to map label {value!r}. Expected class names: {class_names}"
            )
        values.append(mapping[key])
    return np.asarray(values, dtype=np.int64)


def first_existing_column(
    columns: Iterable[str],
    candidates: Sequence[str],
) -> Optional[str]:
    lookup = {str(column).strip().lower(): str(column) for column in columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def probability_columns(
    df: pd.DataFrame,
    class_names: Sequence[str],
) -> List[Tuple[int, str]]:
    found: Dict[int, str] = {}

    patterns = [
        re.compile(r"^prob_(\d+)(?:_|$)", re.IGNORECASE),
        re.compile(r"^probability_(\d+)(?:_|$)", re.IGNORECASE),
        re.compile(r"^class_(\d+)_prob", re.IGNORECASE),
        re.compile(r"^score_(\d+)(?:_|$)", re.IGNORECASE),
    ]

    for column in df.columns:
        name = str(column).strip()
        for pattern in patterns:
            match = pattern.search(name)
            if match:
                found[int(match.group(1))] = str(column)
                break

    # Fallback: columns such as carcinoma_probability.
    if not found:
        for index, class_name in enumerate(class_names):
            clean_name = clean_label_text(class_name).lower()
            for column in df.columns:
                key = str(column).strip().lower()
                if clean_name in key and ("prob" in key or "score" in key):
                    found[index] = str(column)
                    break

    return sorted(found.items(), key=lambda item: item[0])


def infer_config_and_seed(csv_path: Path, root: Path) -> Tuple[str, int]:
    relative = csv_path.relative_to(root)
    parts = list(relative.parts)

    config = parts[0] if parts else "unknown"
    seed: Optional[int] = None

    for part in parts:
        match = re.search(r"(?:seed[_\-]?)(\d+)", part, flags=re.IGNORECASE)
        if match:
            seed = int(match.group(1))
            break

    if seed is None:
        match = re.search(r"(?:seed[_\-]?)(\d+)", csv_path.name, flags=re.IGNORECASE)
        if match:
            seed = int(match.group(1))

    if seed is None:
        raise ValueError(f"Unable to infer random seed from: {csv_path}")

    # When files are nested below an extra dataset/experiment directory,
    # use the nearest known configuration in the relative path.
    for part in parts:
        if part in CONFIG_LABELS:
            config = part
            break

    return config, seed


def compute_metrics(
    csv_path: Path,
    class_names: Sequence[str],
    positive_class_index: int,
) -> Dict[str, float]:
    df = pd.read_csv(csv_path)

    true_col = first_existing_column(
        df.columns,
        ["true_label", "label", "labels", "y_true", "target", "ground_truth"],
    )
    pred_col = first_existing_column(
        df.columns,
        ["predicted_label", "pred_label", "prediction", "y_pred", "pred"],
    )

    if true_col is None:
        raise ValueError(
            f"No true-label column found in {csv_path}. Columns: {list(df.columns)}"
        )

    y_true = coerce_labels(df[true_col], class_names)
    prob_cols = probability_columns(df, class_names)

    if pred_col is not None:
        y_pred = coerce_labels(df[pred_col], class_names)
    elif prob_cols:
        probability_matrix = np.column_stack(
            [pd.to_numeric(df[column], errors="raise").to_numpy() for _, column in prob_cols]
        )
        y_pred = np.asarray([prob_cols[i][0] for i in probability_matrix.argmax(axis=1)])
    else:
        raise ValueError(
            f"No predicted-label or probability columns found in {csv_path}."
        )

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )
    acc = accuracy_score(y_true, y_pred)

    auc = float("nan")
    try:
        class_indices = sorted(set(y_true.tolist()))
        if len(class_names) == 2:
            score_col = dict(prob_cols).get(positive_class_index)
            if score_col is None:
                raise ValueError(
                    f"Probability column for positive class {positive_class_index} is missing."
                )
            positive_score = pd.to_numeric(df[score_col], errors="raise").to_numpy()
            y_binary = (y_true == positive_class_index).astype(np.int64)
            auc = roc_auc_score(y_binary, positive_score)
        else:
            prob_map = dict(prob_cols)
            expected_indices = list(range(len(class_names)))
            missing = [index for index in expected_indices if index not in prob_map]
            if missing:
                raise ValueError(f"Missing probability columns for classes: {missing}")
            probability_matrix = np.column_stack(
                [
                    pd.to_numeric(df[prob_map[index]], errors="raise").to_numpy()
                    for index in expected_indices
                ]
            )
            auc = roc_auc_score(
                y_true,
                probability_matrix,
                labels=expected_indices,
                average="macro",
                multi_class="ovr",
            )
    except ValueError as exc:
        print(f"WARNING: AUC could not be computed for {csv_path}: {exc}")

    return {
        "macro_p": float(macro_p),
        "macro_r": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_p": float(weighted_p),
        "weighted_r": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "acc": float(acc),
        "auc": float(auc),
    }


def find_prediction_files(root: Path) -> List[Path]:
    candidates = sorted(root.rglob("*_predictions.csv"))
    if not candidates:
        candidates = sorted(root.rglob("*predictions*.csv"))
    return candidates


def t_critical_975(df: int) -> float:
    # Exact common values; normal approximation for larger df.
    values = {
        1: 12.706,
        2: 4.303,
        3: 3.182,
        4: 2.776,
        5: 2.571,
        6: 2.447,
        7: 2.365,
        8: 2.306,
        9: 2.262,
        10: 2.228,
        15: 2.131,
        20: 2.086,
        30: 2.042,
    }
    if df in values:
        return values[df]
    if df < 15:
        lower = max(key for key in values if key < df)
        upper = min(key for key in values if key > df)
        ratio = (df - lower) / (upper - lower)
        return values[lower] + ratio * (values[upper] - values[lower])
    if df < 30:
        lower, upper = 15, 30
        ratio = (df - lower) / (upper - lower)
        return values[lower] + ratio * (values[upper] - values[lower])
    return 1.96


def summarize_runs(all_runs: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []

    for config, group in all_runs.groupby("config", sort=False):
        row: Dict[str, object] = {
            "config": config,
            "model": CONFIG_LABELS.get(config, config),
            "group": CONFIG_GROUPS.get(config, "Other"),
            "n": int(group["seed"].nunique()),
            "seeds": ",".join(str(seed) for seed in sorted(group["seed"].unique())),
        }

        n = int(group["seed"].nunique())
        for key, _ in METRICS:
            values = pd.to_numeric(group[key], errors="coerce").dropna()
            mean = float(values.mean()) if len(values) else float("nan")
            std = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
            ci95 = (
                t_critical_975(len(values) - 1) * std / math.sqrt(len(values))
                if len(values) > 1
                else float("nan")
            )
            row[f"{key}_mean"] = mean
            row[f"{key}_std"] = std
            row[f"{key}_ci95"] = ci95
        rows.append(row)

    summary = pd.DataFrame(rows)
    rank = {config: index for index, config in enumerate(CONFIG_ORDER)}
    summary["_order"] = summary["config"].map(rank).fillna(len(rank))
    summary = summary.sort_values(["_order", "config"]).drop(columns=["_order"])
    return summary.reset_index(drop=True)


def formatted_value(mean: float, std: float, scale: float, digits: int) -> str:
    if not (np.isfinite(mean) and np.isfinite(std)):
        return "N/A"
    return f"{mean * scale:.{digits}f} ± {std * scale:.{digits}f}"


def build_paper_table(
    summary: pd.DataFrame,
    scale: float,
    digits: int,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for _, source in summary.iterrows():
        row: Dict[str, object] = {
            "Model / Variant": source["model"],
            "Seeds": source["seeds"],
            "N": int(source["n"]),
        }
        for key, label in METRICS:
            row[label] = formatted_value(
                float(source[f"{key}_mean"]),
                float(source[f"{key}_std"]),
                scale,
                digits,
            )
        rows.append(row)
    return pd.DataFrame(rows)


def escape_latex(text: object) -> str:
    value = str(text)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in value)


def ranked_latex_values(
    summary: pd.DataFrame,
    key: str,
    scale: float,
    digits: int,
) -> Dict[str, str]:
    means = summary.set_index("config")[f"{key}_mean"].astype(float)
    finite = means[np.isfinite(means)]
    if finite.empty:
        return {config: "N/A" for config in summary["config"]}

    unique_values = sorted(set(finite.tolist()), reverse=True)
    best = unique_values[0]
    second = unique_values[1] if len(unique_values) > 1 else None

    output: Dict[str, str] = {}
    for _, row in summary.iterrows():
        config = str(row["config"])
        mean = float(row[f"{key}_mean"])
        std = float(row[f"{key}_std"])
        if not (np.isfinite(mean) and np.isfinite(std)):
            output[config] = "N/A"
            continue

        value = f"{mean * scale:.{digits}f} $\\pm$ {std * scale:.{digits}f}"
        if np.isclose(mean, best, rtol=0.0, atol=1e-12):
            value = rf"\textbf{{{value}}}"
        elif second is not None and np.isclose(mean, second, rtol=0.0, atol=1e-12):
            value = rf"\underline{{{value}}}"
        output[config] = value
    return output


def write_latex_table(
    summary: pd.DataFrame,
    output_path: Path,
    scale: float,
    digits: int,
    expected_seeds: Sequence[int],
    positive_class_index: int,
    class_names: Sequence[str],
) -> None:
    ranked = {
        key: ranked_latex_values(summary, key, scale, digits)
        for key, _ in METRICS
    }

    seed_text = ", ".join(str(seed) for seed in expected_seeds)
    positive_name = class_names[positive_class_index]

    lines = [
        r"% Requires: \usepackage{graphicx}, \usepackage{booktabs}",
        r"\begin{table*}[!t]",
        r"\centering",
        (
            r"\caption{Ablation results on the HiESD\_S82\_R42 dataset. "
            rf"Results are reported as mean $\pm$ standard deviation (\%) over "
            rf"five independent runs using random seeds $\{{{seed_text}\}}$. "
            r"The best and second-best results are shown in bold and underlined, respectively.}"
        ),
        r"\label{tab:hiesd_ablation}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        (
            r"Model / Variant & Macro-P & Macro-R & Macro-F1 & Weighted-P & "
            r"Weighted-R & Weighted-F1 & ACC & AUC \\"
        ),
        r"\midrule",
    ]

    previous_group: Optional[str] = None
    for _, row in summary.iterrows():
        config = str(row["config"])
        current_group = str(row["group"])
        if previous_group is not None and current_group != previous_group:
            lines.append(r"\midrule")
        previous_group = current_group

        cells = [escape_latex(row["model"])]
        for key, _ in METRICS:
            cells.append(ranked[key][config])
        lines.append(" & ".join(cells) + r" \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            (
                rf"\vspace{{1mm}}\footnotesize{{For the binary AUC, "
                rf"\textit{{{escape_latex(positive_name)}}} (class index "
                rf"{positive_class_index}) is treated as the positive class.}}"
            ),
            r"\end{table*}",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_glossary(output_dir: Path) -> None:
    glossary = pd.DataFrame(
        GLOSSARY,
        columns=["Abbreviation", "English Metric Name", "Chinese Name"],
    )
    glossary.to_csv(
        output_dir / "HiESD_metric_glossary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    lines = [
        r"% Metric glossary matching the requested indicator table.",
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Evaluation metric definitions.}",
        r"\label{tab:metric_definitions}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lll}",
        r"\toprule",
        r"Abbreviation & English Metric Name & Chinese Name \\",
        r"\midrule",
    ]
    for abbreviation, english, chinese in GLOSSARY:
        lines.append(
            f"{escape_latex(abbreviation)} & "
            f"{escape_latex(english)} & "
            f"{escape_latex(chinese)} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ]
    )
    (output_dir / "HiESD_metric_glossary.tex").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def write_paired_tests(
    all_runs: pd.DataFrame,
    output_path: Path,
) -> None:
    try:
        from scipy.stats import wilcoxon
    except Exception:
        print("INFO: SciPy is unavailable; paired Wilcoxon tests were skipped.")
        return

    full = all_runs[all_runs["config"] == "full"].set_index("seed")
    if full.empty:
        print("INFO: full configuration is absent; paired tests were skipped.")
        return

    rows: List[Dict[str, object]] = []
    for config in CONFIG_ORDER:
        if config == "full":
            continue
        other = all_runs[all_runs["config"] == config].set_index("seed")
        common_seeds = sorted(set(full.index).intersection(other.index))
        if len(common_seeds) < 2:
            continue

        for key, label in METRICS:
            full_values = full.loc[common_seeds, key].astype(float).to_numpy()
            other_values = other.loc[common_seeds, key].astype(float).to_numpy()
            differences = full_values - other_values

            if np.allclose(differences, 0.0):
                statistic, p_value = 0.0, 1.0
            else:
                try:
                    statistic, p_value = wilcoxon(
                        full_values,
                        other_values,
                        alternative="two-sided",
                        zero_method="wilcox",
                    )
                except ValueError:
                    statistic, p_value = float("nan"), float("nan")

            rows.append(
                {
                    "comparison": f"full vs {config}",
                    "variant": CONFIG_LABELS.get(config, config),
                    "metric": label,
                    "n_paired_seeds": len(common_seeds),
                    "seeds": ",".join(map(str, common_seeds)),
                    "mean_difference_full_minus_variant": float(
                        np.nanmean(differences)
                    ),
                    "wilcoxon_statistic": statistic,
                    "p_value_uncorrected": p_value,
                }
            )

    if not rows:
        return

    result = pd.DataFrame(rows)
    # Holm correction across all generated comparisons.
    valid = result["p_value_uncorrected"].notna()
    p_values = result.loc[valid, "p_value_uncorrected"].to_numpy()
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running_max = 0.0
    m = len(p_values)
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * p_values[index])
        running_max = max(running_max, value)
        adjusted[index] = running_max
    result.loc[valid, "p_value_holm"] = adjusted
    result.to_csv(output_path, index=False, encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else root / "Summary"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    prediction_files = find_prediction_files(root)
    if not prediction_files:
        raise FileNotFoundError(
            f"No prediction CSV files were found under: {root}"
        )

    rows: List[Dict[str, object]] = []
    failures: List[str] = []

    for csv_path in prediction_files:
        try:
            config, seed = infer_config_and_seed(csv_path, root)
            metrics = compute_metrics(
                csv_path,
                class_names=args.class_names,
                positive_class_index=args.positive_class_index,
            )
            rows.append(
                {
                    "config": config,
                    "model": CONFIG_LABELS.get(config, config),
                    "group": CONFIG_GROUPS.get(config, "Other"),
                    "seed": seed,
                    "prediction_file": str(csv_path),
                    **metrics,
                }
            )
        except Exception as exc:
            failures.append(f"{csv_path}: {exc}")

    if not rows:
        raise RuntimeError(
            "All prediction files failed to parse:\n" + "\n".join(failures)
        )

    all_runs = pd.DataFrame(rows)
    rank = {config: index for index, config in enumerate(CONFIG_ORDER)}
    all_runs["_order"] = all_runs["config"].map(rank).fillna(len(rank))
    all_runs = (
        all_runs.sort_values(["_order", "config", "seed"])
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )

    all_runs.to_csv(
        output_dir / "HiESD_ablation_all_runs.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = summarize_runs(all_runs)
    summary.to_csv(
        output_dir / "HiESD_ablation_summary_numeric.csv",
        index=False,
        encoding="utf-8-sig",
    )

    expected = set(args.expected_seeds)
    completeness_rows = []
    for config, group in all_runs.groupby("config"):
        actual = set(int(seed) for seed in group["seed"])
        completeness_rows.append(
            {
                "config": config,
                "model": CONFIG_LABELS.get(config, config),
                "expected_seeds": ",".join(map(str, sorted(expected))),
                "completed_seeds": ",".join(map(str, sorted(actual))),
                "missing_seeds": ",".join(map(str, sorted(expected - actual))),
                "complete": expected.issubset(actual),
            }
        )
    pd.DataFrame(completeness_rows).to_csv(
        output_dir / "HiESD_ablation_completeness.csv",
        index=False,
        encoding="utf-8-sig",
    )

    scale = 100.0 if args.percentage else 1.0
    paper_table = build_paper_table(summary, scale, args.digits)
    paper_table.to_csv(
        output_dir / "HiESD_ablation_paper_table.csv",
        index=False,
        encoding="utf-8-sig",
    )
    # paper_table.to_markdown(
    #     output_dir / "HiESD_ablation_paper_table.md",
    #     index=False,
    # )

    write_latex_table(
        summary,
        output_dir / "HiESD_ablation_paper_table.tex",
        scale=scale,
        digits=args.digits,
        expected_seeds=args.expected_seeds,
        positive_class_index=args.positive_class_index,
        class_names=args.class_names,
    )
    write_glossary(output_dir)
    write_paired_tests(
        all_runs,
        output_dir / "HiESD_ablation_paired_tests.csv",
    )

    if failures:
        (output_dir / "HiESD_ablation_parse_warnings.txt").write_text(
            "\n".join(failures),
            encoding="utf-8",
        )

    print(f"Processed prediction files: {len(rows)}")
    print(f"Summary directory: {output_dir}")
    print("Paper-ready LaTeX table:")
    print(output_dir / "HiESD_ablation_paper_table.tex")


if __name__ == "__main__":
    main()
