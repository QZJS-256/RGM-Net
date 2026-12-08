#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aggregate BRACS_MT ablation, parameter-sensitivity and full-model analysis.

Inputs are the files already exported by
training_testing_for_SefMIC_scMFC_1027.py.

Outputs:
  Results/Ablation/BRACS_MT/Analysis/
    ablation_seed_metrics.csv
    ablation_mean_std.csv
    parameter_sensitivity.csv
    full_imc_cluster_summary.csv
    full_hard_soft_alignment.csv
    full_pdp_top_features.csv
    figures/*.png
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
)


ABLATIONS = [
    "A0_Baseline",
    "A1_SefMIC",
    "A2_SefMIC_scMFC",
    "A3_IMC_Mean",
    "A4_IMC_GRU",
    "A5_IMC_Loss",
    "A6_Full",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--root",
        type=str,
        default="./Results/Ablation/BRACS_MT",
    )
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[1, 7, 42],
    )
    return p.parse_args()


def read_metrics(exp_dir, seed):
    base = exp_dir / f"seed_{seed}" / "metrics"
    summary_path = base / "summary.csv"
    class_path = base / "classification_metrics.csv"

    if not summary_path.exists():
        return None

    summary = pd.read_csv(summary_path)
    if summary.empty:
        return None

    row = summary.iloc[0]
    auc = np.nan
    if "auc" in summary.columns:
        auc = float(row["auc"])
    elif "auc_ovr_macro" in summary.columns:
        auc = float(row["auc_ovr_macro"])

    precision = recall = f1 = np.nan
    if class_path.exists():
        cm = pd.read_csv(class_path)
        if not cm.empty:
            if "precision" in cm:
                precision = float(cm["precision"].mean())
            if "recall" in cm:
                recall = float(cm["recall"].mean())
            if "f1" in cm:
                f1 = float(cm["f1"].mean())

    return {
        "seed": seed,
        "acc": float(row["accuracy"]),
        "auc": auc,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }


def collect_ablation(root, seeds, out_dir):
    rows = []
    for exp in ABLATIONS:
        exp_dir = root / exp
        for seed in seeds:
            metrics = read_metrics(exp_dir, seed)
            if metrics is None:
                continue
            metrics["experiment"] = exp
            rows.append(metrics)

    df = pd.DataFrame(rows)
    if df.empty:
        print("No ablation metrics found.")
        return df

    cols = [
        "acc",
        "auc",
        "precision_macro",
        "recall_macro",
        "f1_macro",
    ]

    ordered = [
        "experiment",
        "seed",
        *cols,
    ]
    df = df[ordered]
    df.to_csv(
        out_dir / "ablation_seed_metrics.csv",
        index=False,
    )

    summary_rows = []
    for exp in ABLATIONS:
        sub = df[df["experiment"] == exp]
        if sub.empty:
            continue
        row = {"experiment": exp, "n_seeds": len(sub)}
        for c in cols:
            row[f"{c}_mean"] = float(sub[c].mean())
            row[f"{c}_std"] = float(sub[c].std(ddof=1)) if len(sub) > 1 else 0.0
            row[f"{c}_mean_std"] = (
                f"{row[f'{c}_mean']:.4f} ± {row[f'{c}_std']:.4f}"
            )
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        out_dir / "ablation_mean_std.csv",
        index=False,
    )

    # One figure per metric; English text labels.
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    for metric, title, ylabel in [
        ("acc_mean", "BRACS_MT Ablation: Accuracy", "Accuracy"),
        ("auc_mean", "BRACS_MT Ablation: AUC", "AUC"),
        ("f1_macro_mean", "BRACS_MT Ablation: Macro F1", "Macro F1"),
    ]:
        if metric not in summary:
            continue
        fig = plt.figure(figsize=(9, 5))
        x = np.arange(len(summary))
        vals = summary[metric].to_numpy()
        std_col = metric.replace("_mean", "_std")
        errs = (
            summary[std_col].to_numpy()
            if std_col in summary
            else None
        )
        plt.bar(x, vals, yerr=errs, capsize=4)
        plt.xticks(
            x,
            summary["experiment"],
            rotation=30,
            ha="right",
        )
        plt.ylabel(ylabel)
        plt.title(title)
        plt.tight_layout()
        fig.savefig(
            fig_dir / f"ablation_{metric}.png",
            dpi=300,
        )
        plt.close(fig)

    return df


def collect_sensitivity(root, seeds, out_dir):
    sens_root = root / "Sensitivity"
    rows = []

    if not sens_root.exists():
        print("No Sensitivity directory found.")
        return pd.DataFrame()

    for param_dir in sorted(sens_root.iterdir()):
        if not param_dir.is_dir():
            continue
        parameter = param_dir.name

        for setting_dir in sorted(param_dir.iterdir()):
            if not setting_dir.is_dir():
                continue
            setting = setting_dir.name

            for seed in seeds:
                metrics = read_metrics(setting_dir, seed)
                if metrics is None:
                    continue
                metrics["parameter"] = parameter
                metrics["setting"] = setting
                rows.append(metrics)

    df = pd.DataFrame(rows)
    if df.empty:
        print("No parameter sensitivity metrics found.")
        return df

    df.to_csv(
        out_dir / "parameter_sensitivity_seed_metrics.csv",
        index=False,
    )

    grouped = (
        df.groupby(["parameter", "setting"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            acc_mean=("acc", "mean"),
            acc_std=("acc", "std"),
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            f1_mean=("f1_macro", "mean"),
            f1_std=("f1_macro", "std"),
        )
    )
    grouped[["acc_std", "auc_std", "f1_std"]] = (
        grouped[["acc_std", "auc_std", "f1_std"]].fillna(0.0)
    )
    grouped.to_csv(
        out_dir / "parameter_sensitivity.csv",
        index=False,
    )

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    for parameter in grouped["parameter"].unique():
        sub = grouped[grouped["parameter"] == parameter].copy()
        for metric, ylabel in [
            ("acc_mean", "Accuracy"),
            ("auc_mean", "AUC"),
        ]:
            fig = plt.figure(figsize=(7, 5))
            x = np.arange(len(sub))
            plt.plot(x, sub[metric].to_numpy(), marker="o")
            plt.xticks(x, sub["setting"], rotation=25, ha="right")
            plt.xlabel("Setting")
            plt.ylabel(ylabel)
            plt.title(f"{parameter}: {ylabel}")
            plt.tight_layout()
            fig.savefig(
                fig_dir / f"sensitivity_{parameter}_{metric}.png",
                dpi=300,
            )
            plt.close(fig)

    return grouped


def full_model_analysis(root, seeds, out_dir):
    full_root = root / "A6_Full"

    imc_rows = []
    align_rows = []
    pdp_frames = []

    for seed in seeds:
        seed_dir = full_root / f"seed_{seed}"

        pred_path = (
            seed_dir / "predictions" / "predictions.csv"
        )
        if pred_path.exists():
            pred = pd.read_csv(pred_path)
            if not pred.empty:
                weights = [
                    "cluster_0_weight",
                    "cluster_1_weight",
                    "cluster_2_weight",
                ]
                row = {"seed": seed}
                for c in range(3):
                    col = weights[c]
                    if col in pred:
                        row[f"cluster_{c}_weight_mean"] = float(pred[col].mean())
                        row[f"cluster_{c}_weight_std"] = float(pred[col].std(ddof=1))
                    sel_col = "selected_cluster_id"
                    if sel_col in pred:
                        row[f"cluster_{c}_selected_freq"] = float(
                            (pred[sel_col] == c).mean()
                        )
                imc_rows.append(row)

        inst_path = (
            seed_dir / "spatial" / "wsi_instance_results.csv"
        )
        if inst_path.exists():
            inst = pd.read_csv(inst_path)
            needed = {"hard_cluster_id", "soft_cluster_id"}
            if needed.issubset(inst.columns):
                valid = inst[
                    (inst["hard_cluster_id"] >= 0)
                    & (inst["soft_cluster_id"] >= 0)
                ]
                if not valid.empty:
                    hard = valid["hard_cluster_id"].astype(int).to_numpy()
                    soft = valid["soft_cluster_id"].astype(int).to_numpy()
                    align_rows.append({
                        "seed": seed,
                        "num_instances": len(valid),
                        "raw_id_agreement": float(np.mean(hard == soft)),
                        "NMI": float(
                            normalized_mutual_info_score(hard, soft)
                        ),
                        "ARI": float(
                            adjusted_rand_score(hard, soft)
                        ),
                    })

        pdp_path = (
            seed_dir / "explanations" / "pdp_topk.csv"
        )
        if pdp_path.exists():
            pdp = pd.read_csv(pdp_path)
            if not pdp.empty:
                pdp["seed"] = seed
                pdp_frames.append(pdp)

    if imc_rows:
        imc = pd.DataFrame(imc_rows)
        imc.to_csv(
            out_dir / "full_imc_cluster_summary.csv",
            index=False,
        )

        fig = plt.figure(figsize=(7, 5))
        means = [
            imc.get(f"cluster_{c}_weight_mean", pd.Series(dtype=float)).mean()
            for c in range(3)
        ]
        plt.bar(["Cluster 0", "Cluster 1", "Cluster 2"], means)
        plt.ylabel("Mean IMC weight")
        plt.title("Full Model: IMC Cluster Importance")
        plt.tight_layout()
        fig.savefig(
            out_dir / "figures" / "full_imc_cluster_weights.png",
            dpi=300,
        )
        plt.close(fig)

    if align_rows:
        align = pd.DataFrame(align_rows)
        align.to_csv(
            out_dir / "full_hard_soft_alignment.csv",
            index=False,
        )

    if pdp_frames:
        pdp_all = pd.concat(pdp_frames, ignore_index=True)
        top = (
            pdp_all.groupby("feature_id", as_index=False)
            .agg(
                mean_pdp_score=("pdp_score", "mean"),
                occurrence=("feature_id", "size"),
                mean_feature_variance=("feature_variance", "mean"),
            )
            .sort_values(
                ["mean_pdp_score", "occurrence"],
                ascending=[False, False],
            )
            .head(20)
        )
        top.to_csv(
            out_dir / "full_pdp_top_features.csv",
            index=False,
        )

        fig = plt.figure(figsize=(10, 5))
        x = np.arange(len(top))
        plt.bar(x, top["mean_pdp_score"].to_numpy())
        plt.xticks(
            x,
            top["feature_id"].astype(str),
            rotation=90,
        )
        plt.xlabel("Feature ID")
        plt.ylabel("Mean PDP score")
        plt.title("Full Model: Top PDP Features")
        plt.tight_layout()
        fig.savefig(
            out_dir / "figures" / "full_pdp_top_features.png",
            dpi=300,
        )
        plt.close(fig)


def main():
    args = parse_args()
    root = Path(args.root)
    out_dir = root / "Analysis"
    (out_dir / "figures").mkdir(
        parents=True,
        exist_ok=True,
    )

    collect_ablation(root, args.seeds, out_dir)
    collect_sensitivity(root, args.seeds, out_dir)
    full_model_analysis(root, args.seeds, out_dir)

    print("=" * 72)
    print("BRACS_MT analysis complete.")
    print("Output:", out_dir)
    print("=" * 72)


if __name__ == "__main__":
    main()
