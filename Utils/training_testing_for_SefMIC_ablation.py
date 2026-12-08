"""
Training, validation, testing, structured logging, and metric export for the
CPGNet ablation experiments.

Place this file at:
    <PROJECT_ROOT>/Utils/training_testing_for_SefMIC_ablation.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from torch import nn

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - optional dependency
    SummaryWriter = None


METRIC_COLUMNS = [
    "loss",
    "classification_loss",
    "distance_loss",
    "entropy_loss",
    "auc",
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
    "macro_precision",
    "weighted_precision",
    "macro_recall",
    "weighted_recall",
    "sensitivity",
    "specificity",
    "brier",
    "ece",
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]

    # 将TorchVersion等字符串子类转换为普通Python字符串
    if isinstance(value, str):
        return str(value)

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, float) and (
        math.isnan(value) or math.isinf(value)
    ):
        return None

    return value



def save_json(path: os.PathLike, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_json_safe(data), f, ensure_ascii=False, indent=2)


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def save_checkpoint(
    path: os.PathLike,
    mil_feature: nn.Module,
    mil_head: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    best_metric: float,
    config: dict,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "feature_state_dict": unwrap_model(mil_feature).state_dict(),
        "head_state_dict": unwrap_model(mil_head).state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "config": _json_safe(config),
    }
    torch.save(state, path)


def load_checkpoint(
    path: os.PathLike,
    mil_feature: nn.Module,
    mil_head: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Optional[torch.device] = None,
) -> dict:
    checkpoint = torch.load(path, map_location=device or "cpu",weights_only=False)
    unwrap_model(mil_feature).load_state_dict(checkpoint["feature_state_dict"], strict=True)
    unwrap_model(mil_head).load_state_dict(checkpoint["head_state_dict"], strict=True)
    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


def _to_scalar(x, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(x):
        return x.mean()
    return torch.tensor(float(x), device=device)


def forward_head(
    mil_head: nn.Module,
    feats: torch.Tensor,
    epoch_idx: int = 0,
    return_vis: bool = False,
):
    """Compatibility wrapper for 3-, 4-, and 5-item head outputs."""
    attempts = [
        ((feats, epoch_idx), {"return_vis": return_vis}),
        ((feats,), {"return_vis": return_vis}),
        ((feats, epoch_idx), {}),
        ((feats,), {}),
    ]
    output = None
    last_error = None
    for args, kwargs in attempts:
        try:
            output = mil_head(*args, **kwargs)
            break
        except TypeError as exc:
            last_error = exc
    if output is None:
        raise last_error

    visual_info = None
    if isinstance(output, tuple):
        if len(output) == 5:
            pred, min_dis, non_min_dis, entropy_reg, visual_info = output
        elif len(output) == 4:
            pred, min_dis, non_min_dis, entropy_reg = output
        elif len(output) == 3:
            pred, min_dis, non_min_dis = output
            entropy_reg = torch.zeros((), device=pred.device)
        else:
            raise RuntimeError(f"Unexpected head output length: {len(output)}")
    else:
        pred = output
        min_dis = torch.zeros((), device=pred.device)
        non_min_dis = torch.zeros((), device=pred.device)
        entropy_reg = torch.zeros((), device=pred.device)

    return (
        pred,
        _to_scalar(min_dis, pred.device),
        _to_scalar(non_min_dis, pred.device),
        _to_scalar(entropy_reg, pred.device),
        visual_info,
    )


def _bags_from_batch(img_data_list) -> List[torch.Tensor]:
    if torch.is_tensor(img_data_list):
        if img_data_list.dim() == 5:
            return [img_data_list[i] for i in range(img_data_list.shape[0])]
        if img_data_list.dim() == 4:
            return [img_data_list]
        raise ValueError(f"Unexpected image batch shape: {tuple(img_data_list.shape)}")
    if isinstance(img_data_list, (list, tuple)):
        return list(img_data_list)
    raise TypeError(f"Unsupported bag container: {type(img_data_list)!r}")


def extract_instance_features(
    mil_feature: nn.Module,
    img_data: torch.Tensor,
    epoch_idx: int,
    input_len: int,
    device: torch.device,
    feat_dim: int = 768,
) -> torch.Tensor:
    """Extract [N,D] features in chunks to control GPU memory."""
    img_data = img_data.to(device, non_blocking=True)
    parts: List[torch.Tensor] = []
    for start in range(0, img_data.shape[0], input_len):
        part = img_data[start : start + input_len]
        if part.shape[0] == 0:
            continue
        part_feat = mil_feature(part, epoch_idx)
        if part_feat.dim() != 2:
            part_feat = part_feat.reshape(part_feat.shape[0], -1)
        parts.append(part_feat)
    if not parts:
        return torch.empty((0, feat_dim), device=device)
    return torch.cat(parts, dim=0)


def expected_calibration_error(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> float:
    confidence = probs.max(axis=1)
    prediction = probs.argmax(axis=1)
    correct = (prediction == y_true).astype(np.float64)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for idx in range(n_bins):
        lower, upper = edges[idx], edges[idx + 1]
        if idx == 0:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence > lower) & (confidence <= upper)
        if np.any(mask):
            ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    total_loss: float,
    classification_loss: float,
    distance_loss: float,
    entropy_loss: float,
    num_class: int,
) -> Dict[str, float]:
    logits = np.asarray(logits, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    logits_shift = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits_shift)
    probs = exp_logits / np.clip(exp_logits.sum(axis=1, keepdims=True), 1e-12, None)
    y_pred = probs.argmax(axis=1)

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    auc = float("nan")
    try:
        if num_class == 2:
            if np.unique(y_true).size == 2:
                auc = float(roc_auc_score(y_true, probs[:, 1]))
        else:
            one_hot = np.eye(num_class, dtype=np.float64)[y_true]
            auc = float(
                roc_auc_score(one_hot, probs, average="macro", multi_class="ovr")
            )
    except ValueError:
        auc = float("nan")

    one_hot = np.eye(num_class, dtype=np.float64)[y_true]
    if num_class == 2:
        brier = float(np.mean((probs[:, 1] - y_true.astype(np.float64)) ** 2))
    else:
        brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    sensitivity = float("nan")
    specificity = float("nan")
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_class)))
    if num_class == 2 and cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")

    return {
        "loss": float(total_loss),
        "classification_loss": float(classification_loss),
        "distance_loss": float(distance_loss),
        "entropy_loss": float(entropy_loss),
        "auc": auc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "macro_precision": float(macro_p),
        "weighted_precision": float(weighted_p),
        "macro_recall": float(macro_r),
        "weighted_recall": float(weighted_r),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "brier": brier,
        "ece": expected_calibration_error(y_true, probs),
    }


def _loss_terms(
    logits: torch.Tensor,
    labels: torch.Tensor,
    min_dis: torch.Tensor,
    non_min_dis: torch.Tensor,
    entropy_reg: torch.Tensor,
    loss_fn: nn.Module,
    distance_loss_weight: float,
    entropy_weight: float,
):
    loss_cls = loss_fn(logits, labels)
    raw_distance_loss = min_dis - non_min_dis
    weighted_distance_loss = distance_loss_weight * raw_distance_loss
    weighted_entropy_loss = entropy_weight * entropy_reg
    total_loss = loss_cls + weighted_distance_loss + weighted_entropy_loss
    return total_loss, loss_cls, weighted_distance_loss, weighted_entropy_loss


def _forward_batch(
    mil_feature: nn.Module,
    mil_head: nn.Module,
    img_data_list,
    labels: torch.Tensor,
    epoch_idx: int,
    input_len: int,
    device: torch.device,
):
    bags = _bags_from_batch(img_data_list)
    labels = labels.reshape(-1).to(device, non_blocking=True).long()
    if len(bags) != labels.shape[0]:
        if labels.shape[0] == 1 and len(bags) == 1:
            pass
        else:
            raise RuntimeError(
                f"Number of bags ({len(bags)}) and labels ({labels.shape[0]}) differ."
            )

    logits_list: List[torch.Tensor] = []
    kept_labels: List[torch.Tensor] = []
    min_dis_list: List[torch.Tensor] = []
    non_min_dis_list: List[torch.Tensor] = []
    entropy_list: List[torch.Tensor] = []

    for bag_idx, img_data in enumerate(bags):
        feats = extract_instance_features(
            mil_feature=mil_feature,
            img_data=img_data,
            epoch_idx=epoch_idx,
            input_len=input_len,
            device=device,
        )
        if feats.shape[0] == 0:
            continue
        bag_logit, min_dis, non_min_dis, entropy_reg, _ = forward_head(
            mil_head, feats, epoch_idx=epoch_idx, return_vis=False
        )
        logits_list.append(bag_logit)
        kept_labels.append(labels[bag_idx : bag_idx + 1])
        min_dis_list.append(min_dis)
        non_min_dis_list.append(non_min_dis)
        entropy_list.append(entropy_reg)

    if not logits_list:
        return None

    logits = torch.cat(logits_list, dim=0)
    kept_labels_tensor = torch.cat(kept_labels, dim=0)
    min_dis = torch.stack(min_dis_list).mean()
    non_min_dis = torch.stack(non_min_dis_list).mean()
    entropy_reg = torch.stack(entropy_list).mean()
    return logits, kept_labels_tensor, min_dis, non_min_dis, entropy_reg


def evaluate_loader(
    mil_feature: nn.Module,
    mil_head: nn.Module,
    data_loader,
    split_name: str,
    epoch_idx: int,
    input_len: int,
    num_class: int,
    device: torch.device,
    distance_loss_weight: float,
    entropy_weight: float,
    output_dir: Optional[os.PathLike] = None,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    mil_feature.eval()
    mil_head.eval()
    loss_fn = nn.CrossEntropyLoss()

    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    total_loss_values: List[float] = []
    cls_loss_values: List[float] = []
    distance_loss_values: List[float] = []
    entropy_loss_values: List[float] = []

    with torch.no_grad():
        for img_data_list, labels in data_loader:
            result = _forward_batch(
                mil_feature,
                mil_head,
                img_data_list,
                labels,
                epoch_idx,
                input_len,
                device,
            )
            if result is None:
                continue
            logits, labels_gpu, min_dis, non_min_dis, entropy_reg = result
            total_loss, cls_loss, distance_loss, entropy_loss = _loss_terms(
                logits,
                labels_gpu,
                min_dis,
                non_min_dis,
                entropy_reg,
                loss_fn,
                distance_loss_weight,
                entropy_weight,
            )
            all_logits.append(logits.detach().cpu().numpy())
            all_labels.append(labels_gpu.detach().cpu().numpy())
            total_loss_values.append(float(total_loss.detach().cpu()))
            cls_loss_values.append(float(cls_loss.detach().cpu()))
            distance_loss_values.append(float(distance_loss.detach().cpu()))
            entropy_loss_values.append(float(entropy_loss.detach().cpu()))

    if not all_logits:
        raise RuntimeError(f"No valid bags were produced for split {split_name!r}.")

    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0).astype(np.int64)
    metrics = compute_classification_metrics(
        labels_np,
        logits_np,
        total_loss=float(np.mean(total_loss_values)),
        classification_loss=float(np.mean(cls_loss_values)),
        distance_loss=float(np.mean(distance_loss_values)),
        entropy_loss=float(np.mean(entropy_loss_values)),
        num_class=num_class,
    )

    shifted = logits_np - logits_np.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    pred = probs.argmax(axis=1)
    prediction_data = {
        "sample_index": np.arange(labels_np.shape[0]),
        "true_label": labels_np,
        "pred_label": pred,
        "confidence": probs.max(axis=1),
    }
    for class_idx in range(num_class):
        prediction_data[f"prob_class_{class_idx}"] = probs[:, class_idx]
        prediction_data[f"logit_class_{class_idx}"] = logits_np[:, class_idx]
    prediction_df = pd.DataFrame(prediction_data)

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        save_json(output_dir / f"metrics_{split_name}.json", metrics)
        prediction_df.to_csv(output_dir / f"predictions_{split_name}.csv", index=False)
        report = classification_report(
            labels_np,
            pred,
            labels=list(range(num_class)),
            output_dict=True,
            zero_division=0,
        )
        save_json(output_dir / f"classification_report_{split_name}.json", report)
        pd.DataFrame(
            confusion_matrix(labels_np, pred, labels=list(range(num_class)))
        ).to_csv(output_dir / f"confusion_matrix_{split_name}.csv", index=False)

        if num_class == 2 and np.unique(labels_np).size == 2:
            fpr, tpr, thresholds = roc_curve(labels_np, probs[:, 1])
            pd.DataFrame(
                {"fpr": fpr, "tpr": tpr, "threshold": thresholds}
            ).to_csv(output_dir / f"roc_{split_name}.csv", index=False)

    return metrics, prediction_df


def _metric_is_better(metric_name: str, current: float, best: float) -> bool:
    if current is None or (isinstance(current, float) and math.isnan(current)):
        return False
    if metric_name in {"loss", "brier", "ece"}:
        return current < best
    return current > best


def _initial_best(metric_name: str) -> float:
    return float("inf") if metric_name in {"loss", "brier", "ece"} else -float("inf")


def _set_epoch_lr(optimizer: torch.optim.Optimizer, epoch_idx: int) -> float:
    if epoch_idx < 80:
        lr = 1e-4
    elif epoch_idx < 90:
        lr = 1e-5
    else:
        lr = 1e-6
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def train_and_test(
    mil_feature: nn.Module,
    mil_head: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    run_dir: os.PathLike,
    config: dict,
    device: torch.device,
    epochs: int = 100,
    input_len: int = 500,
    num_class: int = 2,
    distance_loss_weight: float = 1.0,
    entropy_weight: float = 0.01,
    weight_decay: float = 0.01,
    checkpoint_metric: str = "auc",
    early_stopping_patience: int = 0,
) -> dict:
    run_dir = Path(run_dir)
    checkpoint_dir = run_dir / "checkpoints"
    log_dir = run_dir / "logs"
    result_dir = run_dir / "results"
    tensorboard_dir = run_dir / "tensorboard"
    for directory in (checkpoint_dir, log_dir, result_dir, tensorboard_dir):
        directory.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(str(tensorboard_dir)) if SummaryWriter is not None else None
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        [
            {"params": mil_feature.parameters()},
            {"params": mil_head.parameters()},
        ],
        lr=1e-4,
        weight_decay=weight_decay,
    )

    best_metric = _initial_best(checkpoint_metric)
    best_epoch = 0
    stale_epochs = 0
    epoch_rows: List[dict] = []
    best_checkpoint_path = checkpoint_dir / "best_checkpoint.pt"

    for epoch_idx in range(epochs):
        epoch_start = time.time()
        lr = _set_epoch_lr(optimizer, epoch_idx)
        mil_feature.train()
        mil_head.train()

        train_logits: List[np.ndarray] = []
        train_labels: List[np.ndarray] = []
        total_values: List[float] = []
        cls_values: List[float] = []
        distance_values: List[float] = []
        entropy_values: List[float] = []

        for img_data_list, labels in train_loader:
            result = _forward_batch(
                mil_feature,
                mil_head,
                img_data_list,
                labels,
                epoch_idx,
                input_len,
                device,
            )
            if result is None:
                continue
            logits, labels_gpu, min_dis, non_min_dis, entropy_reg = result
            total_loss, cls_loss, distance_loss, entropy_loss = _loss_terms(
                logits,
                labels_gpu,
                min_dis,
                non_min_dis,
                entropy_reg,
                loss_fn,
                distance_loss_weight,
                entropy_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            train_logits.append(logits.detach().cpu().numpy())
            train_labels.append(labels_gpu.detach().cpu().numpy())
            total_values.append(float(total_loss.detach().cpu()))
            cls_values.append(float(cls_loss.detach().cpu()))
            distance_values.append(float(distance_loss.detach().cpu()))
            entropy_values.append(float(entropy_loss.detach().cpu()))

        if not train_logits:
            raise RuntimeError("No valid training bags were produced in this epoch.")

        train_metrics = compute_classification_metrics(
            np.concatenate(train_labels, axis=0),
            np.concatenate(train_logits, axis=0),
            total_loss=float(np.mean(total_values)),
            classification_loss=float(np.mean(cls_values)),
            distance_loss=float(np.mean(distance_values)),
            entropy_loss=float(np.mean(entropy_values)),
            num_class=num_class,
        )
        val_metrics, _ = evaluate_loader(
            mil_feature,
            mil_head,
            val_loader,
            split_name="val_epoch",
            epoch_idx=epoch_idx,
            input_len=input_len,
            num_class=num_class,
            device=device,
            distance_loss_weight=distance_loss_weight,
            entropy_weight=entropy_weight,
            output_dir=None,
        )

        current_metric = val_metrics.get(checkpoint_metric)
        improved = _metric_is_better(checkpoint_metric, current_metric, best_metric)
        if improved:
            best_metric = float(current_metric)
            best_epoch = epoch_idx + 1
            stale_epochs = 0
            save_checkpoint(
                best_checkpoint_path,
                mil_feature,
                mil_head,
                optimizer,
                epoch=best_epoch,
                best_metric=best_metric,
                config=config,
            )
            # Compatibility state dictionaries for the original main program.
            torch.save(
                unwrap_model(mil_feature).state_dict(),
                checkpoint_dir / "feature_best.pth",
            )
            torch.save(
                unwrap_model(mil_head).state_dict(),
                checkpoint_dir / "head_best.pth",
            )
        else:
            stale_epochs += 1

        row = {
            "epoch": epoch_idx + 1,
            "lr": lr,
            "seconds": time.time() - epoch_start,
            "best_epoch": best_epoch,
            "best_metric": best_metric,
        }
        row.update({f"train_{k}": v for k, v in train_metrics.items()})
        row.update({f"val_{k}": v for k, v in val_metrics.items()})
        epoch_rows.append(row)
        pd.DataFrame(epoch_rows).to_csv(log_dir / "epoch_metrics.csv", index=False)

        if writer is not None:
            writer.add_scalar("learning_rate", lr, epoch_idx + 1)
            for key, value in train_metrics.items():
                if value is not None and not math.isnan(value):
                    writer.add_scalar(f"train/{key}", value, epoch_idx + 1)
            for key, value in val_metrics.items():
                if value is not None and not math.isnan(value):
                    writer.add_scalar(f"val/{key}", value, epoch_idx + 1)

        print(
            f"Epoch {epoch_idx + 1:03d}/{epochs:03d} | "
            f"lr={lr:.2e} | train_loss={train_metrics['loss']:.5f} | "
            f"val_loss={val_metrics['loss']:.5f} | val_auc={val_metrics['auc']:.5f} | "
            f"val_acc={val_metrics['accuracy']:.5f} | best_{checkpoint_metric}={best_metric:.5f}"
        )

        if early_stopping_patience > 0 and stale_epochs >= early_stopping_patience:
            print(
                f"Early stopping at epoch {epoch_idx + 1}; "
                f"no {checkpoint_metric} improvement for {stale_epochs} epochs."
            )
            break

    if writer is not None:
        writer.close()

    if not best_checkpoint_path.exists():
        raise RuntimeError("Best checkpoint was not created.")
    load_checkpoint(best_checkpoint_path, mil_feature, mil_head, device=device)

    final_metrics = {}
    for split_name, loader in (
        ("train", train_loader),
        ("val", val_loader),
        ("test", test_loader),
    ):
        metrics, _ = evaluate_loader(
            mil_feature,
            mil_head,
            loader,
            split_name=split_name,
            epoch_idx=best_epoch - 1,
            input_len=input_len,
            num_class=num_class,
            device=device,
            distance_loss_weight=distance_loss_weight,
            entropy_weight=entropy_weight,
            output_dir=result_dir,
        )
        final_metrics[split_name] = metrics

    summary = {
        "dataset": config.get("dataset_name"),
        "variant": config.get("variant"),
        "seed": config.get("seed"),
        "best_epoch": best_epoch,
        "checkpoint_metric": checkpoint_metric,
        "best_metric": best_metric,
        "train": final_metrics["train"],
        "val": final_metrics["val"],
        "test": final_metrics["test"],
        "best_checkpoint": str(best_checkpoint_path),
    }
    save_json(run_dir / "summary.json", summary)
    pd.DataFrame(
        [
            {
                "dataset": summary["dataset"],
                "variant": summary["variant"],
                "seed": summary["seed"],
                "best_epoch": best_epoch,
                **{f"test_{k}": v for k, v in final_metrics["test"].items()},
            }
        ]
    ).to_csv(run_dir / "summary_row.csv", index=False)
    return summary


def test_only(
    mil_feature: nn.Module,
    mil_head: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    checkpoint_path: os.PathLike,
    run_dir: os.PathLike,
    config: dict,
    device: torch.device,
    input_len: int,
    num_class: int,
    distance_loss_weight: float,
    entropy_weight: float,
) -> dict:
    run_dir = Path(run_dir)
    result_dir = run_dir / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = load_checkpoint(
        checkpoint_path, mil_feature, mil_head, optimizer=None, device=device
    )
    metrics_by_split = {}
    for split_name, loader in (
        ("train", train_loader),
        ("val", val_loader),
        ("test", test_loader),
    ):
        metrics, _ = evaluate_loader(
            mil_feature,
            mil_head,
            loader,
            split_name=split_name,
            epoch_idx=max(int(checkpoint.get("epoch", 1)) - 1, 0),
            input_len=input_len,
            num_class=num_class,
            device=device,
            distance_loss_weight=distance_loss_weight,
            entropy_weight=entropy_weight,
            output_dir=result_dir,
        )
        metrics_by_split[split_name] = metrics

    summary = {
        "dataset": config.get("dataset_name"),
        "variant": config.get("variant"),
        "seed": config.get("seed"),
        "best_epoch": checkpoint.get("epoch"),
        "checkpoint_metric": config.get("checkpoint_metric"),
        "best_metric": checkpoint.get("best_metric"),
        "train": metrics_by_split["train"],
        "val": metrics_by_split["val"],
        "test": metrics_by_split["test"],
        "best_checkpoint": str(checkpoint_path),
    }
    save_json(run_dir / "summary.json", summary)
    return summary
