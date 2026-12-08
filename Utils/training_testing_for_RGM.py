"""Universal training and evaluation for 2–5 class SefMIC + LEG."""

from __future__ import annotations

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
from torch import nn, optim


def setup_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def vit_lr_schedule(epoch: int) -> float:
    if epoch < 80:
        return 1e-4
    if epoch < 90:
        return 1e-5
    return 1e-6


def _unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def _model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _validate_class_config(
    num_class: int,
    class_names: Optional[Sequence[str]],
    positive_class_index: int,
    decision_threshold: float,
) -> List[str]:
    if num_class not in (2, 3, 4, 5):
        raise ValueError("num_class must be one of 2, 3, 4, or 5.")
    if class_names is None:
        names = [f"class_{index}" for index in range(num_class)]
    else:
        names = list(class_names)
        if len(names) != num_class:
            raise ValueError(
                f"class_names has {len(names)} entries but num_class={num_class}."
            )
    if num_class == 2:
        if positive_class_index not in (0, 1):
            raise ValueError(
                "positive_class_index must be 0 or 1 for binary evaluation."
            )
        if not 0.0 < decision_threshold < 1.0:
            raise ValueError(
                "decision_threshold must be strictly between 0 and 1."
            )
    return names


def _iter_bags(batch_bags) -> List[torch.Tensor]:
    if torch.is_tensor(batch_bags):
        if batch_bags.ndim == 5:
            return [
                batch_bags[index] for index in range(batch_bags.shape[0])
            ]
        if batch_bags.ndim == 4:
            return [batch_bags]
        raise ValueError(
            "Image batch must be [B,N,C,H,W] or [N,C,H,W], "
            f"got {tuple(batch_bags.shape)}."
        )
    bags = list(batch_bags)
    if not bags:
        raise ValueError("Received an empty batch of bags.")
    return bags


def _extract_bag_features(
    mil_feature: nn.Module,
    bag: torch.Tensor,
    epoch_index: int,
    input_len: int,
    device: torch.device,
) -> torch.Tensor:
    if bag.ndim != 4:
        raise ValueError(
            f"Each bag must be [N,C,H,W], got {tuple(bag.shape)}."
        )
    if bag.shape[0] == 0:
        raise ValueError("A bag cannot be empty.")
    if input_len <= 0:
        raise ValueError("input_len must be positive.")

    feature_chunks = []
    for chunk in torch.split(bag, input_len, dim=0):
        feature_chunks.append(
            mil_feature(
                chunk.to(device, non_blocking=True),
                epoch_index,
            )
        )
    return torch.cat(feature_chunks, dim=0)


def _forward_bag_batch(
    mil_feature: nn.Module,
    mil_head: nn.Module,
    image_bags,
    epoch_index: int,
    input_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits_list = []
    min_dis_list = []
    non_min_dis_list = []

    for bag in _iter_bags(image_bags):
        features = _extract_bag_features(
            mil_feature,
            bag,
            epoch_index=epoch_index,
            input_len=input_len,
            device=device,
        )
        logits, min_dis, non_min_dis = mil_head(features)
        logits_list.append(logits)
        min_dis_list.append(min_dis.reshape(()))
        non_min_dis_list.append(non_min_dis.reshape(()))

    return (
        torch.cat(logits_list, dim=0),
        torch.stack(min_dis_list).mean(),
        torch.stack(non_min_dis_list).mean(),
    )


def _predict_from_probabilities(
    probabilities: torch.Tensor,
    num_class: int,
    positive_class_index: int,
    decision_threshold: float,
    proba_mode: bool,
    proba_value: float,
    unknown_class_index: int,
) -> torch.Tensor:
    if num_class == 2:
        negative_class_index = 1 - positive_class_index
        predictions = torch.full(
            (probabilities.shape[0],),
            fill_value=negative_class_index,
            dtype=torch.long,
            device=probabilities.device,
        )
        predictions[
            probabilities[:, positive_class_index] >= decision_threshold
        ] = positive_class_index
    else:
        predictions = probabilities.argmax(dim=1)

    if proba_mode:
        confidence = probabilities.max(dim=1).values
        if unknown_class_index == -1:
            return predictions
        if not 0 <= unknown_class_index < num_class:
            raise ValueError(
                "unknown_class_index must be -1 or a valid known-class index."
            )
        predictions = predictions.clone()
        predictions[confidence < proba_value] = unknown_class_index

    return predictions


def _build_classification_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    num_class: int,
    class_names: Sequence[str],
    positive_class_index: int,
) -> Tuple[Dict[str, object], List[pd.DataFrame]]:
    label_ids = list(range(num_class))
    precision_macro, recall_macro, f1_macro, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            labels=label_ids,
            average="macro",
            zero_division=0,
        )
    )
    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            labels=label_ids,
            average="weighted",
            zero_division=0,
        )
    )

    unique_labels, counts = np.unique(labels, return_counts=True)
    distribution = {
        str(int(label)): int(count)
        for label, count in zip(unique_labels, counts)
    }
    metrics: Dict[str, object] = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "macro_precision": float(precision_macro),
        "macro_recall": float(recall_macro),
        "macro_f1": float(f1_macro),
        "weighted_precision": float(precision_weighted),
        "weighted_recall": float(recall_weighted),
        "weighted_f1": float(f1_weighted),
        "confusion_matrix": confusion_matrix(
            labels,
            predictions,
            labels=label_ids,
        ).tolist(),
        "label_distribution": distribution,
        "classification_report": classification_report(
            labels,
            predictions,
            labels=label_ids,
            target_names=list(class_names),
            digits=4,
            zero_division=0,
        ),
    }

    roc_frames: List[pd.DataFrame] = []
    per_class_auc: Dict[str, float] = {}
    valid_auc_values = []
    valid_auc_weights = []

    for class_index in range(num_class):
        binary_true = (labels == class_index).astype(np.int64)
        if np.unique(binary_true).size < 2:
            per_class_auc[str(class_index)] = float("nan")
            continue
        scores = probabilities[:, class_index]
        auc_value = float(roc_auc_score(binary_true, scores))
        per_class_auc[str(class_index)] = auc_value
        valid_auc_values.append(auc_value)
        valid_auc_weights.append(int(binary_true.sum()))

        fpr, tpr, thresholds = roc_curve(
            binary_true,
            scores,
            pos_label=1,
        )
        roc_frames.append(
            pd.DataFrame(
                {
                    "class_index": class_index,
                    "class_name": class_names[class_index],
                    "fpr": fpr,
                    "tpr": tpr,
                    "threshold": thresholds,
                }
            )
        )

    metrics["per_class_auc_ovr"] = per_class_auc
    if valid_auc_values:
        metrics["auc_macro_ovr"] = float(np.mean(valid_auc_values))
        metrics["auc_weighted_ovr"] = float(
            np.average(valid_auc_values, weights=valid_auc_weights)
        )
    else:
        metrics["auc_macro_ovr"] = float("nan")
        metrics["auc_weighted_ovr"] = float("nan")

    one_hot = np.eye(num_class, dtype=np.float32)[labels]
    if np.unique(one_hot.reshape(-1)).size == 2:
        metrics["auc_micro_ovr"] = float(
            roc_auc_score(
                one_hot.reshape(-1),
                probabilities.reshape(-1),
            )
        )
    else:
        metrics["auc_micro_ovr"] = float("nan")

    if num_class == 2:
        positive_true = (
            labels == positive_class_index
        ).astype(np.int64)
        if np.unique(positive_true).size == 2:
            metrics["auc"] = float(
                roc_auc_score(
                    positive_true,
                    probabilities[:, positive_class_index],
                )
            )
        else:
            metrics["auc"] = float("nan")
        metrics["positive_class_index"] = int(positive_class_index)

    return metrics, roc_frames



def _unpack_batch(batch):
    """Accept (bags, labels) or (bags, labels, sample_names)."""
    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise ValueError("Each loader batch must contain bags and labels.")
    names = batch[2] if len(batch) >= 3 else None
    return batch[0], batch[1], names


def _evaluate_loader(
    mil_feature: nn.Module,
    mil_head: nn.Module,
    loader,
    loss_fn: nn.Module,
    input_len: int,
    num_class: int,
    class_names: Sequence[str],
    positive_class_index: int,
    decision_threshold: float,
    proba_mode: bool,
    proba_value: float,
    unknown_class_index: int,
) -> Dict[str, object]:
    if loader is None:
        return {
            "loss": float("nan"),
            "labels": np.empty((0,), dtype=np.int64),
            "logits": np.empty((0, num_class), dtype=np.float32),
            "probabilities": np.empty(
                (0, num_class), dtype=np.float32
            ),
            "predictions": np.empty((0,), dtype=np.int64),
            "sample_names": [],
            "roc_frames": [],
        }

    device = _model_device(mil_feature)
    mil_feature.eval()
    mil_head.eval()

    losses = []
    labels_all = []
    logits_all = []
    predictions_all = []
    sample_names_all = []
    sample_index = 0

    with torch.no_grad():
        for batch in loader:
            image_bags, labels, names = _unpack_batch(batch)
            labels = labels.to(
                device,
                non_blocking=True,
            ).long().reshape(-1)
            logits, _, _ = _forward_bag_batch(
                mil_feature,
                mil_head,
                image_bags,
                epoch_index=0,
                input_len=input_len,
                device=device,
            )
            if logits.shape != (labels.shape[0], num_class):
                raise RuntimeError(
                    f"Expected logits shape {(labels.shape[0], num_class)}, "
                    f"got {tuple(logits.shape)}."
                )
            if torch.any(labels < 0) or torch.any(labels >= num_class):
                raise ValueError(
                    "Dataset labels are outside the configured class range."
                )

            losses.append(float(loss_fn(logits, labels).detach().cpu()))
            probabilities = torch.softmax(logits, dim=1)
            predictions = _predict_from_probabilities(
                probabilities,
                num_class=num_class,
                positive_class_index=positive_class_index,
                decision_threshold=decision_threshold,
                proba_mode=proba_mode,
                proba_value=proba_value,
                unknown_class_index=unknown_class_index,
            )

            labels_all.append(labels.detach().cpu().numpy())
            logits_all.append(logits.detach().cpu().numpy())
            predictions_all.append(predictions.detach().cpu().numpy())

            batch_names = _normalise_sample_names(
                names,
                count=labels.shape[0],
                start_index=sample_index,
            )
            sample_names_all.extend(batch_names)
            sample_index += labels.shape[0]

    labels_np = np.concatenate(labels_all, axis=0)
    logits_np = np.concatenate(logits_all, axis=0)
    predictions_np = np.concatenate(predictions_all, axis=0)
    probabilities_np = torch.softmax(
        torch.from_numpy(logits_np), dim=1
    ).numpy()

    metrics, roc_frames = _build_classification_metrics(
        labels_np,
        predictions_np,
        probabilities_np,
        num_class=num_class,
        class_names=class_names,
        positive_class_index=positive_class_index,
    )
    metrics.update(
        {
            "loss": float(np.mean(losses)),
            "labels": labels_np,
            "logits": logits_np,
            "probabilities": probabilities_np,
            "predictions": predictions_np,
            "sample_names": sample_names_all,
            "roc_frames": roc_frames,
        }
    )
    return metrics


def view_results_sefmic_parallel(
    mil_feature=None,
    mil_head=None,
    train_loader=None,
    data_parallel=False,
    loss_fn=None,
    proba_mode=False,
    gpu_device=None,
    proba_value=0.85,
    batch_size=4,
    bags_len=100,
    input_len=1000,
    num_class=2,
    unknown_class_index=-1,
    positive_class_index=1,
    decision_threshold=0.5,
    class_names=None,
):
    names = _validate_class_config(
        num_class,
        class_names,
        positive_class_index,
        decision_threshold,
    )
    result = _evaluate_loader(
        mil_feature,
        mil_head,
        train_loader,
        loss_fn or nn.CrossEntropyLoss(),
        input_len=input_len,
        num_class=num_class,
        class_names=names,
        positive_class_index=positive_class_index,
        decision_threshold=decision_threshold,
        proba_mode=proba_mode,
        proba_value=proba_value,
        unknown_class_index=unknown_class_index,
    )
    if result["labels"].size == 0:
        return (
            [],
            [],
            result["labels"],
            result["logits"],
            result["predictions"],
        )
    return (
        [float(result["accuracy"])],
        [float(result["loss"])],
        result["labels"],
        result["logits"],
        result["predictions"],
    )


def _json_safe(value):
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return None if not math.isfinite(value) else value
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _public_metrics(result: Dict[str, object]) -> Dict[str, object]:
    excluded = {
        "labels",
        "logits",
        "probabilities",
        "predictions",
        "sample_names",
        "roc_frames",
    }
    return {
        key: value
        for key, value in result.items()
        if key not in excluded
    }



def _normalise_sample_names(names, count: int, start_index: int) -> List[str]:
    if names is None:
        return [f"sample_{start_index + i:05d}" for i in range(count)]
    if isinstance(names, str):
        values = [names]
    elif torch.is_tensor(names):
        values = [str(value) for value in names.detach().cpu().tolist()]
    else:
        values = [str(value) for value in list(names)]
    if len(values) != count:
        return [f"sample_{start_index + i:05d}" for i in range(count)]
    return values


def _save_joblib(value, save_path) -> None:
    if not save_path:
        return
    import joblib

    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(value, path)
    print(f"Interpretability artifact saved to: {path}")


def _pca_project_feature_list(
    features_list: Sequence[np.ndarray],
    n_components: int,
) -> List[np.ndarray]:
    """Apply per-bag PCA and return exactly n_components columns."""
    from sklearn.decomposition import PCA

    projected = []
    for sample_index, feature_array in enumerate(features_list):
        feature_array = np.asarray(feature_array, dtype=np.float32)
        if feature_array.ndim != 2:
            raise ValueError(
                f"features_list[{sample_index}] must be 2-D, "
                f"got shape {feature_array.shape}."
            )

        available = min(
            n_components,
            feature_array.shape[0],
            feature_array.shape[1],
        )
        if available <= 0:
            projected.append(
                np.zeros(
                    (feature_array.shape[0], n_components),
                    dtype=np.float32,
                )
            )
            continue

        reduced = PCA(
            n_components=available,
            svd_solver="full",
        ).fit_transform(feature_array).astype(np.float32)

        if available < n_components:
            padding = np.zeros(
                (reduced.shape[0], n_components - available),
                dtype=np.float32,
            )
            reduced = np.concatenate([reduced, padding], axis=1)
        projected.append(reduced)

    return projected


def _export_interpretability_artifacts(
    mil_feature: nn.Module,
    mil_head: nn.Module,
    loader,
    input_len: int,
    features_save_path=None,
    features_1d_save_path=None,
    features_2d_save_path=None,
    features_3d_save_path=None,
    relations_save_path=None,
    labels_save_path=None,
    distances_save_path=None,
    layers_save_path=None,
    bias_save_path=None,
    sample_names_save_path=None,
    sample_index_save_path=None,
    artifact_manifest_save_path=None,
    class_names=None,
) -> Dict[str, object]:
    if loader is None:
        return {"sample_count": 0}

    device = _model_device(mil_feature)
    feature_module = mil_feature
    head_module = _unwrap_model(mil_head)
    if not hasattr(head_module, "interpretability_outputs"):
        raise AttributeError(
            "mil_head must implement interpretability_outputs(features)."
        )

    mil_feature.eval()
    mil_head.eval()
    features_list = []
    relations_list = []
    distances_list = []
    labels_list = []
    sample_names = []
    instance_counts = []
    sample_index = 0

    with torch.no_grad():
        for batch in loader:
            image_bags, labels, names = _unpack_batch(batch)
            bags = _iter_bags(image_bags)
            label_values = labels.reshape(-1).detach().cpu().tolist()
            if len(label_values) != len(bags):
                raise RuntimeError(
                    "The number of labels does not match the number of bags."
                )
            batch_names = _normalise_sample_names(
                names, len(bags), sample_index
            )

            for bag_index, bag in enumerate(bags):
                features = _extract_bag_features(
                    feature_module,
                    bag,
                    epoch_index=0,
                    input_len=input_len,
                    device=device,
                )
                details = head_module.interpretability_outputs(features)
                features_list.append(features.detach().cpu().numpy())
                relations_list.append(
                    details["relations"].detach().cpu().numpy()
                )
                distances_list.append(
                    details["distances"].detach().cpu().numpy()
                )
                labels_list.append(int(label_values[bag_index]))
                sample_names.append(batch_names[bag_index])
                instance_counts.append(int(features.shape[0]))
                sample_index += 1

    _save_joblib(features_list, features_save_path)
    if features_1d_save_path:
        _save_joblib(
            _pca_project_feature_list(features_list, 1),
            features_1d_save_path,
        )
    if features_2d_save_path:
        _save_joblib(
            _pca_project_feature_list(features_list, 2),
            features_2d_save_path,
        )
    if features_3d_save_path:
        _save_joblib(
            _pca_project_feature_list(features_list, 3),
            features_3d_save_path,
        )

    _save_joblib(relations_list, relations_save_path)
    _save_joblib(labels_list, labels_save_path)
    _save_joblib(distances_list, distances_save_path)
    _save_joblib(sample_names, sample_names_save_path)

    classifier = getattr(head_module, "head", None)
    if classifier is None or not hasattr(classifier, "weight"):
        raise AttributeError("mil_head.head must expose classifier weights.")
    if layers_save_path:
        layer_path = Path(layers_save_path)
        layer_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(
            layer_path,
            classifier.weight.detach().cpu().numpy().T,
        )
        print(f"Classifier weights saved to: {layer_path}")
    if bias_save_path:
        bias_path = Path(bias_save_path)
        bias_path.parent.mkdir(parents=True, exist_ok=True)
        if classifier.bias is None:
            bias = np.zeros(classifier.weight.shape[0], dtype=np.float32)
        else:
            bias = classifier.bias.detach().cpu().numpy()
        np.save(bias_path, bias)
        print(f"Classifier bias saved to: {bias_path}")

    if sample_index_save_path:
        sample_index_path = Path(sample_index_save_path)
        sample_index_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "sample_index": np.arange(len(sample_names), dtype=np.int64),
                "sample_name": sample_names,
                "label": labels_list,
                "instance_count": instance_counts,
            }
        ).to_csv(sample_index_path, index=False)
        print(f"Sample index saved to: {sample_index_path}")

    summary = {
        "sample_count": len(features_list),
        "feature_dimension": (
            int(features_list[0].shape[1]) if features_list else None
        ),
        "cluster_num": int(getattr(head_module, "cluster_num", 0)),
        "class_num": int(classifier.weight.shape[0]),
        "class_names": list(class_names) if class_names is not None else None,
        "instance_count_min": (
            int(min(instance_counts)) if instance_counts else None
        ),
        "instance_count_max": (
            int(max(instance_counts)) if instance_counts else None
        ),
        "classifier_weight_shape": list(classifier.weight.shape),
        "artifacts": {
            "features_full": (
                str(features_save_path) if features_save_path else None
            ),
            "features_1d": (
                str(features_1d_save_path) if features_1d_save_path else None
            ),
            "features_2d": (
                str(features_2d_save_path) if features_2d_save_path else None
            ),
            "features_3d": (
                str(features_3d_save_path) if features_3d_save_path else None
            ),
            "relations": (
                str(relations_save_path) if relations_save_path else None
            ),
            "labels": str(labels_save_path) if labels_save_path else None,
            "distances": (
                str(distances_save_path) if distances_save_path else None
            ),
            "sample_names": (
                str(sample_names_save_path)
                if sample_names_save_path
                else None
            ),
            "classifier_weight": (
                str(layers_save_path) if layers_save_path else None
            ),
            "classifier_bias": (
                str(bias_save_path) if bias_save_path else None
            ),
            "sample_index": (
                str(sample_index_save_path)
                if sample_index_save_path
                else None
            ),
        },
    }

    if artifact_manifest_save_path:
        manifest_path = Path(artifact_manifest_save_path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(
                _json_safe(summary),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Artifact manifest saved to: {manifest_path}")

    return summary


def testing_sefmic_parallel(
    mil_feature=None,
    mil_head=None,
    train_loader=None,
    data_parallel=False,
    loss_fn=None,
    proba_mode=False,
    gpu_device=None,
    proba_value=0.85,
    batch_size=4,
    bags_len=100,
    val_loader=None,
    test_loader=None,
    input_len=1000,
    num_class=2,
    roc_save_path=None,
    predictions_save_path=None,
    metrics_json_path=None,
    confusion_matrix_save_path=None,
    export_interpretability=False,
    features_save_path=None,
    features_1d_save_path=None,
    features_2d_save_path=None,
    features_3d_save_path=None,
    relations_save_path=None,
    labels_save_path=None,
    distances_save_path=None,
    layers_save_path=None,
    bias_save_path=None,
    sample_names_save_path=None,
    sample_index_save_path=None,
    artifact_manifest_save_path=None,
    unknown_class_index=-1,
    positive_class_index=1,
    decision_threshold=0.5,
    class_names=None,
) -> Dict[str, object]:
    names = _validate_class_config(
        num_class,
        class_names,
        positive_class_index,
        decision_threshold,
    )
    loss_fn = loss_fn or nn.CrossEntropyLoss()

    results = {}
    for split_name, loader in (
        ("train", train_loader),
        ("val", val_loader),
        ("test", test_loader),
    ):
        results[split_name] = _evaluate_loader(
            mil_feature,
            mil_head,
            loader,
            loss_fn,
            input_len=input_len,
            num_class=num_class,
            class_names=names,
            positive_class_index=positive_class_index,
            decision_threshold=decision_threshold,
            proba_mode=proba_mode,
            proba_value=proba_value,
            unknown_class_index=unknown_class_index,
        )

    for split_name in ("train", "val", "test"):
        result = results[split_name]
        if result["labels"].size == 0:
            print(f"{split_name}: not evaluated")
            continue
        print(
            f"{split_name}: loss={result['loss']:.4f}, "
            f"acc={result['accuracy']:.4f}, "
            f"balanced_acc={result['balanced_accuracy']:.4f}, "
            f"macro_f1={result['macro_f1']:.4f}, "
            f"auc_macro_ovr={result['auc_macro_ovr']:.4f}"
        )

    test_result = results["test"]
    if test_result["labels"].size:
        if num_class == 2:
            print(
                f"Binary decision: positive_class={positive_class_index}, "
                f"threshold={decision_threshold:.4f}"
            )
        else:
            print(
                f"Multi-class decision: argmax over {num_class} classes "
                "(decision_threshold is not used)."
            )
        print(
            "########################## testing set results "
            "##########################"
        )
        print(test_result["classification_report"])
        print(
            f"test label distribution: "
            f"{test_result['label_distribution']}"
        )
        print(
            f"per-class OVR AUC: "
            f"{test_result['per_class_auc_ovr']}"
        )

        if roc_save_path and test_result["roc_frames"]:
            roc_path = Path(roc_save_path)
            roc_path.parent.mkdir(parents=True, exist_ok=True)
            pd.concat(
                test_result["roc_frames"],
                ignore_index=True,
            ).to_csv(roc_path, index=False)
            print(f"ROC data saved to: {roc_path}")

        if predictions_save_path:
            prediction_path = Path(predictions_save_path)
            prediction_path.parent.mkdir(parents=True, exist_ok=True)
            frame_data = {
                "sample_name": test_result["sample_names"],
                "true_label": test_result["labels"],
                "predicted_label": test_result["predictions"],
            }
            for class_index, class_name in enumerate(names):
                frame_data[f"prob_{class_index}_{class_name}"] = (
                    test_result["probabilities"][:, class_index]
                )
            pd.DataFrame(frame_data).to_csv(
                prediction_path,
                index=False,
            )
            print(f"Predictions saved to: {prediction_path}")

    public_results = {
        split: _public_metrics(result)
        for split, result in results.items()
    }

    if export_interpretability:
        export_summary = _export_interpretability_artifacts(
            mil_feature=mil_feature,
            mil_head=mil_head,
            loader=test_loader,
            input_len=input_len,
            features_save_path=features_save_path,
            features_1d_save_path=features_1d_save_path,
            features_2d_save_path=features_2d_save_path,
            features_3d_save_path=features_3d_save_path,
            relations_save_path=relations_save_path,
            labels_save_path=labels_save_path,
            distances_save_path=distances_save_path,
            layers_save_path=layers_save_path,
            bias_save_path=bias_save_path,
            sample_names_save_path=sample_names_save_path,
            sample_index_save_path=sample_index_save_path,
            artifact_manifest_save_path=artifact_manifest_save_path,
            class_names=names,
        )
        public_results["interpretability_export"] = export_summary

    if confusion_matrix_save_path and test_result["labels"].size:
        confusion_path = Path(confusion_matrix_save_path)
        confusion_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            test_result["confusion_matrix"],
            index=names,
            columns=names,
        ).to_csv(confusion_path, index_label="true_predicted")
        print(f"Confusion matrix saved to: {confusion_path}")

    if metrics_json_path:
        metrics_path = Path(metrics_json_path)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(
            json.dumps(
                _json_safe(public_results),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Metrics saved to: {metrics_path}")

    return public_results


def _unique_trainable(
    parameters: Iterable[torch.nn.Parameter],
    seen: set,
) -> List[torch.nn.Parameter]:
    selected = []
    for parameter in parameters:
        if parameter.requires_grad and id(parameter) not in seen:
            selected.append(parameter)
            seen.add(id(parameter))
    return selected


def _build_optimizer(
    mil_feature: nn.Module,
    mil_head: nn.Module,
    backbone_lr: float,
    leg_lr: float,
    head_lr: float,
    weight_decay: float,
) -> optim.Optimizer:
    feature_module = _unwrap_model(mil_feature)
    seen = set()
    groups = []

    def add_group(name: str, params, learning_rate: float) -> None:
        selected = _unique_trainable(params, seen)
        if selected:
            groups.append(
                {
                    "params": selected,
                    "lr": learning_rate,
                    "base_lr": learning_rate,
                    "name": name,
                }
            )

    if hasattr(feature_module, "training_layers"):
        add_group(
            "backbone",
            feature_module.training_layers.parameters(),
            backbone_lr,
        )
    if (
        getattr(feature_module, "use_leg", False)
        and hasattr(feature_module, "leg")
    ):
        add_group("leg", feature_module.leg.parameters(), leg_lr)
    add_group("feature_other", feature_module.parameters(), backbone_lr)
    add_group("head", mil_head.parameters(), head_lr)

    if not groups:
        raise ValueError("No trainable parameters were found.")
    return optim.AdamW(groups, weight_decay=weight_decay)


def _save_state_dict(model: nn.Module, path) -> None:
    save_path = Path(path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(_unwrap_model(model).state_dict(), save_path)


def _migrate_state_dict(
    state_dict: dict,
    model: nn.Module,
) -> dict:
    migrated = {}
    target = model.state_dict()
    for key, value in state_dict.items():
        clean_key = key[7:] if key.startswith("module.") else key
        if (
            clean_key.endswith("sef_cluster_block.inst_adapt_w")
            and clean_key in target
            and value.ndim == 2
            and target[clean_key].ndim == 1
        ):
            value = torch.diagonal(value)
        migrated[clean_key] = value
    return migrated


def _load_state_dict(model: nn.Module, path) -> None:
    target = _unwrap_model(model)
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = _migrate_state_dict(state, target)
    target.load_state_dict(state, strict=True)


def _selection_score(
    selection_metric: str,
    val_result: Dict[str, object],
) -> float:
    mapping = {
        "val_acc": "accuracy",
        "val_balanced_acc": "balanced_accuracy",
        "val_macro_f1": "macro_f1",
        "val_weighted_f1": "weighted_f1",
        "val_auc_macro_ovr": "auc_macro_ovr",
        "val_loss": "loss",
    }
    value = float(val_result[mapping[selection_metric]])
    if not math.isfinite(value):
        return -float("inf")
    return -value if selection_metric == "val_loss" else value


def training_sefmic_parallel(
    mil_feature=None,
    mil_head=None,
    train_loader=None,
    val_loader=None,
    test_loader=None,
    proba_mode=False,
    lr_fn="vit",
    epoch=100,
    gpu_device=0,
    onecycle_mr=1e-3,
    proba_value=0.85,
    weight_path="SefMIC_feature_LEG.pth",
    batch_size=4,
    bags_len=100,
    weight_head_path="SefMIC_head_LEG.pth",
    current_lr=None,
    input_len=1000,
    num_class=2,
    backbone_lr=1e-5,
    leg_lr=5e-5,
    head_lr=1e-4,
    weight_decay=1e-2,
    grad_clip=5.0,
    unknown_class_index=-1,
    positive_class_index=1,
    decision_threshold=0.5,
    class_names=None,
    class_weights=None,
    label_smoothing=0.0,
    distance_loss_weight=0.1,
    selection_metric="val_macro_f1",
    early_stopping_patience=20,
    early_stopping_min_delta=0.0,
    roc_save_path=None,
    predictions_save_path=None,
    metrics_json_path=None,
    confusion_matrix_save_path=None,
    export_interpretability=False,
    features_save_path=None,
    features_1d_save_path=None,
    features_2d_save_path=None,
    features_3d_save_path=None,
    relations_save_path=None,
    labels_save_path=None,
    distances_save_path=None,
    layers_save_path=None,
    bias_save_path=None,
    sample_names_save_path=None,
    sample_index_save_path=None,
    artifact_manifest_save_path=None,
    history_save_path=None,
):
    names = _validate_class_config(
        num_class,
        class_names,
        positive_class_index,
        decision_threshold,
    )
    if mil_feature is None or mil_head is None:
        raise ValueError("mil_feature and mil_head must be provided.")
    if train_loader is None:
        raise ValueError("train_loader must be provided.")
    if val_loader is None:
        raise ValueError("val_loader is required for model selection.")
    if os.path.abspath(str(weight_path)) == os.path.abspath(
        str(weight_head_path)
    ):
        raise ValueError(
            "Feature and head weights must use different file paths."
        )
    if class_weights is not None and len(class_weights) != num_class:
        raise ValueError(
            "class_weights length must equal num_class."
        )
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError("label_smoothing must be in [0, 1).")
    if distance_loss_weight < 0:
        raise ValueError("distance_loss_weight cannot be negative.")

    device = _model_device(mil_feature)
    weight_tensor = None
    if class_weights is not None:
        weight_tensor = torch.tensor(
            class_weights,
            dtype=torch.float32,
            device=device,
        )
    loss_fn = nn.CrossEntropyLoss(
        weight=weight_tensor,
        label_smoothing=label_smoothing,
    )
    optimizer = _build_optimizer(
        mil_feature,
        mil_head,
        backbone_lr=backbone_lr,
        leg_lr=leg_lr,
        head_lr=head_lr,
        weight_decay=weight_decay,
    )

    scheduler = None
    if lr_fn == "onecycle":
        ratio = onecycle_mr / max(head_lr, 1e-12)
        max_lrs = [
            group["base_lr"] * ratio
            for group in optimizer.param_groups
        ]
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lrs,
            epochs=epoch,
            steps_per_epoch=len(train_loader),
        )
    elif lr_fn not in ("vit", "cnn"):
        raise ValueError(f"Unsupported lr_fn: {lr_fn!r}.")

    best_score = -float("inf")
    best_saved = False
    epochs_without_improvement = 0
    history_rows = []

    print("########################## training results #########################")
    for epoch_index in range(epoch):
        start_time = time.time()
        if lr_fn == "vit":
            scale = vit_lr_schedule(epoch_index) / 1e-4
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * scale

        mil_feature.train()
        mil_head.train()
        epoch_total_losses = []
        epoch_ce_losses = []
        epoch_distance_terms = []
        epoch_predictions = []
        epoch_labels = []

        for batch in train_loader:
            image_bags, labels, _ = _unpack_batch(batch)
            labels = labels.to(
                device,
                non_blocking=True,
            ).long().reshape(-1)
            optimizer.zero_grad(set_to_none=True)

            logits, min_dis, non_min_dis = _forward_bag_batch(
                mil_feature,
                mil_head,
                image_bags,
                epoch_index=epoch_index,
                input_len=input_len,
                device=device,
            )
            if logits.shape != (labels.shape[0], num_class):
                raise RuntimeError(
                    f"Expected logits shape {(labels.shape[0], num_class)}, "
                    f"got {tuple(logits.shape)}."
                )

            ce_loss = loss_fn(logits, labels)
            distance_term = min_dis - non_min_dis
            total_loss = (
                ce_loss + distance_loss_weight * distance_term
            )
            if not torch.isfinite(total_loss):
                raise FloatingPointError(
                    "Non-finite training loss encountered."
                )

            total_loss.backward()
            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    list(mil_feature.parameters())
                    + list(mil_head.parameters()),
                    max_norm=grad_clip,
                )
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            probabilities = torch.softmax(logits.detach(), dim=1)
            predictions = _predict_from_probabilities(
                probabilities,
                num_class=num_class,
                positive_class_index=positive_class_index,
                decision_threshold=decision_threshold,
                proba_mode=proba_mode,
                proba_value=proba_value,
                unknown_class_index=unknown_class_index,
            )

            epoch_total_losses.append(
                float(total_loss.detach().cpu())
            )
            epoch_ce_losses.append(float(ce_loss.detach().cpu()))
            epoch_distance_terms.append(
                float(distance_term.detach().cpu())
            )
            epoch_predictions.append(
                predictions.detach().cpu().numpy()
            )
            epoch_labels.append(labels.detach().cpu().numpy())

        train_labels = np.concatenate(epoch_labels)
        train_predictions = np.concatenate(epoch_predictions)
        train_accuracy = accuracy_score(
            train_labels,
            train_predictions,
        )

        val_result = _evaluate_loader(
            mil_feature,
            mil_head,
            val_loader,
            loss_fn,
            input_len=input_len,
            num_class=num_class,
            class_names=names,
            positive_class_index=positive_class_index,
            decision_threshold=decision_threshold,
            proba_mode=proba_mode,
            proba_value=proba_value,
            unknown_class_index=unknown_class_index,
        )
        current_score = _selection_score(
            selection_metric,
            val_result,
        )
        improved = (
            current_score > best_score + early_stopping_min_delta
        )
        if improved:
            _save_state_dict(mil_feature, weight_path)
            _save_state_dict(mil_head, weight_head_path)
            best_score = current_score
            best_saved = True
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        elapsed = time.time() - start_time
        lr_text = ", ".join(
            f"{group.get('name', 'group')}={group['lr']:.2e}"
            for group in optimizer.param_groups
        )
        print(
            f"epoch {epoch_index + 1:03d} "
            f"time={elapsed:.1f}s "
            f"train_total_loss={np.mean(epoch_total_losses):.4f} "
            f"train_ce_loss={np.mean(epoch_ce_losses):.4f} "
            f"distance_term={np.mean(epoch_distance_terms):.4f} "
            f"train_acc={train_accuracy:.4f} "
            f"val_loss={val_result['loss']:.4f} "
            f"val_acc={val_result['accuracy']:.4f} "
            f"val_bal_acc={val_result['balanced_accuracy']:.4f} "
            f"val_macro_f1={val_result['macro_f1']:.4f} "
            f"val_auc={val_result['auc_macro_ovr']:.4f} "
            f"selected={improved} "
            f"lr[{lr_text}]"
        )

        history_rows.append(
            {
                "epoch": epoch_index + 1,
                "elapsed_seconds": elapsed,
                "train_total_loss": float(np.mean(epoch_total_losses)),
                "train_ce_loss": float(np.mean(epoch_ce_losses)),
                "distance_term": float(np.mean(epoch_distance_terms)),
                "train_accuracy": float(train_accuracy),
                "val_loss": float(val_result["loss"]),
                "val_accuracy": float(val_result["accuracy"]),
                "val_balanced_accuracy": float(
                    val_result["balanced_accuracy"]
                ),
                "val_macro_f1": float(val_result["macro_f1"]),
                "val_auc_macro_ovr": float(val_result["auc_macro_ovr"]),
                "selected": bool(improved),
                "learning_rates": lr_text,
            }
        )
        if history_save_path:
            history_path = Path(history_save_path)
            history_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(history_rows).to_csv(history_path, index=False)

        if (
            early_stopping_patience > 0
            and epochs_without_improvement
            >= early_stopping_patience
        ):
            print(
                f"Early stopping at epoch {epoch_index + 1}; "
                f"no improvement in {early_stopping_patience} epochs."
            )
            break

    if not best_saved:
        raise RuntimeError("No valid checkpoint was saved.")
    _load_state_dict(mil_feature, weight_path)
    _load_state_dict(mil_head, weight_head_path)

    return testing_sefmic_parallel(
        mil_feature=mil_feature,
        mil_head=mil_head,
        train_loader=None,
        val_loader=val_loader,
        test_loader=test_loader,
        loss_fn=loss_fn,
        proba_mode=proba_mode,
        proba_value=proba_value,
        input_len=input_len,
        num_class=num_class,
        unknown_class_index=unknown_class_index,
        positive_class_index=positive_class_index,
        decision_threshold=decision_threshold,
        class_names=names,
        roc_save_path=roc_save_path,
        predictions_save_path=predictions_save_path,
        metrics_json_path=metrics_json_path,
        confusion_matrix_save_path=confusion_matrix_save_path,
        export_interpretability=export_interpretability,
        features_save_path=features_save_path,
        features_1d_save_path=features_1d_save_path,
        features_2d_save_path=features_2d_save_path,
        features_3d_save_path=features_3d_save_path,
        relations_save_path=relations_save_path,
        labels_save_path=labels_save_path,
        distances_save_path=distances_save_path,
        layers_save_path=layers_save_path,
        bias_save_path=bias_save_path,
        sample_names_save_path=sample_names_save_path,
        sample_index_save_path=sample_index_save_path,
        artifact_manifest_save_path=artifact_manifest_save_path,
    )
