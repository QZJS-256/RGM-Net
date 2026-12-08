"""Universal SefMIC + LEG entry point for 2–5 class MIL experiments."""

from __future__ import annotations

import argparse
import math
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DataParallel
from torch.utils.data import DataLoader, Dataset

from Models.SefMIC_model_modules_RGM import (
    Baseline_Head_Parallel,
    SefMIC_Feature_Parallel_Kidney,
    SefMIC_Head_Parallel,
)
from Models.SwinT_models.models.swin_transformer import SwinTransformer
from Utils.Read_MIL_Datasets import Read_MIL_Datasets
from Utils.Setup_Seed import setup_seed
from Utils.training_testing_for_RGM import (
    testing_sefmic_parallel,
    training_sefmic_parallel,
)



def _natural_sort_key(value: str):
    """Return a natural-sort key, e.g. 2_class before 10_class."""
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", str(value))
    ]


def _clean_class_name(name: str) -> str:
    """Remove an optional numeric folder prefix such as '0_' or '1-'."""
    cleaned = re.sub(r"^\s*\d+\s*[_\-\s]*", "", str(name)).strip()
    if not cleaned:
        raise ValueError(f"Invalid empty class name derived from {name!r}.")
    return cleaned


def _mapping_from_sequence(values: Sequence[str]) -> Dict[str, int]:
    """Build a cleaned class-name mapping from an ordered class sequence."""
    mapping: Dict[str, int] = {}
    for index, value in enumerate(values):
        clean_name = _clean_class_name(str(value))
        if clean_name in mapping:
            raise ValueError(
                "Duplicate class name after removing numeric prefixes: "
                f"{clean_name!r}."
            )
        mapping[clean_name] = index
    return mapping


def _normalise_class_mapping(
    mapping: Mapping[Any, Any],
) -> Dict[str, int]:
    """Normalise a class_to_idx-like mapping to clean names and integer IDs."""
    normalised: Dict[str, int] = {}
    for raw_name, raw_index in mapping.items():
        clean_name = _clean_class_name(str(raw_name))
        index = int(raw_index)
        if clean_name in normalised and normalised[clean_name] != index:
            raise ValueError(
                "Conflicting class IDs after removing numeric prefixes: "
                f"{clean_name!r}."
            )
        normalised[clean_name] = index
    return normalised


def _discover_class_mapping(
    base_dataset: Dataset,
    read_path: str,
) -> Dict[str, int]:
    """Resolve the label mapping exposed or implicitly used by the dataset.

    Resolution order:
      1. base_dataset.class_to_idx
      2. common ordered class-list attributes
      3. naturally sorted class folders under read_path

    The folder fallback matches the common implementation in which class
    directories are enumerated in natural order. Numeric prefixes make this
    deterministic for both datasets used in this project.
    """
    class_to_idx = getattr(base_dataset, "class_to_idx", None)
    if isinstance(class_to_idx, Mapping) and class_to_idx:
        return _normalise_class_mapping(class_to_idx)

    for attribute_name in (
        "classes",
        "class_names",
        "class_name_list",
        "label_names",
        "label_name_list",
    ):
        values = getattr(base_dataset, attribute_name, None)
        if (
            isinstance(values, Sequence)
            and not isinstance(values, (str, bytes))
            and len(values) > 0
        ):
            return _mapping_from_sequence([str(value) for value in values])

    root = Path(read_path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset split directory not found: {root}")

    class_folders = sorted(
        [
            child.name
            for child in root.iterdir()
            if child.is_dir() and not child.name.startswith(".")
        ],
        key=_natural_sort_key,
    )
    if not class_folders:
        raise ValueError(f"No class directories were found under: {root}")

    inferred = _mapping_from_sequence(class_folders)
    print(
        "WARNING: Read_MIL_Datasets does not expose class_to_idx; "
        "the source mapping was inferred from naturally sorted folders."
    )
    print(f"Class folders: {class_folders}")
    return inferred


def _label_to_int(label: Any) -> int:
    """Convert a scalar dataset label to int with shape validation."""
    if torch.is_tensor(label):
        if label.numel() != 1:
            raise ValueError(
                "Each MIL bag must have one scalar label; "
                f"received tensor shape {tuple(label.shape)}."
            )
        return int(label.detach().cpu().item())

    array = np.asarray(label)
    if array.size != 1:
        raise ValueError(
            "Each MIL bag must have one scalar label; "
            f"received array shape {array.shape}."
        )
    return int(array.reshape(-1)[0])


def _restore_label_type(original_label: Any, new_label: int):
    """Return the remapped label using a collate-friendly compatible type."""
    if torch.is_tensor(original_label):
        return torch.as_tensor(
            new_label,
            dtype=original_label.dtype,
            device=original_label.device,
        )
    if isinstance(original_label, np.ndarray):
        return np.asarray(new_label, dtype=original_label.dtype)
    if isinstance(original_label, np.generic):
        return type(original_label)(new_label)
    return int(new_label)


class LabelRemapDataset(Dataset):
    """Wrap a MIL dataset and remap labels to --class_names order."""

    def __init__(
        self,
        base_dataset: Dataset,
        requested_class_names: Sequence[str],
        read_path: str,
    ) -> None:
        super().__init__()
        self.base_dataset = base_dataset
        self.read_path = str(Path(read_path).expanduser().resolve())
        self.classes = [_clean_class_name(name) for name in requested_class_names]

        if len(set(self.classes)) != len(self.classes):
            raise ValueError(
                f"--class_names contains duplicate values: {self.classes}"
            )

        self.class_to_idx = {
            class_name: index
            for index, class_name in enumerate(self.classes)
        }
        self.source_class_to_idx = _discover_class_mapping(
            base_dataset,
            self.read_path,
        )

        source_names = set(self.source_class_to_idx)
        requested_names = set(self.class_to_idx)
        if source_names != requested_names:
            raise ValueError(
                "Dataset classes do not match --class_names.\n"
                f"Dataset path: {self.read_path}\n"
                f"Detected mapping: {self.source_class_to_idx}\n"
                f"Requested order: {self.classes}\n"
                "Use clean names in --class_names; numeric folder prefixes "
                "such as 0_ and 1_ are removed automatically."
            )

        source_indices = sorted(self.source_class_to_idx.values())
        expected_indices = list(range(len(self.source_class_to_idx)))
        if source_indices != expected_indices:
            raise ValueError(
                "Source class IDs must be contiguous and start at zero.\n"
                f"Detected mapping: {self.source_class_to_idx}"
            )

        self.old_to_new = {
            old_index: self.class_to_idx[class_name]
            for class_name, old_index in self.source_class_to_idx.items()
        }

        # Expose common attributes expected by downstream code.
        self.targets = getattr(base_dataset, "targets", None)
        self.samples = getattr(base_dataset, "samples", None)

        print(f"Detected source class_to_idx: {self.source_class_to_idx}")
        print(f"Effective class_to_idx: {self.class_to_idx}")
        print(f"Label remap old->new: {self.old_to_new}")

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int):
        sample = self.base_dataset[index]

        if not isinstance(sample, (tuple, list)) or len(sample) < 2:
            raise TypeError(
                "Read_MIL_Datasets.__getitem__ must return at least "
                "(image_bag, label)."
            )

        old_label = _label_to_int(sample[1])
        if old_label not in self.old_to_new:
            raise ValueError(
                f"Dataset returned label {old_label}, but detected source "
                f"mapping is {self.source_class_to_idx}."
            )

        new_label = _restore_label_type(
            sample[1],
            self.old_to_new[old_label],
        )

        remapped = list(sample)
        remapped[1] = new_label
        return tuple(remapped) if isinstance(sample, tuple) else remapped



def worker_init_fn(worker_id: int) -> None:
    seed = 7 + worker_id
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Universal SefMIC + LEG training/testing for 2–5 classes"
    )

    # Experiment and dataset.
    parser.add_argument("--dataset_name", type=str, default="TCGA_ESCC_S82_R42")
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument(
        "--class_num",
        type=int,
        choices=(2, 3, 4, 5),
        default=3,
        help="Number of known classes.",
    )
    parser.add_argument(
        "--class_names",
        type=str,
        nargs="+",
        default=None,
        help="Optional class names ordered by label index.",
    )
    parser.add_argument("--random_seed", type=int, default=1)
    parser.add_argument("--run_mode", choices=("train", "test"), default="train")
    parser.add_argument(
        "--head_type",
        choices=("sefmic", "mean_pool"),
        default="sefmic",
        help=(
            "Bag head: mean_pool for clean RGE/GME feature ablations; "
            "sefmic for the full RGM-Net."
        ),
    )

    # Data.
    parser.add_argument(
        "--train_read_path",
        type=str,
        default="/data/user/Data/HiESD_S82_R42_S82_R42/Train",
    )
    parser.add_argument(
        "--val_read_path",
        type=str,
        default="/data/user/Data/HiESD_S82_R42_S82_R42/Val",
    )
    parser.add_argument(
        "--test_read_path",
        type=str,
        default="/data/user/Data/HiESD_S82_R42_S82_R42/Test",
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--bags_len", type=int, default=2000)
    parser.add_argument("--input_len", type=int, default=500)
    parser.add_argument("--img_size", type=int, nargs=2, default=[224, 224])
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--worker_time_out", type=int, default=0)
    parser.add_argument(
        "--strict_split_check",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Reject identical validation and test paths during training.",
    )

    # Device.
    parser.add_argument("--gpu_device", type=int, default=0)
    parser.add_argument(
        "--data_parallel",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--parallel_gpu_ids",
        type=int,
        nargs="+",
        default=[0, 1, 2],
    )

    # Checkpoints and reports.
    parser.add_argument(
        "--pretrained_weights_path",
        type=str,
        default=(
            "/data/user/Weights/SwinT/"
            "swin_tiny_patch4_window7_224_22k.pth"
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/data/user/SefMIC_Public2/Weights_Result_Text/user",
    )
    parser.add_argument("--weights_save_feature", type=str, default=None)
    parser.add_argument("--weights_save_head", type=str, default=None)
    parser.add_argument("--test_weights_feature", type=str, default=None)
    parser.add_argument("--test_weights_head", type=str, default=None)
    parser.add_argument("--roc_save_path", type=str, default=None)
    parser.add_argument("--predictions_save_path", type=str, default=None)
    parser.add_argument("--metrics_json_path", type=str, default=None)
    parser.add_argument("--confusion_matrix_save_path", type=str, default=None)
    parser.add_argument("--history_save_path", type=str, default=None)

    # Results_codes-compatible data artifacts only. No PNG/PDF is generated.
    parser.add_argument(
        "--export_interpretability",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Export test-set features, cluster relations, distances, sample "
            "names, classifier weight and bias after final evaluation."
        ),
    )
    parser.add_argument(
        "--results_codes_output_dir",
        type=str,
        default=None,
        help=(
            "Artifact root. Default: <output_dir>/Results_codes_outputs."
        ),
    )
    parser.add_argument("--features_save_path", type=str, default=None)
    parser.add_argument("--features_1d_save_path", type=str, default=None)
    parser.add_argument("--features_2d_save_path", type=str, default=None)
    parser.add_argument("--features_3d_save_path", type=str, default=None)
    parser.add_argument("--relations_save_path", type=str, default=None)
    parser.add_argument("--labels_save_path", type=str, default=None)
    parser.add_argument("--distances_save_path", type=str, default=None)
    parser.add_argument("--layers_save_path", type=str, default=None)
    parser.add_argument("--bias_save_path", type=str, default=None)
    parser.add_argument("--sample_names_save_path", type=str, default=None)
    parser.add_argument("--sample_index_save_path", type=str, default=None)
    parser.add_argument("--artifact_manifest_save_path", type=str, default=None)

    # LEG.
    parser.add_argument(
        "--use_leg",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--leg_stage", type=int, choices=(0, 1), default=1)
    parser.add_argument(
        "--leg_mode",
        choices=(
            "gaussian",
            "gaussian_droppath",
            "gme",
            "rge",
            "parallel",
            "legacy",
        ),
        default="parallel",
    )
    parser.add_argument(
        "--leg_fusion",
        choices=("concat", "sum", "gated"),
        default="concat",
    )
    parser.add_argument("--leg_drop_path", type=float, default=0.1)
    parser.add_argument("--leg_mlp_ratio", type=float, default=2.0)
    parser.add_argument(
        "--leg_lightweight",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--leg_learnable_filter",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    # Distance-guided SefMIC head.
    parser.add_argument("--cluster_num", type=int, default=3)
    parser.add_argument("--non_cluster_len", type=int, default=5)
    parser.add_argument("--dis_rate_lambda", type=float, default=0.01)
    parser.add_argument("--sparsity_lambda", type=float, default=1e-4)
    parser.add_argument(
        "--distance_loss_weight",
        type=float,
        default=0.1,
        help="Weight for min_dis - non_min_dis in the training objective.",
    )

    # Prediction and metrics.
    parser.add_argument(
        "--positive_class_index",
        type=int,
        default=1,
        help="Used only when class_num=2.",
    )
    parser.add_argument(
        "--decision_threshold",
        type=float,
        default=0.5,
        help="Positive-class threshold used only when class_num=2.",
    )
    parser.add_argument(
        "--proba_mode",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Legacy low-confidence reassignment mode.",
    )
    parser.add_argument("--proba_value", type=float, default=0.85)
    parser.add_argument(
        "--unknown_class_index",
        type=int,
        default=-1,
        help="-1 disables low-confidence reassignment.",
    )

    # Optimization.
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--lr_fn",
        choices=("vit", "onecycle", "cnn"),
        default="vit",
    )
    parser.add_argument("--backbone_lr", type=float, default=1e-5)
    parser.add_argument("--leg_lr", type=float, default=5e-5)
    parser.add_argument("--head_lr", type=float, default=1e-4)
    parser.add_argument("--onecycle_max_lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument(
        "--class_weights",
        type=float,
        nargs="+",
        default=None,
        help="Optional CrossEntropy weights; count must equal class_num.",
    )
    parser.add_argument(
        "--selection_metric",
        choices=(
            "val_acc",
            "val_balanced_acc",
            "val_macro_f1",
            "val_weighted_f1",
            "val_auc_macro_ovr",
            "val_loss",
        ),
        default="val_macro_f1",
    )
    parser.add_argument("--early_stopping_patience", type=int, default=20)
    parser.add_argument("--early_stopping_min_delta", type=float, default=0.0)

    return parser


def _same_path(path_a: str, path_b: str) -> bool:
    return os.path.abspath(os.path.expanduser(path_a)) == os.path.abspath(
        os.path.expanduser(path_b)
    )


def resolve_output_paths(args) -> None:
    experiment_name = args.experiment_name or (
        f"{args.dataset_name}_{args.class_num}class_LEG"
    )
    args.experiment_name = experiment_name

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(output_dir)

    if args.weights_save_feature is None:
        args.weights_save_feature = str(
            output_dir / f"{experiment_name}_feature.pth"
        )
    if args.weights_save_head is None:
        args.weights_save_head = str(
            output_dir / f"{experiment_name}_head.pth"
        )
    if args.test_weights_feature is None:
        args.test_weights_feature = args.weights_save_feature
    if args.test_weights_head is None:
        args.test_weights_head = args.weights_save_head
    if args.roc_save_path is None:
        args.roc_save_path = str(output_dir / f"{experiment_name}_roc.csv")
    if args.predictions_save_path is None:
        args.predictions_save_path = str(
            output_dir / f"{experiment_name}_predictions.csv"
        )
    if args.metrics_json_path is None:
        args.metrics_json_path = str(
            output_dir / f"{experiment_name}_metrics.json"
        )
    if args.confusion_matrix_save_path is None:
        args.confusion_matrix_save_path = str(
            output_dir / f"{experiment_name}_confusion_matrix.csv"
        )
    if args.history_save_path is None:
        args.history_save_path = str(
            output_dir / f"{experiment_name}_training_history.csv"
        )

    results_root = (
        Path(args.results_codes_output_dir).expanduser().resolve()
        if args.results_codes_output_dir
        else output_dir / "Results_codes_outputs"
    )
    args.results_codes_output_dir = str(results_root)

    features_dir = results_root / "Features"
    relations_dir = results_root / "Relations"
    layers_dir = results_root / "Layers"
    metadata_dir = results_root / "Metadata"

    default_paths = {
        "features_save_path": features_dir / "feats_full.joblib",
        "features_1d_save_path": features_dir / "feats_1d.joblib",
        "features_2d_save_path": features_dir / "feats_2d.joblib",
        "features_3d_save_path": features_dir / "feats_3d.joblib",
        "relations_save_path": relations_dir / "relations.joblib",
        "labels_save_path": relations_dir / "labels.joblib",
        "distances_save_path": relations_dir / "distances.joblib",
        "sample_names_save_path": relations_dir / "sample_names.joblib",
        "layers_save_path": layers_dir / "layers.npy",
        "bias_save_path": layers_dir / "bias.npy",
        "sample_index_save_path": metadata_dir / "sample_index.csv",
        "artifact_manifest_save_path": metadata_dir / "artifact_manifest.json",
    }
    for argument_name, default_path in default_paths.items():
        if getattr(args, argument_name) is None:
            setattr(args, argument_name, str(default_path))

    if args.export_interpretability:
        for directory in (
            features_dir,
            relations_dir,
            layers_dir,
            metadata_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    print(f"Run directory: {output_dir}")
    if args.export_interpretability:
        print(f"Results_codes artifacts: {results_root}")


def validate_args(args) -> None:
    if args.class_names is not None and len(args.class_names) != args.class_num:
        raise ValueError(
            f"class_names has {len(args.class_names)} values, but "
            f"class_num={args.class_num}."
        )
    if args.class_weights is not None and len(args.class_weights) != args.class_num:
        raise ValueError(
            f"class_weights has {len(args.class_weights)} values, but "
            f"class_num={args.class_num}."
        )
    if args.class_num == 2:
        if args.positive_class_index not in (0, 1):
            raise ValueError(
                "positive_class_index must be 0 or 1 for binary experiments."
            )
        if not 0.0 < args.decision_threshold < 1.0:
            raise ValueError(
                "decision_threshold must be strictly between 0 and 1."
            )
    if args.class_num > 2 and args.decision_threshold != 0.5:
        print(
            "INFO: decision_threshold is ignored when class_num > 2; "
            "multi-class prediction uses argmax."
        )
    if args.img_size[0] != args.img_size[1]:
        raise ValueError("The current Swin configuration requires square images.")
    if args.cluster_num <= 0:
        raise ValueError("cluster_num must be positive.")
    if args.non_cluster_len < 0:
        raise ValueError("non_cluster_len cannot be negative.")
    if args.dis_rate_lambda < 0 or args.sparsity_lambda < 0:
        raise ValueError("Distance and sparsity coefficients cannot be negative.")
    if args.distance_loss_weight < 0:
        raise ValueError("distance_loss_weight cannot be negative.")
    if args.strict_split_check and args.run_mode == "train":
        if _same_path(args.val_read_path, args.test_read_path):
            raise ValueError(
                "Validation and test paths are identical. Create an independent "
                "validation split or use --no-strict_split_check only for a "
                "temporary diagnostic run."
            )
    if _same_path(args.weights_save_feature, args.weights_save_head):
        raise ValueError("Feature and head weights must use different paths.")


def choose_device(args):
    if not torch.cuda.is_available():
        if args.data_parallel:
            print("CUDA is unavailable; falling back to CPU.")
        args.data_parallel = False
        return torch.device("cpu"), []

    device_count = torch.cuda.device_count()
    requested_ids = [
        gpu_id
        for gpu_id in args.parallel_gpu_ids
        if 0 <= gpu_id < device_count
    ]
    if not requested_ids:
        if not 0 <= args.gpu_device < device_count:
            raise ValueError(
                f"gpu_device={args.gpu_device} is invalid; "
                f"{device_count} CUDA device(s) are available."
            )
        requested_ids = [args.gpu_device]

    if args.data_parallel and len(requested_ids) < 2:
        print("Only one requested GPU is available; using single-GPU mode.")
        args.data_parallel = False

    primary_id = requested_ids[0]
    torch.cuda.set_device(primary_id)
    return torch.device(f"cuda:{primary_id}"), requested_ids


def make_loader(read_path: str, args, shuffle: bool) -> DataLoader:
    split_path = Path(read_path).expanduser().resolve()
    if not split_path.is_dir():
        raise FileNotFoundError(
            f"Dataset split directory not found: {split_path}"
        )

    base_dataset = Read_MIL_Datasets(
        read_path=str(split_path),
        img_size=args.img_size,
        bags_len=args.bags_len,
    )

    if args.class_names is not None:
        dataset: Dataset = LabelRemapDataset(
            base_dataset=base_dataset,
            requested_class_names=args.class_names,
            read_path=str(split_path),
        )
    else:
        dataset = base_dataset
        detected_mapping = _discover_class_mapping(
            base_dataset,
            str(split_path),
        )
        setattr(dataset, "class_to_idx", detected_mapping)
        setattr(
            dataset,
            "classes",
            [
                name
                for name, _ in sorted(
                    detected_mapping.items(),
                    key=lambda item: item[1],
                )
            ],
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        timeout=(args.worker_time_out if args.num_workers > 0 else 0),
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=worker_init_fn,
    )

    print(f"{split_path.name}: {len(dataset)} bags")
    print(f"class_to_idx: {getattr(dataset, 'class_to_idx', None)}")
    return loader

def _clean_pretrained_state_dict(
    state_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    cleaned = {}
    for key, value in state_dict.items():
        key = key[7:] if key.startswith("module.") else key
        if any(
            marker in key
            for marker in (
                "relative_position_index",
                "relative_coords_table",
                "attn_mask",
            )
        ):
            continue
        cleaned[key] = value
    return cleaned


def _resize_relative_position_bias(
    state_dict: Dict[str, torch.Tensor],
    model: nn.Module,
) -> None:
    model_state = model.state_dict()
    for key in list(state_dict.keys()):
        if "relative_position_bias_table" not in key or key not in model_state:
            continue
        source = state_dict[key]
        target = model_state[key]
        if source.shape == target.shape:
            continue
        length_1, heads_1 = source.shape
        length_2, heads_2 = target.shape
        side_1 = math.isqrt(length_1)
        side_2 = math.isqrt(length_2)
        if (
            heads_1 != heads_2
            or side_1 * side_1 != length_1
            or side_2 * side_2 != length_2
        ):
            del state_dict[key]
            continue
        resized = F.interpolate(
            source.permute(1, 0).reshape(1, heads_1, side_1, side_1),
            size=(side_2, side_2),
            mode="bicubic",
            align_corners=False,
        )
        state_dict[key] = resized.reshape(heads_2, length_2).permute(1, 0)


def _resize_absolute_position_embedding(
    state_dict: Dict[str, torch.Tensor],
    model: nn.Module,
) -> None:
    model_state = model.state_dict()
    for key in list(state_dict.keys()):
        if "absolute_pos_embed" not in key or key not in model_state:
            continue
        source = state_dict[key]
        target = model_state[key]
        if source.shape == target.shape:
            continue
        _, length_1, channels_1 = source.shape
        _, length_2, channels_2 = target.shape
        side_1 = math.isqrt(length_1)
        side_2 = math.isqrt(length_2)
        if (
            channels_1 != channels_2
            or side_1 * side_1 != length_1
            or side_2 * side_2 != length_2
        ):
            del state_dict[key]
            continue
        source = source.reshape(
            1, side_1, side_1, channels_1
        ).permute(0, 3, 1, 2)
        resized = F.interpolate(
            source,
            size=(side_2, side_2),
            mode="bicubic",
            align_corners=False,
        )
        state_dict[key] = resized.permute(0, 2, 3, 1).flatten(1, 2)


def load_pretrained_swin(model: nn.Module, checkpoint_path: str) -> None:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    state_dict = _clean_pretrained_state_dict(state_dict)
    _resize_relative_position_bias(state_dict, model)
    _resize_absolute_position_embedding(state_dict, model)

    model_state = model.state_dict()
    for key in ("head.weight", "head.bias"):
        if (
            key in state_dict
            and key in model_state
            and state_dict[key].shape != model_state[key].shape
        ):
            del state_dict[key]

    incompatible = model.load_state_dict(state_dict, strict=False)
    nn.init.trunc_normal_(model.head.weight, std=0.02)
    if model.head.bias is not None:
        nn.init.zeros_(model.head.bias)

    print(
        "Loaded Swin checkpoint. "
        f"missing_keys={len(incompatible.missing_keys)}, "
        f"unexpected_keys={len(incompatible.unexpected_keys)}"
    )


def _migrate_checkpoint(
    state_dict: Dict[str, torch.Tensor],
    model: nn.Module,
) -> Dict[str, torch.Tensor]:
    target = model.state_dict()
    migrated = {}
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


def load_model_weights(model: nn.Module, checkpoint_path: str) -> None:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    state_dict = torch.load(path, map_location="cpu")
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    state_dict = _migrate_checkpoint(state_dict, model)
    model.load_state_dict(state_dict, strict=True)
    print(f"Loaded model weights: {path}")


def count_parameters(model: nn.Module):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return total, trainable


def main() -> None:
    args = build_parser().parse_args()
    resolve_output_paths(args)
    validate_args(args)
    setup_seed(args.random_seed)

    print(
        f"Experiment: {args.experiment_name} | "
        f"classes={args.class_num} | class_names={args.class_names}"
    )

    device, gpu_ids = choose_device(args)
    print(f"Using device: {device}")

    print("########################## reading datasets #########################")
    train_loader = make_loader(args.train_read_path, args, shuffle=True)
    val_loader = make_loader(args.val_read_path, args, shuffle=False)
    test_loader = make_loader(args.test_read_path, args, shuffle=False)

    print("########################## creating models #########################")
    swin_base = SwinTransformer(
        img_size=args.img_size[0],
        patch_size=4,
        in_chans=3,
        num_classes=args.class_num,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        norm_layer=nn.LayerNorm,
        ape=False,
        patch_norm=True,
        use_checkpoint=False,
        fused_window_process=False,
    )
    load_pretrained_swin(swin_base, args.pretrained_weights_path)

    sefmic_feature = SefMIC_Feature_Parallel_Kidney(
        base_model=swin_base,
        use_leg=args.use_leg,
        leg_stage=args.leg_stage,
        leg_drop_path=args.leg_drop_path,
        leg_mlp_ratio=args.leg_mlp_ratio,
        leg_lightweight=args.leg_lightweight,
        leg_learnable_filter=args.leg_learnable_filter,
        leg_mode=args.leg_mode,
        leg_fusion=args.leg_fusion,
    )
    if args.head_type == "sefmic":
        sefmic_head = SefMIC_Head_Parallel(
            base_model=swin_base,
            class_num=args.class_num,
            batch_size=args.batch_size,
            bags_len=args.bags_len,
            non_cluster_len=args.non_cluster_len,
            dis_rate_lamda=args.dis_rate_lambda,
            cluster_num=args.cluster_num,
            sparsity_lambda=args.sparsity_lambda,
        )
    else:
        sefmic_head = Baseline_Head_Parallel(
            base_model=swin_base,
            class_num=args.class_num,
        )

    if args.run_mode == "test":
        load_model_weights(sefmic_feature, args.test_weights_feature)
        load_model_weights(sefmic_head, args.test_weights_head)

    sefmic_feature = sefmic_feature.to(device)
    sefmic_head = sefmic_head.to(device)

    if args.data_parallel:
        sefmic_feature = DataParallel(
            sefmic_feature,
            device_ids=gpu_ids,
            output_device=gpu_ids[0],
        )

    feature_total, feature_trainable = count_parameters(sefmic_feature)
    head_total, head_trainable = count_parameters(sefmic_head)
    print(
        f"Feature parameters: total={feature_total:,}, "
        f"trainable={feature_trainable:,}"
    )
    print(
        f"Head parameters: total={head_total:,}, "
        f"trainable={head_trainable:,}"
    )

    shared_eval_args = dict(
        num_class=args.class_num,
        class_names=args.class_names,
        batch_size=args.batch_size,
        input_len=args.input_len,
        bags_len=args.bags_len,
        proba_mode=args.proba_mode,
        proba_value=args.proba_value,
        unknown_class_index=args.unknown_class_index,
        positive_class_index=args.positive_class_index,
        decision_threshold=args.decision_threshold,
        roc_save_path=args.roc_save_path,
        predictions_save_path=args.predictions_save_path,
        metrics_json_path=args.metrics_json_path,
        confusion_matrix_save_path=args.confusion_matrix_save_path,
        export_interpretability=args.export_interpretability,
        features_save_path=args.features_save_path,
        features_1d_save_path=args.features_1d_save_path,
        features_2d_save_path=args.features_2d_save_path,
        features_3d_save_path=args.features_3d_save_path,
        relations_save_path=args.relations_save_path,
        labels_save_path=args.labels_save_path,
        distances_save_path=args.distances_save_path,
        layers_save_path=args.layers_save_path,
        bias_save_path=args.bias_save_path,
        sample_names_save_path=args.sample_names_save_path,
        sample_index_save_path=args.sample_index_save_path,
        artifact_manifest_save_path=args.artifact_manifest_save_path,
    )

    if args.run_mode == "train":
        training_sefmic_parallel(
            mil_feature=sefmic_feature,
            mil_head=sefmic_head,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            lr_fn=args.lr_fn,
            epoch=args.epochs,
            onecycle_mr=args.onecycle_max_lr,
            weight_path=args.weights_save_feature,
            weight_head_path=args.weights_save_head,
            backbone_lr=args.backbone_lr,
            leg_lr=args.leg_lr,
            head_lr=args.head_lr,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            class_weights=args.class_weights,
            label_smoothing=args.label_smoothing,
            distance_loss_weight=args.distance_loss_weight,
            selection_metric=args.selection_metric,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
            history_save_path=args.history_save_path,
            **shared_eval_args,
        )
    else:
        testing_sefmic_parallel(
            mil_feature=sefmic_feature,
            mil_head=sefmic_head,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            data_parallel=args.data_parallel,
            **shared_eval_args,
        )


if __name__ == "__main__":
    main()
