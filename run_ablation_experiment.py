#!/usr/bin/env python3
"""Run one CPGNet ablation experiment (train/test/train_test).

Recommended location:
    <PROJECT_ROOT>/run_ablation_experiment.py

Example:
    python run_ablation_experiment.py \
        --dataset yale --variant full --seed 1 --mode train_test \
        --gpu_ids 0,1,2,3
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch import nn
from torch.nn.parallel import DataParallel
from torch.utils.data import DataLoader

from Models.SwinT_models.models.swin_transformer import SwinTransformer
from Models.SefMIC_model_modules_GMVAE_ablation import (
    SefMIC_Feature_Parallel_Kidney,
    SefMIC_Head_Parallel_GMVAE_Ablation,
)
from Utils.Read_MIL_Datasets import Read_MIL_Datasets
from Utils.training_testing_for_SefMIC_ablation import (
    load_checkpoint,
    save_json,
    seed_everything,
    test_only,
    train_and_test,
)


DATASETS = {
    "yale": {
        "dataset_name": "Yale_HER2_cohort",
        "train_path": "/data/user/Data/Yale_HER2_cohort/Train",
        "val_path": "/data/user/Data/Yale_HER2_cohort/Test",
        "test_path": "/data/user/Data/Yale_HER2_cohort/Test",
    },
    "ovarian": {
        "dataset_name": "Ovarian_Bev",
        "train_path": "/data/user/Data/82_Ovarian_Bev_RA82_RD42ZH/Train",
        "val_path": "/data/user/Data/82_Ovarian_Bev_RA82_RD42ZH/Test",
        "test_path": "/data/user/Data/82_Ovarian_Bev_RA82_RD42ZH/Test",
    },
}

# Each variant changes one factor relative to Full CPGNet.
VARIANTS: Dict[str, dict] = {
    "base_mil": {
        "paper_name": "CPGNet w/o PSL (Base MIL)",
        "use_subdistribution": False,
        "center_mode": "soft",
        "target_mode": "target",
        "use_distance_reweight": False,
        "distance_loss_weight": 0.0,
        "entropy_weight": 0.0,
    },
    "hard_center": {
        "paper_name": "CPGNet w/ Hard Center",
        "use_subdistribution": True,
        "center_mode": "hard",
        "target_mode": "target",
        "use_distance_reweight": True,
        "distance_loss_weight": 1.0,
        "entropy_weight": 0.01,
    },
    "wo_target_guidance": {
        "paper_name": "CPGNet w/o Target Guidance",
        "use_subdistribution": True,
        "center_mode": "soft",
        "target_mode": "global",
        "use_distance_reweight": True,
        "distance_loss_weight": 1.0,
        "entropy_weight": 0.01,
    },
    "wo_distance_reweight": {
        "paper_name": "CPGNet w/o Distance Reweighting",
        "use_subdistribution": True,
        "center_mode": "soft",
        "target_mode": "target",
        "use_distance_reweight": False,
        "distance_loss_weight": 1.0,
        "entropy_weight": 0.01,
    },
    "wo_distance_loss": {
        "paper_name": "CPGNet w/o Distance Loss",
        "use_subdistribution": True,
        "center_mode": "soft",
        "target_mode": "target",
        "use_distance_reweight": True,
        "distance_loss_weight": 0.0,
        "entropy_weight": 0.01,
    },
    "wo_entropy_reg": {
        "paper_name": "CPGNet w/o Entropy Regularization",
        "use_subdistribution": True,
        "center_mode": "soft",
        "target_mode": "target",
        "use_distance_reweight": True,
        "distance_loss_weight": 1.0,
        "entropy_weight": 0.0,
    },
    "wo_distance_module": {
        "paper_name": "CPGNet w/o Distance Module",
        "use_subdistribution": True,
        "center_mode": "soft",
        "target_mode": "target",
        "use_distance_reweight": False,
        "distance_loss_weight": 0.0,
        "entropy_weight": 0.01,
    },
    "full": {
        "paper_name": "CPGNet",
        "use_subdistribution": True,
        "center_mode": "soft",
        "target_mode": "target",
        "use_distance_reweight": True,
        "distance_loss_weight": 1.0,
        "entropy_weight": 0.01,
    },
}


class Tee:
    """Mirror stdout/stderr to the PyCharm console and a run log."""

    def __init__(self, stream, file_obj):
        self.stream = stream
        self.file_obj = file_obj

    def write(self, data):
        self.stream.write(data)
        self.file_obj.write(data)
        self.file_obj.flush()

    def flush(self):
        self.stream.flush()
        self.file_obj.flush()

    def isatty(self):
        return self.stream.isatty()


def parse_gpu_ids(text: str) -> List[int]:
    ids = [int(v.strip()) for v in text.split(",") if v.strip()]
    if not ids:
        raise argparse.ArgumentTypeError("--gpu_ids must contain at least one GPU id.")
    return ids


def worker_init_fn(worker_id: int) -> None:
    # torch.initial_seed already incorporates the DataLoader generator seed.
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CPGNet component ablation experiment")
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--variant", choices=list(VARIANTS), required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--mode", choices=["train", "test", "train_test"], default="train_test")
    parser.add_argument("--gpu_ids", type=parse_gpu_ids, default=parse_gpu_ids("0,1,2,3"))

    parser.add_argument("--train_path", type=str, default=None)
    parser.add_argument("--val_path", type=str, default=None)
    parser.add_argument("--test_path", type=str, default=None)
    parser.add_argument(
        "--results_root",
        type=str,
        default="/data/user/SefMIC_Public2/Ablation_Results",
    )
    parser.add_argument("--run_tag", type=str, default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip_if_completed", action="store_true")

    parser.add_argument("--pretrained_weights_path", type=str, default="/data/user/Weights/SwinT/swin_tiny_patch4_window7_224_22k.pth")
    parser.add_argument("--checkpoint_path", type=str, default=None, help="Used by --mode test; defaults to run_dir/checkpoints/best_checkpoint.pt")
    parser.add_argument("--class_num", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--bags_len", type=int, default=2000)
    parser.add_argument("--input_len", type=int, default=500)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--worker_timeout", type=int, default=0)
    parser.add_argument("--gmvae_k", type=int, default=2)
    parser.add_argument("--non_cluster_len", type=int, default=5)
    parser.add_argument("--distance_scale", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--entropy_weight_override", type=float, default=None, help="Override the variant entropy weight; useful for sensitivity analysis.")
    parser.add_argument("--distance_loss_weight_override", type=float, default=None, help="Override the variant distance-loss weight; useful for sensitivity analysis.")
    parser.add_argument("--checkpoint_metric", choices=["auc", "accuracy", "macro_f1", "weighted_f1", "loss", "brier", "ece"], default="auc")
    parser.add_argument("--early_stopping_patience", type=int, default=0)
    parser.add_argument("--save_visual_results", action="store_true")
    return parser


def _interpolate_pretrained_state_dict(model: nn.Module, state_dict: dict) -> dict:
    state_dict = dict(state_dict)
    for key in list(state_dict):
        if any(token in key for token in ("relative_position_index", "relative_coords_table", "attn_mask")):
            del state_dict[key]

    current_state = model.state_dict()
    for key in [k for k in state_dict if "relative_position_bias_table" in k and k in current_state]:
        pretrained = state_dict[key]
        current = current_state[key]
        if pretrained.ndim != 2 or current.ndim != 2:
            continue
        l1, h1 = pretrained.shape
        l2, h2 = current.shape
        if h1 == h2 and l1 != l2:
            s1, s2 = int(l1**0.5), int(l2**0.5)
            resized = torch.nn.functional.interpolate(
                pretrained.permute(1, 0).view(1, h1, s1, s1),
                size=(s2, s2),
                mode="bicubic",
                align_corners=False,
            )
            state_dict[key] = resized.view(h2, l2).permute(1, 0)

    for key in [k for k in state_dict if "absolute_pos_embed" in k and k in current_state]:
        pretrained = state_dict[key]
        current = current_state[key]
        if pretrained.ndim != 3 or current.ndim != 3:
            continue
        _, l1, c1 = pretrained.shape
        _, l2, c2 = current.shape
        if c1 == c2 and l1 != l2:
            s1, s2 = int(l1**0.5), int(l2**0.5)
            resized = pretrained.reshape(-1, s1, s1, c1).permute(0, 3, 1, 2)
            resized = torch.nn.functional.interpolate(
                resized, size=(s2, s2), mode="bicubic", align_corners=False
            )
            state_dict[key] = resized.permute(0, 2, 3, 1).flatten(1, 2)

    # The pretrained ImageNet classifier does not match the two-class task.
    state_dict.pop("head.weight", None)
    state_dict.pop("head.bias", None)
    return state_dict


def build_swin(pretrained_path: str, img_size: int, class_num: int) -> SwinTransformer:
    model = SwinTransformer(
        img_size=img_size,
        patch_size=4,
        in_chans=3,
        num_classes=class_num,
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
    checkpoint = torch.load(pretrained_path, map_location="cpu", weights_only=True)
    pretrained_state = checkpoint.get("model", checkpoint)
    pretrained_state = _interpolate_pretrained_state_dict(model, pretrained_state)
    incompatible = model.load_state_dict(pretrained_state, strict=False)
    nn.init.trunc_normal_(model.head.weight, std=0.02)
    nn.init.constant_(model.head.bias, 0.0)
    print(f"Loaded Swin pretrained weights. Missing={len(incompatible.missing_keys)}, unexpected={len(incompatible.unexpected_keys)}")
    return model


def build_loaders(args, dataset_cfg: dict):
    train_data = Read_MIL_Datasets(
        read_path=dataset_cfg["train_path"],
        img_size=[args.img_size, args.img_size],
        bags_len=args.bags_len,
    )
    val_data = Read_MIL_Datasets(
        read_path=dataset_cfg["val_path"],
        img_size=[args.img_size, args.img_size],
        bags_len=args.bags_len,
    )
    test_data = Read_MIL_Datasets(
        read_path=dataset_cfg["test_path"],
        img_size=[args.img_size, args.img_size],
        bags_len=args.bags_len,
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    common = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        timeout=args.worker_timeout,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )
    train_loader = DataLoader(train_data, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val_data, shuffle=False, **common)
    test_loader = DataLoader(test_data, shuffle=False, **common)
    return train_loader, val_loader, test_loader, {
        "train_size": len(train_data),
        "val_size": len(val_data),
        "test_size": len(test_data),
    }


def build_models(args, variant_cfg: dict, device: torch.device):
    swin = build_swin(args.pretrained_weights_path, args.img_size, args.class_num)
    feature = SefMIC_Feature_Parallel_Kidney(base_model=swin)
    head = SefMIC_Head_Parallel_GMVAE_Ablation(
        base_model=swin,
        class_num=args.class_num,
        batch_size=args.batch_size,
        bags_len=args.bags_len,
        non_cluster_len=args.non_cluster_len,
        dis_rate_lamda=args.distance_scale,
        feat_dim=768,
        gmvae_k=args.gmvae_k,
        use_distance_reweight=variant_cfg["use_distance_reweight"],
        use_subdistribution=variant_cfg["use_subdistribution"],
        center_mode=variant_cfg["center_mode"],
        target_mode=variant_cfg["target_mode"],
    )
    feature = feature.to(device)
    head = head.to(device)
    if len(args.gpu_ids) > 1:
        feature = DataParallel(feature, device_ids=args.gpu_ids, output_device=args.gpu_ids[0])
    return feature, head


def make_run_dir(args, dataset_name: str) -> Path:
    seed_name = f"seed_{args.seed}"
    if args.run_tag:
        seed_name += f"_{args.run_tag}"
    return Path(args.results_root) / dataset_name / args.variant / seed_name


def main() -> int:
    args = make_parser().parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the current SefMIC implementation.")
    for gpu_id in args.gpu_ids:
        if gpu_id >= torch.cuda.device_count():
            raise ValueError(f"GPU id {gpu_id} is unavailable; device_count={torch.cuda.device_count()}.")
    torch.cuda.set_device(args.gpu_ids[0])
    device = torch.device(f"cuda:{args.gpu_ids[0]}")

    dataset_cfg = dict(DATASETS[args.dataset])
    for key, value in (("train_path", args.train_path), ("val_path", args.val_path), ("test_path", args.test_path)):
        if value:
            dataset_cfg[key] = value
    variant_cfg = dict(VARIANTS[args.variant])
    if args.entropy_weight_override is not None:
        variant_cfg["entropy_weight"] = float(args.entropy_weight_override)
    if args.distance_loss_weight_override is not None:
        variant_cfg["distance_loss_weight"] = float(args.distance_loss_weight_override)
    run_dir = make_run_dir(args, dataset_cfg["dataset_name"])
    status_path = run_dir / "status.json"

    if args.skip_if_completed and status_path.exists():
        with status_path.open("r", encoding="utf-8") as f:
            old_status = json.load(f)
        if old_status.get("status") == "completed":
            print(f"Skip completed run: {run_dir}")
            return 0
    if run_dir.exists() and args.overwrite:
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    console_log = (run_dir / "console.log").open("a", encoding="utf-8", buffering=1)
    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = Tee(old_stdout, console_log), Tee(old_stderr, console_log)

    start_time = datetime.now().isoformat(timespec="seconds")
    save_json(status_path, {"status": "running", "started_at": start_time})

    try:
        seed_everything(args.seed)
        val_equals_test = os.path.realpath(dataset_cfg["val_path"]) == os.path.realpath(dataset_cfg["test_path"])
        if val_equals_test:
            print("\n[IMPORTANT WARNING] Validation and test paths are identical.")
            print("The checkpoint is selected on the same cases later reported as test results, so the estimate is optimistically biased.")
            print("For a publication-quality final table, create an independent validation split from Train or use nested cross-validation.\n")

        for split in ("train_path", "val_path", "test_path"):
            if not os.path.isdir(dataset_cfg[split]):
                raise FileNotFoundError(f"Dataset path does not exist: {dataset_cfg[split]}")
        if not os.path.isfile(args.pretrained_weights_path):
            raise FileNotFoundError(f"Pretrained weight does not exist: {args.pretrained_weights_path}")

        config = {
            "dataset_key": args.dataset,
            "dataset_name": dataset_cfg["dataset_name"],
            "variant": args.variant,
            "run_tag": args.run_tag,
            "paper_name": variant_cfg["paper_name"],
            "seed": args.seed,
            "mode": args.mode,
            "paths": dataset_cfg,
            "val_equals_test": val_equals_test,
            "gpu_ids": args.gpu_ids,
            "class_num": args.class_num,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "img_size": args.img_size,
            "bags_len": args.bags_len,
            "input_len": args.input_len,
            "num_workers": args.num_workers,
            "gmvae_k": args.gmvae_k,
            "non_cluster_len": args.non_cluster_len,
            "distance_scale": args.distance_scale,
            "distance_loss_weight": variant_cfg["distance_loss_weight"],
            "entropy_weight": variant_cfg["entropy_weight"],
            "weight_decay": args.weight_decay,
            "checkpoint_metric": args.checkpoint_metric,
            "early_stopping_patience": args.early_stopping_patience,
            "pretrained_weights_path": args.pretrained_weights_path,
            "structural_ablation": {
                k: variant_cfg[k]
                for k in ("use_subdistribution", "center_mode", "target_mode", "use_distance_reweight")
            },
            "environment": {
                "hostname": socket.gethostname(),
                "platform": platform.platform(),
                "python": sys.version,
                # "torch": torch.__version__,
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(),
                "command": " ".join(sys.argv),
                "started_at": start_time,
            },
        }
        save_json(run_dir / "config.json", config)

        print("=" * 100)
        print(f"Dataset: {config['dataset_name']} | Variant: {args.variant} ({variant_cfg['paper_name']}) | Seed: {args.seed}")
        print(f"Run directory: {run_dir}")
        print(json.dumps(config["structural_ablation"], ensure_ascii=False, indent=2))
        print(f"distance_loss_weight={variant_cfg['distance_loss_weight']}, entropy_weight={variant_cfg['entropy_weight']}")
        print("=" * 100)

        train_loader, val_loader, test_loader, dataset_sizes = build_loaders(args, dataset_cfg)
        config["dataset_sizes"] = dataset_sizes
        save_json(run_dir / "config.json", config)
        print(f"Dataset sizes: {dataset_sizes}")

        mil_feature, mil_head = build_models(args, variant_cfg, device)

        if args.mode in {"train", "train_test"}:
            summary = train_and_test(
                mil_feature=mil_feature,
                mil_head=mil_head,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                run_dir=run_dir,
                config=config,
                device=device,
                epochs=args.epochs,
                input_len=args.input_len,
                num_class=args.class_num,
                distance_loss_weight=variant_cfg["distance_loss_weight"],
                entropy_weight=variant_cfg["entropy_weight"],
                weight_decay=args.weight_decay,
                checkpoint_metric=args.checkpoint_metric,
                early_stopping_patience=args.early_stopping_patience,
            )
        else:
            checkpoint_path = Path(args.checkpoint_path) if args.checkpoint_path else run_dir / "checkpoints" / "best_checkpoint.pt"
            summary = test_only(
                mil_feature=mil_feature,
                mil_head=mil_head,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                checkpoint_path=checkpoint_path,
                run_dir=run_dir,
                config=config,
                device=device,
                input_len=args.input_len,
                num_class=args.class_num,
                distance_loss_weight=variant_cfg["distance_loss_weight"],
                entropy_weight=variant_cfg["entropy_weight"],
            )

        if args.save_visual_results:
            try:
                from Utils.training_testing_for_SefMIC_GMVAE import save_visual_outputs_for_loader

                save_visual_outputs_for_loader(
                    mil_feature=mil_feature,
                    mil_head=mil_head,
                    data_loader=test_loader,
                    input_len=args.input_len,
                    results_root=str(run_dir / "visual_results"),
                    dataset_name=config["dataset_name"],
                    model_name=f"{args.variant}_seed{args.seed}",
                    num_class=args.class_num,
                )
            except Exception as visual_error:
                print(f"[Warning] Visual output export failed: {visual_error}")
                traceback.print_exc()

        completed_at = datetime.now().isoformat(timespec="seconds")
        save_json(status_path, {
            "status": "completed",
            "started_at": start_time,
            "completed_at": completed_at,
            "summary": summary,
        })
        print("\nFinal test metrics:")
        print(json.dumps(summary["test"], ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        save_json(status_path, {
            "status": "failed",
            "started_at": start_time,
            "failed_at": datetime.now().isoformat(timespec="seconds"),
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        })
        traceback.print_exc()
        return 1
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
        console_log.close()


if __name__ == "__main__":
    raise SystemExit(main())
