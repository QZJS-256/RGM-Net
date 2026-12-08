#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Unified training/testing entry point for:
    SefMIC + scMFC + GRU/IMC + PDP

Supported dataset presets:
    BRACS_MT        -> 2 classes
    CAMELYON16      -> 2 classes
    DLSCST          -> 3 classes
    DHMC-Kidney     -> 5 classes
    100_SLN-Breast  -> 2 classes

Notes
-----
1) Replace your project files with the fixed versions first:
   - Models/SefMIC_model_modules_scMFC_1027.py
   - Utils/training_testing_for_SefMIC_scMFC_1027.py
2) BRACS_MT paths are pre-filled from the confirmed project setup.
3) For the other datasets, pass --train_read_path / --test_read_path /
   --val_read_path explicitly because their directories were not provided.
4) The project has confirmed that val_loader == test_loader is acceptable.
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.parallel import DataParallel
from torch.utils.data import DataLoader

from Models.SwinT_models.models.swin_transformer import SwinTransformer
from Models.SefMIC_model_modules_scMFC_1027 import (
    SefMIC_Feature_Parallel_Kidney,
    SefMIC_Feature_Parallel_CAMELYON16,
    SefMIC_Head_Parallel,
)
from Utils.training_testing_for_SefMIC_scMFC_1027 import (
    training_sefmic_parallel,
    testing_sefmic_parallel,
)
from Utils.Setup_Seed import setup_seed
from Utils.Read_MIL_Datasets import Read_MIL_Datasets


DATASET_PRESETS = {
    "BRACS_MT": {
        "class_num": 2,
        "train_read_path": "/data/user/Data/BRACS_MT_RA82_RD42/Train",
        "test_read_path": "/data/user/Data/BRACS_MT_RA82_RD42/Test",
        "val_read_path": "/data/user/Data/BRACS_MT_RA82_RD42/Test",
        "feature_variant": "BRACS_MT_New",
    },
    "CAMELYON16": {
        "class_num": 2,
        "train_read_path": "/data/user/Data/CAMELYON16/Train",
        "test_read_path": "/data/user/Data/CAMELYON16/Test",
        "val_read_path": "/data/user/Data/CAMELYON16/Test",
        "feature_variant": "camelyon16",
    },
    "DLSCST": {
        "class_num": 3,
        "train_read_path": "/data/user/Data/81_DLSCST/Train",
        "test_read_path": "/data/user/Data/81_DLSCST/Test",
        "val_read_path": "/data/user/Data/81_DLSCST/Test",
        "feature_variant": "DLSCST",
    },
    "DHMC-Kidney": {
        "class_num": 5,
        "train_read_path": None,
        "test_read_path": None,
        "val_read_path": None,
        "feature_variant": "kidney",
    },
    "100_SLN-Breast": {
        "class_num": 2,
        "train_read_path": None,
        "test_read_path": None,
        "val_read_path": None,
        "feature_variant": "kidney",
    },
}


def worker_init_fn(worker_id):
    seed = 7 + worker_id
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser(
        description="SefMIC + scMFC + GRU/IMC + PDP training/testing"
    )

    p.add_argument(
        "--dataset",
        type=str,
        default="BRACS_MT",
        choices=list(DATASET_PRESETS.keys()),
    )
    p.add_argument(
        "--run_mode",
        type=str,
        default="train",
        choices=["train", "test"],
        help=(
            "train: train, select best checkpoint, reload it and test automatically; "
            "test: load existing checkpoints and test/export only."
        ),
    )

    # Dataset paths. If omitted, dataset preset values are used.
    p.add_argument("--train_read_path", type=str, default=None)
    p.add_argument("--test_read_path", type=str, default=None)
    p.add_argument("--val_read_path", type=str, default=None)

    # Backbone / data.
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--bags_len", type=int, default=2000)
    p.add_argument("--input_len", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--num_workers", type=int, default=16)
    p.add_argument("--worker_time_out", type=int, default=0)
    p.add_argument("--random_seed", type=int, default=1)

    # GPU.
    p.add_argument("--gpu_device", type=int, default=0)
    p.add_argument(
        "--parallel_gpu_ids",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3],
        help="Feature extractor DataParallel GPU ids. Head stays on the primary GPU.",
    )
    p.add_argument(
        "--no_data_parallel",
        action="store_true",
        help="Disable DataParallel for feature extractor.",
    )

    # Model / IMC / PDP.
    p.add_argument("--cluster_encoder_layers", type=int, default=1)
    p.add_argument("--cluster_encoder_dropout", type=float, default=0.0)
    p.add_argument("--imc_temperature", type=float, default=2.0)
    p.add_argument("--selection_temperature", type=float, default=1.0)
    p.add_argument("--fusion_gamma", type=float, default=0.3)
    p.add_argument("--dis_rate_lamda", type=float, default=0.1)

    p.add_argument("--lambda_scmfc", type=float, default=0.1)
    p.add_argument("--lambda_imc", type=float, default=0.1)
    p.add_argument("--lambda_pdp", type=float, default=0.01)
    p.add_argument("--pdp_steps", type=int, default=10)
    p.add_argument("--pdp_topk", type=int, default=64)
    p.add_argument("--pdp_warmup_epochs", type=int, default=5)
    p.add_argument("--pdp_interval", type=int, default=2)

    # Optional feature-extractor override.
    p.add_argument(
        "--feature_variant",
        type=str,
        default=None,
        choices=["kidney", "camelyon16"],
        help="Normally leave unset and use the dataset preset.",
    )

    # Files.
    p.add_argument(
        "--pretrained_weights_path",
        type=str,
        default="/data/user/Weights/SwinT/swin_tiny_patch4_window7_224_22k.pth",
    )
    p.add_argument(
        "--results_root",
        type=str,
        default="./Results",
    )

    return p.parse_args()


def resolve_config(args):
    preset = DATASET_PRESETS[args.dataset].copy()

    class_num = int(preset["class_num"])
    train_path = args.train_read_path or preset["train_read_path"]
    test_path = args.test_read_path or preset["test_read_path"]
    val_path = args.val_read_path or preset["val_read_path"]
    feature_variant = args.feature_variant or preset["feature_variant"]

    missing = []
    if train_path is None:
        missing.append("--train_read_path")
    if test_path is None:
        missing.append("--test_read_path")
    if val_path is None:
        missing.append("--val_read_path")

    if missing:
        raise ValueError(
            f"{args.dataset} has no project path preset for: {', '.join(missing)}. "
            f"Please provide them explicitly."
        )

    results_dir = Path(args.results_root) / args.dataset / f"seed_{args.random_seed}"
    ckpt_dir = results_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    feature_ckpt = ckpt_dir / f"SefMIC_Feature_{args.dataset}.pth"
    head_ckpt = ckpt_dir / f"SefMIC_Head_{args.dataset}.pth"

    return {
        "class_num": class_num,
        "train_read_path": train_path,
        "test_read_path": test_path,
        "val_read_path": val_path,
        "feature_variant": feature_variant,
        "results_dir": str(results_dir),
        "feature_ckpt": str(feature_ckpt),
        "head_ckpt": str(head_ckpt),
    }


def build_swin(class_num, img_size):
    return SwinTransformer(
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


def load_swin_pretrained(swin, checkpoint_path):
    """
    Preserve the pretrained-weight adaptation strategy used by the uploaded
    project main script, while avoiding hard-coded class counts.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint["model"]

    for key in list(state_dict.keys()):
        if (
            "relative_position_index" in key
            or "relative_coords_table" in key
            or "attn_mask" in key
        ):
            del state_dict[key]

    # Relative-position bias interpolation.
    for key in list(state_dict.keys()):
        if "relative_position_bias_table" not in key:
            continue
        if key not in swin.state_dict():
            continue

        pretrained = state_dict[key]
        current = swin.state_dict()[key]
        L1, nH1 = pretrained.size()
        L2, nH2 = current.size()

        if nH1 != nH2:
            del state_dict[key]
            continue

        if L1 != L2:
            S1 = int(L1 ** 0.5)
            S2 = int(L2 ** 0.5)
            resized = torch.nn.functional.interpolate(
                pretrained.permute(1, 0).view(1, nH1, S1, S1),
                size=(S2, S2),
                mode="bicubic",
            )
            state_dict[key] = resized.view(nH2, L2).permute(1, 0)

    # Absolute-position interpolation if present.
    for key in list(state_dict.keys()):
        if "absolute_pos_embed" not in key:
            continue
        if key not in swin.state_dict():
            continue

        pretrained = state_dict[key]
        current = swin.state_dict()[key]
        _, L1, C1 = pretrained.size()
        _, L2, C2 = current.size()

        if C1 != C2:
            del state_dict[key]
            continue

        if L1 != L2:
            S1 = int(L1 ** 0.5)
            S2 = int(L2 ** 0.5)
            pretrained = pretrained.reshape(-1, S1, S1, C1)
            pretrained = pretrained.permute(0, 3, 1, 2)
            resized = torch.nn.functional.interpolate(
                pretrained,
                size=(S2, S2),
                mode="bicubic",
            )
            resized = resized.permute(0, 2, 3, 1).flatten(1, 2)
            state_dict[key] = resized

    # The ImageNet classifier does not match the downstream class count.
    state_dict.pop("head.weight", None)
    state_dict.pop("head.bias", None)

    load_info = swin.load_state_dict(state_dict, strict=False)
    nn.init.trunc_normal_(swin.head.weight, std=0.02)
    if swin.head.bias is not None:
        nn.init.constant_(swin.head.bias, 0.0)

    print("Swin pretrained load info:", load_info)


def build_loaders(cfg, args):
    train_data = Read_MIL_Datasets(
        read_path=cfg["train_read_path"],
        img_size=[args.img_size, args.img_size],
        bags_len=args.bags_len,
    )
    test_data = Read_MIL_Datasets(
        read_path=cfg["test_read_path"],
        img_size=[args.img_size, args.img_size],
        bags_len=args.bags_len,
    )
    val_data = Read_MIL_Datasets(
        read_path=cfg["val_read_path"],
        img_size=[args.img_size, args.img_size],
        bags_len=args.bags_len,
    )

    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        timeout=args.worker_time_out,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=worker_init_fn,
    )

    train_loader = DataLoader(
        train_data,
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_data,
        shuffle=False,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        test_data,
        shuffle=False,
        **loader_kwargs,
    )

    print("Train dataset:", train_data)
    print("Val dataset:", val_data)
    print("Test dataset:", test_data)

    return train_loader, val_loader, test_loader


def build_models(cfg, args):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "This project training pipeline is configured for CUDA. "
            "No CUDA device was detected."
        )

    gpu_ids = list(args.parallel_gpu_ids)
    if args.gpu_device not in gpu_ids:
        gpu_ids = [args.gpu_device] + gpu_ids
    else:
        gpu_ids = [args.gpu_device] + [
            x for x in gpu_ids if x != args.gpu_device
        ]

    device = torch.device(f"cuda:{args.gpu_device}")
    torch.cuda.set_device(args.gpu_device)

    swin = build_swin(
        class_num=cfg["class_num"],
        img_size=args.img_size,
    )
    load_swin_pretrained(
        swin,
        args.pretrained_weights_path,
    )

    if cfg["feature_variant"] == "camelyon16":
        feature = SefMIC_Feature_Parallel_CAMELYON16(
            base_model=swin
        )
    else:
        feature = SefMIC_Feature_Parallel_Kidney(
            base_model=swin
        )

    head = SefMIC_Head_Parallel(
        base_model=swin,
        class_num=cfg["class_num"],
        dis_rate_lamda=args.dis_rate_lamda,
        feature_dim=768,
        cluster_encoder_layers=args.cluster_encoder_layers,
        cluster_encoder_dropout=args.cluster_encoder_dropout,
        imc_temperature=args.imc_temperature,
        selection_temperature=args.selection_temperature,
        fusion_gamma=args.fusion_gamma,
        pdp_steps=args.pdp_steps,
        pdp_topk=args.pdp_topk,
    )

    # Head must stay intact on one GPU because dim=0 is the MIL-instance axis.
    feature = feature.to(device)
    head = head.to(device)

    if (not args.no_data_parallel) and len(gpu_ids) > 1:
        feature = DataParallel(
            feature,
            device_ids=gpu_ids,
            output_device=args.gpu_device,
        )

    print("Primary device:", device)
    print("Feature GPUs:", gpu_ids if not args.no_data_parallel else [args.gpu_device])
    print("Class count:", cfg["class_num"])
    print("Feature variant:", cfg["feature_variant"])

    return feature, head, device


def load_test_checkpoints(feature, head, cfg, device):
    feature_path = cfg["feature_ckpt"]
    head_path = cfg["head_ckpt"]

    if not os.path.exists(feature_path):
        raise FileNotFoundError(feature_path)
    if not os.path.exists(head_path):
        raise FileNotFoundError(head_path)

    feature_state = torch.load(
        feature_path,
        map_location=device,
    )
    head_state = torch.load(
        head_path,
        map_location=device,
    )

    feature.load_state_dict(
        feature_state,
        strict=True,
    )
    head.load_state_dict(
        head_state,
        strict=True,
    )

    print("Loaded feature checkpoint:", feature_path)
    print("Loaded head checkpoint:", head_path)


def main():
    args = parse_args()
    cfg = resolve_config(args)

    setup_seed(args.random_seed)

    print("=" * 80)
    print("Dataset:", args.dataset)
    print("Run mode:", args.run_mode)
    print("Train:", cfg["train_read_path"])
    print("Val:", cfg["val_read_path"])
    print("Test:", cfg["test_read_path"])
    print("Results:", cfg["results_dir"])
    print("=" * 80)

    train_loader, val_loader, test_loader = build_loaders(
        cfg,
        args,
    )

    feature, head, device = build_models(
        cfg,
        args,
    )

    if args.run_mode == "train":
        # This training function:
        #   1) trains,
        #   2) selects best checkpoint by validation accuracy,
        #   3) reloads the best checkpoint,
        #   4) tests and exports results.
        testing_result = training_sefmic_parallel(
            mil_feature=feature,
            mil_head=head,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            lr_fn="vit",
            epoch=args.epochs,
            gpu_device=args.gpu_device,
            weight_path=cfg["feature_ckpt"],
            num_class=cfg["class_num"],
            bags_len=args.bags_len,
            batch_size=args.batch_size,
            weight_head_path=cfg["head_ckpt"],
            input_len=args.input_len,
            lambda_scmfc=args.lambda_scmfc,
            lambda_imc=args.lambda_imc,
            lambda_pdp=args.lambda_pdp,
            pdp_warmup_epochs=args.pdp_warmup_epochs,
            pdp_interval=args.pdp_interval,
            results_dir=cfg["results_dir"],
        )
        print("Final test result:", testing_result)

    elif args.run_mode == "test":
        load_test_checkpoints(
            feature,
            head,
            cfg,
            device,
        )

        testing_result = testing_sefmic_parallel(
            mil_feature=feature,
            mil_head=head,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            data_parallel=not args.no_data_parallel,
            gpu_device=args.gpu_device,
            num_class=cfg["class_num"],
            batch_size=args.batch_size,
            input_len=args.input_len,
            bags_len=args.bags_len,
            results_dir=cfg["results_dir"],
            export_results=True,
        )
        print("Test result:", testing_result)


if __name__ == "__main__":
    main()
