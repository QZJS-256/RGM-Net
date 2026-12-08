#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BRACS_MT experiment driver for:
  - 7 component ablations
  - parameter sensitivity
  - test/export for analysis

This driver is intentionally built on top of the existing project modules:
  Models/SefMIC_model_modules_scMFC_1027.py
  Utils/training_testing_for_SefMIC_scMFC_1027.py

It does NOT change the core hard-SefMIC / auxiliary-scMFC structure.

Ablation definitions
--------------------
A0_Baseline:
    Swin + mean pooling + classifier; all auxiliary losses = 0.
A1_SefMIC:
    SefMIC only; scMFC loss off; IMC fusion/loss off; PDP off.
A2_SefMIC_scMFC:
    SefMIC + scMFC loss; IMC fusion/loss off; PDP off.
A3_IMC_Mean:
    SefMIC + scMFC + IMC selection/fusion using cluster mean encoder;
    IMC consistency loss off; PDP off.
A4_IMC_GRU:
    SefMIC + scMFC + GRU cluster encoder + IMC selection/fusion;
    IMC consistency loss off; PDP off.
A5_IMC_Loss:
    A4 + IMC consistency loss; PDP off.
A6_Full:
    Full SefMIC + scMFC + GRU/IMC + PDP.

Important:
  The project has confirmed val_loader == test_loader for these experiments.
"""

import argparse
import os
import random
import types
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.parallel import DataParallel
from torch.utils.data import DataLoader

from Models.SwinT_models.models.swin_transformer import SwinTransformer
from Models.SefMIC_model_modules_scMFC_1027 import (
    SefMIC_Feature_Parallel_Kidney,
    SefMIC_Head_Parallel,
)
from Utils.training_testing_for_SefMIC_scMFC_1027 import (
    training_sefmic_parallel,
    testing_sefmic_parallel,
)
from Utils.Setup_Seed import setup_seed
from Utils.Read_MIL_Datasets import Read_MIL_Datasets


ABLATION_PRESETS = {
    "A0_Baseline": {
        "baseline": True,
        "cluster_encoder_type": "none",
        "lambda_scmfc": 0.0,
        "lambda_imc": 0.0,
        "lambda_pdp": 0.0,
        "fusion_gamma": 0.0,
        "pdp_interval": 0,
    },
    "A1_SefMIC": {
        "baseline": False,
        "cluster_encoder_type": "gru",
        "lambda_scmfc": 0.0,
        "lambda_imc": 0.0,
        "lambda_pdp": 0.0,
        "fusion_gamma": 0.0,
        "pdp_interval": 0,
    },
    "A2_SefMIC_scMFC": {
        "baseline": False,
        "cluster_encoder_type": "gru",
        "lambda_scmfc": 0.1,
        "lambda_imc": 0.0,
        "lambda_pdp": 0.0,
        "fusion_gamma": 0.0,
        "pdp_interval": 0,
    },
    "A3_IMC_Mean": {
        "baseline": False,
        "cluster_encoder_type": "mean",
        "lambda_scmfc": 0.1,
        "lambda_imc": 0.0,
        "lambda_pdp": 0.0,
        "fusion_gamma": 0.3,
        "pdp_interval": 0,
    },
    "A4_IMC_GRU": {
        "baseline": False,
        "cluster_encoder_type": "gru",
        "lambda_scmfc": 0.1,
        "lambda_imc": 0.0,
        "lambda_pdp": 0.0,
        "fusion_gamma": 0.3,
        "pdp_interval": 0,
    },
    "A5_IMC_Loss": {
        "baseline": False,
        "cluster_encoder_type": "gru",
        "lambda_scmfc": 0.1,
        "lambda_imc": 0.1,
        "lambda_pdp": 0.0,
        "fusion_gamma": 0.3,
        "pdp_interval": 0,
    },
    "A6_Full": {
        "baseline": False,
        "cluster_encoder_type": "gru",
        "lambda_scmfc": 0.1,
        "lambda_imc": 0.1,
        "lambda_pdp": 0.01,
        "fusion_gamma": 0.3,
        "pdp_interval": 2,
    },
}


class BaselineAblationHead(nn.Module):
    """
    Swin instance features -> mean pooling -> classifier.

    Returns the same 7-item interface expected by the existing
    training/testing functions, so the baseline can share the exact
    same optimizer/checkpoint/testing pipeline as the full model.
    """

    def __init__(self, base_model, class_num=2, feature_dim=768):
        super().__init__()
        self.head = base_model.head
        self.class_num = int(class_num)
        self.feature_dim = int(feature_dim)

        # Export code expects cluster_heads to exist. They are NOT used for
        # baseline prediction/training.
        self.cluster_heads = nn.ModuleList([
            nn.Linear(feature_dim, class_num)
            for _ in range(3)
        ])

    def _details(self, x, logits):
        device = x.device
        dtype = x.dtype
        n = x.shape[0]
        global_feature = x.mean(dim=0)
        cluster_logits = torch.zeros(
            (3, self.class_num), device=device, dtype=dtype
        )
        return {
            "raw_instance_features": x,
            "enhanced_instance_features": x,
            "pre_fusion_instance_features": x,
            "hard_cluster_id": torch.full(
                (n,), -1, device=device, dtype=torch.long
            ),
            "soft_q": torch.zeros(
                (n, 3), device=device, dtype=dtype
            ),
            "soft_cluster_id": torch.full(
                (n,), -1, device=device, dtype=torch.long
            ),
            "cluster_sizes": torch.zeros(
                3, device=device, dtype=torch.long
            ),
            "cluster_features": torch.zeros(
                (3, self.feature_dim), device=device, dtype=dtype
            ),
            "cluster_logits": cluster_logits,
            "cluster_probs": torch.softmax(cluster_logits, dim=-1),
            "cluster_distances": torch.zeros(
                3, device=device, dtype=dtype
            ),
            "cluster_weights": torch.full(
                (3,), 1.0 / 3.0, device=device, dtype=dtype
            ),
            "global_feature": global_feature,
            "global_logits": logits.squeeze(0),
            "global_probs": torch.softmax(logits.squeeze(0), dim=-1),
            "fused_feature": global_feature,
            "final_logits": logits.squeeze(0),
            "final_probs": torch.softmax(logits.squeeze(0), dim=-1),
            "selected_cluster_id": torch.tensor(
                -1, device=device, dtype=torch.long
            ),
            "pdp_details": None,
        }

    def forward(
        self,
        x,
        enable_pdp=False,
        return_details=False,
        export_pdp=False,
    ):
        if x.ndim != 2:
            raise ValueError(
                f"Baseline expects [N,D], got {tuple(x.shape)}"
            )
        logits = self.head(x.mean(dim=0, keepdim=True))
        zero = x.new_zeros(())
        weights = torch.full(
            (3,), 1.0 / 3.0, device=x.device, dtype=x.dtype
        )
        outputs = (
            logits,
            zero,  # min_dis
            zero,  # non_min_dis
            zero,  # scMFC loss
            zero,  # IMC loss
            zero,  # PDP loss
            weights,
        )
        if return_details:
            return outputs + (self._details(x, logits),)
        return outputs


def _mean_cluster_encoder(self, cluster_x, k):
    """A3: replace the GRU representation with cluster mean pooling."""
    if cluster_x.ndim != 2 or cluster_x.shape[0] == 0:
        raise ValueError(
            f"Mean cluster encoder expects non-empty [N,D], got {tuple(cluster_x.shape)}"
        )
    z = cluster_x.mean(dim=0, keepdim=True)
    return z, self.cluster_heads[k](z)


def worker_init_fn(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def parse_args():
    p = argparse.ArgumentParser(
        description="BRACS_MT ablation/sensitivity experiment driver"
    )

    p.add_argument(
        "--ablation",
        type=str,
        default="A6_Full",
        choices=list(ABLATION_PRESETS.keys()),
    )
    p.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Output subdirectory. Defaults to --ablation.",
    )
    p.add_argument(
        "--run_mode",
        type=str,
        default="train",
        choices=["train", "test"],
    )

    # BRACS_MT confirmed paths.
    p.add_argument(
        "--train_read_path",
        type=str,
        default="/data/user/Data/BRACS_MT_RA82_RD42/Train",
    )
    p.add_argument(
        "--test_read_path",
        type=str,
        default="/data/user/Data/BRACS_MT_RA82_RD42/Test",
    )
    p.add_argument(
        "--val_read_path",
        type=str,
        default="/data/user/Data/BRACS_MT_RA82_RD42/Test",
    )

    p.add_argument("--class_num", type=int, default=2)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--bags_len", type=int, default=2000)
    p.add_argument("--input_len", type=int, default=500)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--num_workers", type=int, default=16)
    p.add_argument("--worker_time_out", type=int, default=0)
    p.add_argument("--random_seed", type=int, default=1)

    p.add_argument("--gpu_device", type=int, default=0)
    p.add_argument(
        "--parallel_gpu_ids",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3],
    )
    p.add_argument(
        "--no_data_parallel",
        action="store_true",
    )

    # Model defaults.
    p.add_argument("--cluster_encoder_layers", type=int, default=1)
    p.add_argument("--cluster_encoder_dropout", type=float, default=0.0)

    # Optional overrides for sensitivity experiments.
    # None means: use the selected ablation preset.
    p.add_argument("--lambda_scmfc", type=float, default=None)
    p.add_argument("--lambda_imc", type=float, default=None)
    p.add_argument("--lambda_pdp", type=float, default=None)
    p.add_argument("--fusion_gamma", type=float, default=None)
    p.add_argument("--pdp_interval", type=int, default=None)
    p.add_argument(
        "--cluster_encoder_type",
        choices=["gru", "mean"],
        default=None,
    )

    p.add_argument("--imc_temperature", type=float, default=2.0)
    p.add_argument("--selection_temperature", type=float, default=1.0)
    p.add_argument("--pdp_steps", type=int, default=10)
    p.add_argument("--pdp_topk", type=int, default=64)
    p.add_argument("--pdp_warmup_epochs", type=int, default=5)
    p.add_argument("--dis_rate_lamda", type=float, default=0.1)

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


def resolve_experiment(args):
    cfg = dict(ABLATION_PRESETS[args.ablation])

    for key in [
        "lambda_scmfc",
        "lambda_imc",
        "lambda_pdp",
        "fusion_gamma",
        "pdp_interval",
        "cluster_encoder_type",
    ]:
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value

    exp_name = args.experiment_name or args.ablation

    result_dir = (
        Path(args.results_root)
        / "Ablation"
        / "BRACS_MT"
        / exp_name
        / f"seed_{args.random_seed}"
    )
    ckpt_dir = result_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cfg.update({
        "experiment_name": exp_name,
        "results_dir": str(result_dir),
        "feature_ckpt": str(
            ckpt_dir / "SefMIC_Feature_BRACS_MT.pth"
        ),
        "head_ckpt": str(
            ckpt_dir / "SefMIC_Head_BRACS_MT.pth"
        ),
    })
    return cfg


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
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint["model"]

    for key in list(state_dict.keys()):
        if (
            "relative_position_index" in key
            or "relative_coords_table" in key
            or "attn_mask" in key
        ):
            del state_dict[key]

    current_state = swin.state_dict()

    for key in list(state_dict.keys()):
        if "relative_position_bias_table" not in key:
            continue
        if key not in current_state:
            continue

        pretrained = state_dict[key]
        current = current_state[key]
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
            state_dict[key] = (
                resized.view(nH2, L2).permute(1, 0)
            )

    for key in list(state_dict.keys()):
        if "absolute_pos_embed" not in key:
            continue
        if key not in current_state:
            continue

        pretrained = state_dict[key]
        current = current_state[key]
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

    # Downstream head is task-specific (2 classes for BRACS_MT).
    state_dict.pop("head.weight", None)
    state_dict.pop("head.bias", None)

    info = swin.load_state_dict(state_dict, strict=False)
    nn.init.trunc_normal_(swin.head.weight, std=0.02)
    if swin.head.bias is not None:
        nn.init.constant_(swin.head.bias, 0.0)

    print("Swin pretrained load info:", info)


def build_loaders(args):
    train_data = Read_MIL_Datasets(
        read_path=args.train_read_path,
        img_size=[args.img_size, args.img_size],
        bags_len=args.bags_len,
    )
    val_data = Read_MIL_Datasets(
        read_path=args.val_read_path,
        img_size=[args.img_size, args.img_size],
        bags_len=args.bags_len,
    )
    test_data = Read_MIL_Datasets(
        read_path=args.test_read_path,
        img_size=[args.img_size, args.img_size],
        bags_len=args.bags_len,
    )

    generator = torch.Generator()
    generator.manual_seed(args.random_seed)

    common = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        timeout=args.worker_time_out,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=worker_init_fn,
    )

    train_loader = DataLoader(
        train_data,
        shuffle=True,
        generator=generator,
        **common,
    )
    val_loader = DataLoader(
        val_data,
        shuffle=False,
        **common,
    )
    test_loader = DataLoader(
        test_data,
        shuffle=False,
        **common,
    )

    return train_loader, val_loader, test_loader


def build_models(args, cfg):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required by the current SefMIC training pipeline."
        )

    gpu_ids = list(args.parallel_gpu_ids)
    if args.gpu_device in gpu_ids:
        gpu_ids = [args.gpu_device] + [
            x for x in gpu_ids if x != args.gpu_device
        ]
    else:
        gpu_ids = [args.gpu_device] + gpu_ids

    torch.cuda.set_device(args.gpu_device)
    device = torch.device(f"cuda:{args.gpu_device}")

    swin = build_swin(
        class_num=args.class_num,
        img_size=args.img_size,
    )
    load_swin_pretrained(
        swin,
        args.pretrained_weights_path,
    )

    feature = SefMIC_Feature_Parallel_Kidney(
        base_model=swin
    )

    if cfg["baseline"]:
        head = BaselineAblationHead(
            base_model=swin,
            class_num=args.class_num,
            feature_dim=768,
        )
    else:
        head = SefMIC_Head_Parallel(
            base_model=swin,
            class_num=args.class_num,
            dis_rate_lamda=args.dis_rate_lamda,
            feature_dim=768,
            cluster_encoder_layers=args.cluster_encoder_layers,
            cluster_encoder_dropout=args.cluster_encoder_dropout,
            imc_temperature=args.imc_temperature,
            selection_temperature=args.selection_temperature,
            fusion_gamma=cfg["fusion_gamma"],
            pdp_steps=args.pdp_steps,
            pdp_topk=args.pdp_topk,
        )

        if cfg["cluster_encoder_type"] == "mean":
            head._encode_cluster = types.MethodType(
                _mean_cluster_encoder,
                head,
            )

    feature = feature.to(device)
    head = head.to(device)

    if (not args.no_data_parallel) and len(gpu_ids) > 1:
        feature = DataParallel(
            feature,
            device_ids=gpu_ids,
            output_device=args.gpu_device,
        )

    return feature, head, device


def print_config(args, cfg):
    print("=" * 78)
    print("Dataset               : BRACS_MT")
    print("Experiment            :", cfg["experiment_name"])
    print("Ablation preset       :", args.ablation)
    print("Seed                  :", args.random_seed)
    print("Class count           :", args.class_num)
    print("Cluster encoder       :", cfg["cluster_encoder_type"])
    print("lambda_scmfc          :", cfg["lambda_scmfc"])
    print("lambda_imc            :", cfg["lambda_imc"])
    print("lambda_pdp            :", cfg["lambda_pdp"])
    print("fusion_gamma          :", cfg["fusion_gamma"])
    print("IMC temperature       :", args.imc_temperature)
    print("Selection temperature :", args.selection_temperature)
    print("PDP top-k             :", args.pdp_topk)
    print("PDP steps             :", args.pdp_steps)
    print("PDP interval          :", cfg["pdp_interval"])
    print("Results               :", cfg["results_dir"])
    print("=" * 78)


def main():
    args = parse_args()
    cfg = resolve_experiment(args)

    setup_seed(args.random_seed)
    print_config(args, cfg)

    train_loader, val_loader, test_loader = build_loaders(args)
    feature, head, device = build_models(args, cfg)

    if args.run_mode == "train":
        result = training_sefmic_parallel(
            mil_feature=feature,
            mil_head=head,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            lr_fn="vit",
            epoch=args.epochs,
            gpu_device=args.gpu_device,
            weight_path=cfg["feature_ckpt"],
            weight_head_path=cfg["head_ckpt"],
            num_class=args.class_num,
            bags_len=args.bags_len,
            batch_size=args.batch_size,
            input_len=args.input_len,
            lambda_scmfc=cfg["lambda_scmfc"],
            lambda_imc=cfg["lambda_imc"],
            lambda_pdp=cfg["lambda_pdp"],
            pdp_warmup_epochs=args.pdp_warmup_epochs,
            pdp_interval=cfg["pdp_interval"],
            results_dir=cfg["results_dir"],
        )
        print("Training/testing finished:", result)
        return

    # test mode
    if not os.path.exists(cfg["feature_ckpt"]):
        raise FileNotFoundError(cfg["feature_ckpt"])
    if not os.path.exists(cfg["head_ckpt"]):
        raise FileNotFoundError(cfg["head_ckpt"])

    feature.load_state_dict(
        torch.load(cfg["feature_ckpt"], map_location=device),
        strict=True,
    )
    head.load_state_dict(
        torch.load(cfg["head_ckpt"], map_location=device),
        strict=True,
    )

    result = testing_sefmic_parallel(
        mil_feature=feature,
        mil_head=head,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        data_parallel=not args.no_data_parallel,
        gpu_device=args.gpu_device,
        num_class=args.class_num,
        batch_size=args.batch_size,
        input_len=args.input_len,
        bags_len=args.bags_len,
        results_dir=cfg["results_dir"],
        export_results=True,
    )
    print("Testing/export finished:", result)


if __name__ == "__main__":
    main()
