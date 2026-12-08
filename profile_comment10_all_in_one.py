#!/usr/bin/env python3
"""
All-in-one computational profiling for Reviewer 1 Comment 10.

Run from /data/user/SefMIC_Public_RGM.

Outputs:
  Comment10_Profile_Summary.json
  Comment10_WSI_Profile.csv
  Comment10_BagSize_Scaling.csv
  Comment10_TableIII.csv

The timing starts only after a WSI bag has been returned by the DataLoader,
therefore initial WSI reading / patch preprocessing is excluded.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import time
import types
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.parallel import DataParallel
from torch.utils.data import DataLoader

from Models.SwinT_models.models.swin_transformer import SwinTransformer
from Models.SefMIC_model_modules_RGM import (
    SefMIC_Feature_Parallel_Kidney,
    SefMIC_Head_Parallel,
)
from Utils.Read_MIL_Datasets import Read_MIL_Datasets


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-path", default="/data/user/Data/HiESD_S82_R42/Train")
    p.add_argument("--test-path", default="/data/user/Data/HiESD_S82_R42/Test")
    p.add_argument(
        "--feature-ckpt",
        default="/data/user/Results/HiESD_Comment10_Computational_2GPU/"
                "HiESD_RGM_Comment10_2GPU_feature.pth",
    )
    p.add_argument(
        "--head-ckpt",
        default="/data/user/Results/HiESD_Comment10_Computational_2GPU/"
                "HiESD_RGM_Comment10_2GPU_head.pth",
    )
    p.add_argument(
        "--history-csv",
        default="/data/user/Results/HiESD_Comment10_Computational_2GPU/"
                "HiESD_RGM_Comment10_2GPU_training_history.csv",
    )
    p.add_argument(
        "--output-dir",
        default="/data/user/Results/HiESD_Comment10_Computational_2GPU/profiling",
    )
    p.add_argument(
        "--pretrained-swin",
        default="/data/user/Weights/SwinT/swin_tiny_patch4_window7_224_22k.pth",
    )

    # Must match the completed Comment 10 training run.
    p.add_argument("--bags-len", type=int, default=2000)
    p.add_argument("--input-len", type=int, default=128)
    p.add_argument("--cluster-num", type=int, default=2)
    p.add_argument("--non-cluster-len", type=int, default=5)
    p.add_argument("--class-num", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--gpu-ids", type=int, nargs="+", default=[0, 1])
    p.add_argument(
        "--bag-sizes",
        type=int,
        nargs="+",
        default=[250, 500, 1000, 1500, 2000],
    )
    p.add_argument(
        "--amp-training",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use AMP for the one-step training-memory profile. "
             "Keep enabled if the successful training run used AMP.",
    )
    return p.parse_args()


def load_state(model: nn.Module, path: str):
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    clean = {}
    target = model.state_dict()
    for key, value in state.items():
        key = key[7:] if key.startswith("module.") else key
        if (
            key.endswith("sef_cluster_block.inst_adapt_w")
            and key in target
            and value.ndim == 2
            and target[key].ndim == 1
        ):
            value = torch.diagonal(value)
        clean[key] = value
    model.load_state_dict(clean, strict=True)


def build_models(args, device):
    swin = SwinTransformer(
        img_size=224,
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

    feature = SefMIC_Feature_Parallel_Kidney(
        base_model=swin,
        use_leg=True,
        leg_stage=1,
        leg_drop_path=0.1,
        leg_mlp_ratio=2.0,
        leg_lightweight=True,
        leg_learnable_filter=False,
        leg_mode="parallel",
        leg_fusion="concat",
    )
    head = SefMIC_Head_Parallel(
        base_model=swin,
        class_num=args.class_num,
        batch_size=1,
        bags_len=args.bags_len,
        non_cluster_len=args.non_cluster_len,
        dis_rate_lamda=0.01,
        cluster_num=args.cluster_num,
        sparsity_lambda=1e-4,
    )

    load_state(feature, args.feature_ckpt)
    load_state(head, args.head_ckpt)

    feature = feature.to(device)
    head = head.to(device)

    if len(args.gpu_ids) >= 2:
        feature = DataParallel(
            feature,
            device_ids=args.gpu_ids,
            output_device=args.gpu_ids[0],
        )

    return feature, head


def unwrap(model):
    return model.module if isinstance(model, DataParallel) else model


def count_parameters(feature, head):
    total = sum(p.numel() for p in feature.parameters()) + sum(
        p.numel() for p in head.parameters()
    )
    trainable = sum(p.numel() for p in feature.parameters() if p.requires_grad) + sum(
        p.numel() for p in head.parameters() if p.requires_grad
    )
    return total, trainable


def make_loader(path, bags_len, num_workers, shuffle=False):
    ds = Read_MIL_Datasets(
        read_path=path,
        img_size=[224, 224],
        bags_len=bags_len,
    )
    return DataLoader(
        ds,
        batch_size=1,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )


def get_bag_and_label(batch):
    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise RuntimeError("Unexpected dataset batch format.")
    bags, labels = batch[0], batch[1]
    if torch.is_tensor(bags):
        if bags.ndim == 5:
            bag = bags[0]
        elif bags.ndim == 4:
            bag = bags
        else:
            raise RuntimeError(f"Unexpected bag shape: {tuple(bags.shape)}")
    else:
        bag = list(bags)[0]
    return bag, labels


def sync_all(gpu_ids):
    for gid in gpu_ids:
        with torch.cuda.device(gid):
            torch.cuda.synchronize()


def reset_peaks(gpu_ids):
    sync_all(gpu_ids)
    for gid in gpu_ids:
        with torch.cuda.device(gid):
            torch.cuda.reset_peak_memory_stats(gid)


def read_peaks(gpu_ids):
    sync_all(gpu_ids)
    alloc = []
    reserved = []
    for gid in gpu_ids:
        with torch.cuda.device(gid):
            alloc.append(torch.cuda.max_memory_allocated(gid) / (1024 ** 3))
            reserved.append(torch.cuda.max_memory_reserved(gid) / (1024 ** 3))
    return alloc, reserved


def extract_features(feature, bag, input_len, device, epoch_index=0):
    chunks = []
    for chunk in torch.split(bag, input_len, dim=0):
        chunks.append(
            feature(chunk.to(device, non_blocking=True), epoch_index)
        )
    return torch.cat(chunks, dim=0)


def instrument_cluster_iterations(head):
    """
    Replace only Sef_Cluster.forward with behavior-equivalent code that records
    the actual number of clustering iterations used by each forward pass.
    """
    cluster = head.sef_cluster_block

    def counted_forward(self, x):
        if x.ndim != 2:
            raise ValueError(f"Sef_Cluster expects [N,D], got {tuple(x.shape)}.")
        if x.shape[1] != self.feature_lens:
            raise ValueError(
                f"Expected feature dimension {self.feature_lens}, got {x.shape[1]}."
            )

        assigned = {str(i): [] for i in range(self.k_nums)}
        self.last_num_iterations = 0
        if x.shape[0] == 0:
            return assigned

        k_eff = min(self.k_nums, x.shape[0])
        with torch.no_grad():
            centres = self._initial_centres(x.detach(), k_eff)
            previous_assignment = None

            for _ in range(self.train_iters):
                self.last_num_iterations += 1
                distances = self._distance_matrix(x.detach(), centres)
                assignment = distances.argmin(dim=1)

                if (
                    previous_assignment is not None
                    and torch.equal(assignment, previous_assignment)
                ):
                    break

                previous_assignment = assignment
                new_centres = []
                for cluster_id in range(k_eff):
                    mask = assignment == cluster_id
                    if mask.any():
                        new_centres.append(x.detach()[mask].mean(dim=0))
                    else:
                        new_centres.append(centres[cluster_id])
                centres = torch.stack(new_centres, dim=0)

            for cluster_id in range(k_eff):
                indices = torch.nonzero(
                    assignment == cluster_id, as_tuple=False
                ).flatten()
                assigned[str(cluster_id)] = indices.cpu().tolist()

        return assigned

    cluster.forward = types.MethodType(counted_forward, cluster)
    cluster.last_num_iterations = 0
    return cluster


def forward_one(feature, head, bag, input_len, device):
    feats = extract_features(feature, bag, input_len, device, epoch_index=0)
    logits, min_dis, non_min_dis = head(feats)
    return logits, min_dis, non_min_dis


def profile_patch_flops(feature, device):
    """
    FLOPs are reported for one 224x224 patch through the complete RGM-Net
    feature extractor (Swin-T feature path + LEG). The bag-level clustering
    cost is handled separately by empirical bag-size scaling.

    Prefer fvcore when available; otherwise use torch.profiler FLOP estimates.
    """
    model = unwrap(feature)
    model.eval()
    x = torch.randn(1, 3, 224, 224, device=device)

    try:
        from fvcore.nn import FlopCountAnalysis  # type: ignore
        with torch.inference_mode():
            flops = float(FlopCountAnalysis(model, (x,)).total())
        return flops, "fvcore.FlopsCountAnalysis"
    except Exception as e:
        fvcore_error = str(e)

    try:
        from torch.profiler import profile, ProfilerActivity
        activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
        with torch.inference_mode():
            # warm-up
            _ = model(x)
            torch.cuda.synchronize(device)
            with profile(activities=activities, with_flops=True) as prof:
                _ = model(x)
            torch.cuda.synchronize(device)
        flops = float(sum((evt.flops or 0) for evt in prof.key_averages()))
        return flops, f"torch.profiler(with_flops=True); fvcore unavailable: {fvcore_error}"
    except Exception as e:
        return float("nan"), f"FLOPs unavailable: fvcore={fvcore_error}; profiler={e}"


def profile_inference_and_scaling(
    feature,
    head,
    loader,
    bag_sizes,
    input_len,
    device,
    gpu_ids,
):
    feature.eval()
    head.eval()
    cluster = instrument_cluster_iterations(head)

    raw_rows = []
    scaling_acc = {
        n: {"latency": [], "peak_alloc": [], "peak_reserved": [], "iters": []}
        for n in bag_sizes
    }

    # One warm-up on the first bag. Data loading itself is outside the timer.
    first_batch = next(iter(loader))
    warm_bag, _ = get_bag_and_label(first_batch)
    warm_n = min(bag_sizes[0], warm_bag.shape[0])
    with torch.inference_mode():
        _ = forward_one(
            feature, head, warm_bag[:warm_n], input_len, device
        )
    sync_all(gpu_ids)

    for wsi_index, batch in enumerate(loader):
        full_bag, _ = get_bag_and_label(batch)
        available = int(full_bag.shape[0])

        for requested_n in bag_sizes:
            n = min(int(requested_n), available)
            bag = full_bag[:n]

            reset_peaks(gpu_ids)
            sync_all(gpu_ids)
            t0 = time.perf_counter()

            with torch.inference_mode():
                logits, _, _ = forward_one(
                    feature, head, bag, input_len, device
                )

            sync_all(gpu_ids)
            elapsed = time.perf_counter() - t0
            peak_alloc, peak_reserved = read_peaks(gpu_ids)
            iters = int(cluster.last_num_iterations)

            row = {
                "wsi_index": wsi_index,
                "requested_bag_size": requested_n,
                "actual_bag_size": n,
                "latency_seconds": elapsed,
                "peak_allocated_gb_max_gpu": max(peak_alloc),
                "peak_reserved_gb_max_gpu": max(peak_reserved),
                "peak_allocated_gb_gpu0": peak_alloc[0],
                "peak_reserved_gb_gpu0": peak_reserved[0],
                "clustering_iterations": iters,
                "logit0": float(logits[0, 0].detach().cpu()),
            }
            if len(peak_alloc) > 1:
                row["peak_allocated_gb_gpu1"] = peak_alloc[1]
                row["peak_reserved_gb_gpu1"] = peak_reserved[1]

            raw_rows.append(row)
            scaling_acc[requested_n]["latency"].append(elapsed)
            scaling_acc[requested_n]["peak_alloc"].append(max(peak_alloc))
            scaling_acc[requested_n]["peak_reserved"].append(max(peak_reserved))
            scaling_acc[requested_n]["iters"].append(iters)

            print(
                f"[WSI {wsi_index+1:02d}] N={n:4d} "
                f"time={elapsed:.4f}s "
                f"peak={max(peak_alloc):.3f}GB "
                f"iters={iters}"
            )

    scaling_rows = []
    for n in bag_sizes:
        d = scaling_acc[n]
        scaling_rows.append({
            "bag_size": n,
            "n_wsi": len(d["latency"]),
            "latency_mean_s": statistics.mean(d["latency"]),
            "latency_sd_s": statistics.stdev(d["latency"]) if len(d["latency"]) > 1 else 0.0,
            "peak_allocated_mean_gb": statistics.mean(d["peak_alloc"]),
            "peak_allocated_max_gb": max(d["peak_alloc"]),
            "peak_reserved_max_gb": max(d["peak_reserved"]),
            "clustering_iterations_mean": statistics.mean(d["iters"]),
            "clustering_iterations_sd": statistics.stdev(d["iters"]) if len(d["iters"]) > 1 else 0.0,
            "clustering_iterations_max": max(d["iters"]),
        })

    return raw_rows, scaling_rows


def profile_training_peak(
    feature,
    head,
    train_loader,
    input_len,
    device,
    gpu_ids,
    amp_training,
):
    """
    One representative training step only. No optimizer update is required:
    forward + loss + backward is sufficient to capture activation/gradient peak.
    """
    feature.train()
    head.train()

    batch = next(iter(train_loader))
    bag, labels = get_bag_and_label(batch)
    labels = labels.to(device, non_blocking=True).long().reshape(-1)

    for p in feature.parameters():
        p.grad = None
    for p in head.parameters():
        p.grad = None

    reset_peaks(gpu_ids)
    sync_all(gpu_ids)

    if amp_training:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits, min_dis, non_min_dis = forward_one(
                feature, head, bag, input_len, device
            )
            loss = nn.functional.cross_entropy(logits, labels)
            loss = loss + 0.1 * (min_dis - non_min_dis)
        # Scale factor reproduces AMP-style backward memory behavior without
        # requiring an optimizer step.
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        scaler.scale(loss).backward()
    else:
        logits, min_dis, non_min_dis = forward_one(
            feature, head, bag, input_len, device
        )
        loss = nn.functional.cross_entropy(logits, labels)
        loss = loss + 0.1 * (min_dis - non_min_dis)
        loss.backward()

    peak_alloc, peak_reserved = read_peaks(gpu_ids)

    # Free gradients before the remaining report generation.
    for p in feature.parameters():
        p.grad = None
    for p in head.parameters():
        p.grad = None
    feature.eval()
    head.eval()
    torch.cuda.empty_cache()

    return {
        "amp_training": bool(amp_training),
        "peak_allocated_gb_per_gpu": peak_alloc,
        "peak_reserved_gb_per_gpu": peak_reserved,
        "peak_allocated_gb_max_gpu": max(peak_alloc),
        "peak_reserved_gb_max_gpu": max(peak_reserved),
    }


def read_training_history(path):
    p = Path(path)
    if not p.is_file():
        return {}
    values = []
    with p.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            values.append(float(row["elapsed_seconds"]))
    if not values:
        return {}
    return {
        "epochs": len(values),
        "epoch_time_mean_s": statistics.mean(values),
        "epoch_time_sd_s": statistics.stdev(values) if len(values) > 1 else 0.0,
        "total_training_time_s": sum(values),
        "total_training_time_min": sum(values) / 60.0,
    }


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    seen = set()
    for row in rows:
        for k in row:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Comment 10 GPU profiling.")

    ndev = torch.cuda.device_count()
    for gid in args.gpu_ids:
        if gid < 0 or gid >= ndev:
            raise ValueError(
                f"GPU id {gid} is invalid; visible CUDA device count={ndev}."
            )
    torch.cuda.set_device(args.gpu_ids[0])
    device = torch.device(f"cuda:{args.gpu_ids[0]}")

    print("Visible GPUs:")
    for gid in args.gpu_ids:
        print(f"  cuda:{gid}: {torch.cuda.get_device_name(gid)}")

    print("\nBuilding model and loading completed-training checkpoints ...")
    feature, head = build_models(args, device)
    total_params, trainable_params = count_parameters(feature, head)
    print(f"Total parameters:     {total_params:,} ({total_params/1e6:.4f} M)")
    print(f"Trainable parameters: {trainable_params:,} ({trainable_params/1e6:.4f} M)")

    print("\nProfiling FLOPs per 224x224 patch ...")
    flops, flops_method = profile_patch_flops(feature, device)
    print(f"Patch FLOPs: {flops/1e9:.4f} G" if math.isfinite(flops) else "Patch FLOPs: unavailable")
    print(f"FLOPs method: {flops_method}")

    print("\nPreparing data loaders ...")
    test_loader = make_loader(
        args.test_path, args.bags_len, args.num_workers, shuffle=False
    )
    train_loader = make_loader(
        args.train_path, args.bags_len, args.num_workers, shuffle=False
    )

    print("\nProfiling WSI inference + bag-size scaling ...")
    raw_rows, scaling_rows = profile_inference_and_scaling(
        feature=feature,
        head=head,
        loader=test_loader,
        bag_sizes=args.bag_sizes,
        input_len=args.input_len,
        device=device,
        gpu_ids=args.gpu_ids,
    )
    write_csv(out / "Comment10_WSI_Profile.csv", raw_rows)
    write_csv(out / "Comment10_BagSize_Scaling.csv", scaling_rows)

    print("\nProfiling one representative training step for peak GPU memory ...")
    training_peak = profile_training_peak(
        feature=feature,
        head=head,
        train_loader=train_loader,
        input_len=args.input_len,
        device=device,
        gpu_ids=args.gpu_ids,
        amp_training=args.amp_training,
    )
    print(
        f"Training peak allocated: "
        f"{training_peak['peak_allocated_gb_max_gpu']:.3f} GB/GPU (max)"
    )

    training_time = read_training_history(args.history_csv)

    main_n = args.bags_len
    main_scale = next(
        (r for r in scaling_rows if int(r["bag_size"]) == main_n),
        None,
    )
    if main_scale is None:
        raise RuntimeError(
            f"Main bag size {main_n} was not included in --bag-sizes."
        )

    summary = {
        "hardware": {
            "gpus": [
                {
                    "visible_id": gid,
                    "name": torch.cuda.get_device_name(gid),
                    "total_memory_gb": torch.cuda.get_device_properties(gid).total_memory / (1024 ** 3),
                }
                for gid in args.gpu_ids
            ],
            "torch_version": torch.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "configuration": {
            "patch_resolution": [224, 224],
            "bags_len": args.bags_len,
            "input_len": args.input_len,
            "cluster_num": args.cluster_num,
            "non_cluster_len": args.non_cluster_len,
            "max_clustering_iterations": int(
                head.sef_cluster_block.train_iters
            ),
            "data_parallel_gpu_count": len(args.gpu_ids),
            "training_memory_profile_amp": bool(args.amp_training),
        },
        "parameters": {
            "total": total_params,
            "total_million": total_params / 1e6,
            "trainable": trainable_params,
            "trainable_million": trainable_params / 1e6,
        },
        "flops": {
            "per_patch": flops if math.isfinite(flops) else None,
            "per_patch_gflops": flops / 1e9 if math.isfinite(flops) else None,
            "method": flops_method,
            "scope": "224x224 patch through Swin-T feature path + LEG; bag-level clustering excluded",
        },
        "training_time": training_time,
        "training_peak_memory": training_peak,
        "inference_main_bag_size": {
            "bag_size": main_n,
            "mean_seconds_per_wsi": main_scale["latency_mean_s"],
            "sd_seconds_per_wsi": main_scale["latency_sd_s"],
            "peak_allocated_max_gb_per_gpu": main_scale["peak_allocated_max_gb"],
            "peak_reserved_max_gb_per_gpu": main_scale["peak_reserved_max_gb"],
            "clustering_iterations_mean": main_scale["clustering_iterations_mean"],
            "clustering_iterations_sd": main_scale["clustering_iterations_sd"],
            "clustering_iterations_max_observed": main_scale["clustering_iterations_max"],
            "clustering_iterations_max_allowed": int(
                head.sef_cluster_block.train_iters
            ),
        },
        "bag_size_scaling": scaling_rows,
    }

    with open(out / "Comment10_Profile_Summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    table_rows = [
        {"Metric": "Total parameters (M)", "RGM-Net": f"{total_params/1e6:.2f}"},
        {"Metric": "Trainable parameters (M)", "RGM-Net": f"{trainable_params/1e6:.2f}"},
        {
            "Metric": "FLOPs per 224x224 patch (G)",
            "RGM-Net": f"{flops/1e9:.2f}" if math.isfinite(flops) else "N/A",
        },
        {
            "Metric": "Peak GPU memory during training (GB/GPU)",
            "RGM-Net": f"{training_peak['peak_allocated_gb_max_gpu']:.2f}",
        },
        {
            "Metric": "Peak GPU memory during inference (GB/GPU)",
            "RGM-Net": f"{main_scale['peak_allocated_max_gb']:.2f}",
        },
    ]
    if training_time:
        table_rows.extend([
            {
                "Metric": "Average epoch-level runtime (s)",
                "RGM-Net": (
                    f"{training_time['epoch_time_mean_s']:.2f} "
                    f"+/- {training_time['epoch_time_sd_s']:.2f}"
                ),
            },
            {
                "Metric": "Total training time (min)",
                "RGM-Net": f"{training_time['total_training_time_min']:.2f}",
            },
        ])
    table_rows.extend([
        {
            "Metric": f"Average inference time per WSI (s; N={main_n})",
            "RGM-Net": (
                f"{main_scale['latency_mean_s']:.3f} "
                f"+/- {main_scale['latency_sd_s']:.3f}"
            ),
        },
        {
            "Metric": f"Average clustering iterations (N={main_n})",
            "RGM-Net": (
                f"{main_scale['clustering_iterations_mean']:.2f} "
                f"+/- {main_scale['clustering_iterations_sd']:.2f}"
            ),
        },
        {
            "Metric": "Maximum observed clustering iterations",
            "RGM-Net": str(main_scale["clustering_iterations_max"]),
        },
        {
            "Metric": "Maximum allowed clustering iterations",
            "RGM-Net": str(head.sef_cluster_block.train_iters),
        },
    ])
    write_csv(out / "Comment10_TableIII.csv", table_rows)

    print("\n================ FINAL COMMENT 10 SUMMARY ================")
    for row in table_rows:
        print(f"{row['Metric']:<52} {row['RGM-Net']}")
    print("==========================================================")
    print(f"\nSaved profiling outputs to: {out}")


if __name__ == "__main__":
    main()
