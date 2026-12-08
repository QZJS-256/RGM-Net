#!/usr/bin/env python3
"""Launch CPGNet parameter-sensitivity experiments for K, entropy, distance scale, and target count."""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(description="CPGNet sensitivity launcher")
    p.add_argument("--dataset", choices=["yale", "ovarian"], default="yale")
    p.add_argument("--seeds", type=str, default="1,7,21,42,84")
    p.add_argument("--gpu_ids", type=str, default="0,1,2")
    p.add_argument("--results_root", type=str, default="/data/user/SefMIC_Public2/Ablation_Results_Sensitivity")
    p.add_argument("--python", type=str, default=sys.executable)
    p.add_argument("--runner", type=str, default=str(Path(__file__).with_name("run_ablation_experiment.py")))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--dry_run", action="store_true")
    return p


def main():
    args = parser().parse_args()
    seeds = [int(v.strip()) for v in args.seeds.split(",") if v.strip()]
    settings = []
    for k in [1, 2, 3, 4]:
        settings.append((f"K{k}", ["--gmvae_k", str(k)]))
    for weight in [0.0, 0.001, 0.01, 0.1]:
        tag = str(weight).replace(".", "p")
        settings.append((f"Entropy_{tag}", ["--entropy_weight_override", str(weight)]))
    for scale in [0.0, 0.05, 0.1, 0.2]:
        tag = str(scale).replace(".", "p")
        settings.append((f"DistanceScale_{tag}", ["--distance_scale", str(scale)]))
    for target_n in [1, 3, 5, 10]:
        settings.append((f"TargetN_{target_n}", ["--non_cluster_len", str(target_n)]))

    total = len(settings) * len(seeds)
    idx = 0
    for tag, extra in settings:
        for seed in seeds:
            idx += 1
            cmd = [
                args.python,
                args.runner,
                "--dataset", args.dataset,
                "--variant", "full",
                "--seed", str(seed),
                "--run_tag", tag,
                "--mode", "train_test",
                "--gpu_ids", args.gpu_ids,
                "--results_root", args.results_root,
                "--epochs", str(args.epochs),
                "--skip_if_completed",
                *extra,
            ]
            print(f"[{idx}/{total}] {shlex.join(cmd)}")
            if not args.dry_run:
                result = subprocess.run(cmd)
                if result.returncode != 0:
                    print(f"FAILED: {tag}, seed={seed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
