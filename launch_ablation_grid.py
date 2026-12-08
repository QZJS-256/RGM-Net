#!/usr/bin/env python3
"""Sequential launcher for the full CPGNet ablation grid.

The default grid is 2 datasets x 7 core variants x 5 random seeds.
Use --variants or --seeds to run a smaller subset first.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List


CORE_VARIANTS = [
    "base_mil",
    "hard_center",
    "wo_target_guidance",
    "wo_distance_reweight",
    "wo_distance_loss",
    "wo_entropy_reg",
    "full",
]
ALL_VARIANTS = CORE_VARIANTS[:-1] + ["wo_distance_module", "full"]
DATASET_NAMES = {
    "yale": "Yale_HER2_cohort",
    "ovarian": "Ovarian_Bev",
}


def csv_list(text: str) -> List[str]:
    return [v.strip() for v in text.split(",") if v.strip()]


def int_list(text: str) -> List[int]:
    return [int(v) for v in csv_list(text)]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Launch CPGNet ablation experiments")
    p.add_argument("--datasets", type=csv_list, default=["yale", "ovarian"])
    p.add_argument("--variants", type=csv_list, default=CORE_VARIANTS)
    p.add_argument("--seeds", type=int_list, default=[1, 7, 21, 42, 84])
    p.add_argument("--gpu_ids", type=str, default="0,1,2")
    p.add_argument("--results_root", type=str, default="/data/user/SefMIC_Public2/Ablation_Results")
    p.add_argument("--python", type=str, default=sys.executable)
    p.add_argument("--runner", type=str, default=str(Path(__file__).with_name("run_ablation_experiment.py")))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--gmvae_k", type=int, default=2)
    p.add_argument("--extra_args", type=str, default="", help="Extra arguments passed verbatim to each run")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--rerun_completed", action="store_true")
    p.add_argument("--stop_on_error", action="store_true")
    p.add_argument("--no_aggregate", action="store_true")
    return p


def completed(results_root: Path, dataset: str, variant: str, seed: int) -> bool:
    status_path = results_root / DATASET_NAMES[dataset] / variant / f"seed_{seed}" / "status.json"
    if not status_path.exists():
        return False
    try:
        return json.loads(status_path.read_text(encoding="utf-8")).get("status") == "completed"
    except Exception:
        return False


def main() -> int:
    args = parser().parse_args()
    for dataset in args.datasets:
        if dataset not in DATASET_NAMES:
            raise ValueError(f"Unknown dataset {dataset!r}; choose from {sorted(DATASET_NAMES)}")
    for variant in args.variants:
        if variant not in ALL_VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; choose from {ALL_VARIANTS}")

    results_root = Path(args.results_root)
    launcher_log = results_root / "launcher.log"
    results_root.mkdir(parents=True, exist_ok=True)

    jobs = [(d, v, s) for d in args.datasets for v in args.variants for s in args.seeds]
    failures = []
    with launcher_log.open("a", encoding="utf-8", buffering=1) as log:
        log.write(f"\n[{datetime.now().isoformat(timespec='seconds')}] Launching {len(jobs)} jobs\n")
        for index, (dataset, variant, seed) in enumerate(jobs, start=1):
            if not args.rerun_completed and completed(results_root, dataset, variant, seed):
                message = f"[{index}/{len(jobs)}] SKIP completed: {dataset}/{variant}/seed_{seed}"
                print(message)
                log.write(message + "\n")
                continue

            cmd = [
                args.python,
                args.runner,
                "--dataset", dataset,
                "--variant", variant,
                "--seed", str(seed),
                "--mode", "train_test",
                "--gpu_ids", args.gpu_ids,
                "--results_root", args.results_root,
                "--epochs", str(args.epochs),
                "--gmvae_k", str(args.gmvae_k),
                "--skip_if_completed",
            ]
            if args.extra_args:
                cmd.extend(shlex.split(args.extra_args))

            message = f"[{index}/{len(jobs)}] RUN: {shlex.join(cmd)}"
            print(message)
            log.write(message + "\n")
            if args.dry_run:
                continue

            result = subprocess.run(cmd)
            if result.returncode != 0:
                failure = {
                    "dataset": dataset,
                    "variant": variant,
                    "seed": seed,
                    "returncode": result.returncode,
                }
                failures.append(failure)
                log.write(f"FAILED: {failure}\n")
                if args.stop_on_error:
                    break

        if not args.no_aggregate and not args.dry_run:
            aggregate_script = Path(args.runner).with_name("aggregate_ablation_results.py")
            aggregate_cmd = [args.python, str(aggregate_script), "--results_root", args.results_root]
            print("Aggregate:", shlex.join(aggregate_cmd))
            log.write("Aggregate: " + shlex.join(aggregate_cmd) + "\n")
            subprocess.run(aggregate_cmd)

        log.write(f"Finished with {len(failures)} failed jobs.\n")

    if failures:
        failure_path = results_root / "launcher_failures.json"
        failure_path.write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"There were {len(failures)} failed jobs; see {failure_path}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
