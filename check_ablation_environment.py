#!/usr/bin/env python3
"""Quick preflight check before launching long ablation runs."""
from pathlib import Path
import importlib
import os
import sys

DATA_PATHS = [
    "/data/user/Data/Yale_HER2_cohort/Train",
    "/data/user/Data/Yale_HER2_cohort/Test",
    "/data/user/Data/82_Ovarian_Bev_RA82_RD42ZH/Train",
    "/data/user/Data/82_Ovarian_Bev_RA82_RD42ZH/Test",
    "/data/user/Weights/SwinT/swin_tiny_patch4_window7_224_22k.pth",
]
MODULES = [
    "torch",
    "numpy",
    "pandas",
    "sklearn",
    "Models.SwinT_models.models.swin_transformer",
    "Models.SefMIC_model_modules_GMVAE_ablation",
    "Utils.Read_MIL_Datasets",
    "Utils.training_testing_for_SefMIC_ablation",
]


def main():
    ok = True
    print("Python:", sys.version)
    for module in MODULES:
        try:
            importlib.import_module(module)
            print(f"[OK] import {module}")
        except Exception as exc:
            ok = False
            print(f"[FAIL] import {module}: {exc}")
    try:
        import torch
        print("CUDA available:", torch.cuda.is_available())
        print("GPU count:", torch.cuda.device_count())
        for idx in range(torch.cuda.device_count()):
            print(f"  GPU {idx}: {torch.cuda.get_device_name(idx)}")
        if not torch.cuda.is_available():
            ok = False
    except Exception:
        pass

    for value in DATA_PATHS:
        exists = os.path.exists(value)
        print(f"[{'OK' if exists else 'FAIL'}] {value}")
        ok = ok and exists

    print("\nPreflight:", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
