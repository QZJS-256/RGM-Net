# RGM-Net - Reproducibility Code

Source code accompanying the manuscript. This repository is distributed in
**anonymized form** for peer review: author names, affiliations, contact
addresses and machine-specific user names have been removed.

> **Important.** Absolute paths in the scripts (`/data/user/...`,
> `/root/autodl-tmp/...`, `/home/user/...`) are placeholders inherited from the
> original compute environment. Before running anything, point the dataset,
> checkpoint and output roots at your own locations. No pretrained weights,
> feature files or patient data are included in this repository.

## Contents

| Path | Description |
| --- | --- |
| `RGM_Net_main.py`, `Models/RGM/` | Main entry point and the proposed model |
| `Models/` | Backbones and comparison modules |
| `Utils/`, `Read_Feats_Datasets.py` | Data loading, training and testing utilities |
| `SefMIC_main_*.py`, `Baseline_main_*.py` | Experiments on each cohort |
| `Training_Testing_for_SOTA/` | Comparison methods |
| `Ablation_Scripts/` | Ablation and sensitivity study scripts |
| `Experiment_Codes_Module/` | Visualization and analysis scripts |
| `sefmic_run_scripts/` | Example run scripts |

## Environment

- Python 3.7, PyTorch + torchvision, `timm`, NumPy, SciPy, scikit-learn,
  pandas, matplotlib, OpenCV, h5py, openpyxl
- A CUDA-capable GPU is recommended
- The optional CUDA window-process kernel under
  `Models/SwinT_models/kernels/window_process/` must be compiled before use

## Configuration

Most shell scripts accept environment overrides such as `ABLATION_ROOT` and
`PYTHON_BIN`. Replace the placeholder paths with your own dataset root,
checkpoint root and interpreter path. Data and weight files are expected to be
supplied by the user; they are not distributed here.

## Datasets

The scripts reference publicly available cohorts only (e.g. CAMELYON16, BRACS,
BCNB, DHMC and HiESD-related splits). Whole-slide images, extracted features
and any cohort-specific patient information must be obtained from the original
data providers and are NOT part of this repository.

## Third-party components

Some subdirectories contain code derived from upstream projects. Their original
copyright notices and license files are preserved:

- `Models/SwinT_models/` - Swin Transformer (Microsoft), MIT; see its `LICENSE`
- `Models/Mixer_models/` - see its `LICENSE`
- `Models/GMVAE/`, `Models/ViT_models/`, `Models/ATC/`, `Models/scMFC/`,
  `Training_Testing_for_SOTA/` - comparison implementations with original headers

Author attributions retained in those upstream files belong to the respective
third-party projects, not to the authors of this manuscript.

## License

The code written for this manuscript is released under the MIT License (see
`LICENSE`). Third-party components remain under their own licenses.

## Citation

Withheld during peer review. Citation details will be added upon acceptance.
