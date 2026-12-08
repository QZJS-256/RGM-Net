# SefMIC remote-server run scripts

These scripts use the existing Conda environment directly through:

```text
/home/user/miniconda3/envs/user/bin/python
```

They do not depend on `conda activate`, so they work reliably in a PyCharm SSH terminal, `nohup`, and non-interactive shells.

## 1. Copy the directory to the project

Recommended location:

```bash
cp -r sefmic_run_scripts /data/user/SefMIC_Public2/
cd /data/user/SefMIC_Public2/sefmic_run_scripts
chmod +x *.sh
```

## 2. Check the paths first

```bash
bash 05_check_environment.sh
```

If a path is missing, edit only:

```text
00_config.sh
```

The default paths are:

```text
Project:     /data/user/SefMIC_Public2
Environment: /home/user/miniconda3/envs/user
Data:        /data/user/Data/BRACS_MT_RA82_RD42
Pretrained:  /data/user/Weights/SwinT/swin_tiny_patch4_window7_224_22k.pth
```

A real independent `Val` directory is expected. Do not silently use the test set as validation data for the final paper experiment.

## 3. Run each stage

Training:

```bash
bash 01_train.sh
```

Testing:

```bash
bash 02_test.sh
```

Export plotting data:

```bash
bash 03_export.sh
```

Complete pipeline:

```bash
bash 04_run_all.sh
```

Background execution:

```bash
bash 06_run_all_nohup.sh
```

## 4. Logs and outputs

Logs:

```text
/data/user/SefMIC_Public2/Logs/DCIS_IC/SefMIC_scMFC/
```

Weights:

```text
/data/user/SefMIC_Public2/Weights_Result_Text/user/
```

Exported plotting data:

```text
/data/user/SefMIC_Public2/Results/DCIS_IC/SefMIC_scMFC/
├── Features/
├── Relations/
├── Layers/
└── Predictions/
```

Every stage records stdout and stderr in a timestamped log. The latest-stage symbolic links are:

```text
train_latest.log
test_latest.log
export_latest.log
```

## 5. Override settings without editing the file

Examples:

```bash
EPOCHS=150 bash 01_train.sh
NUM_WORKERS=8 bash 01_train.sh
CUDA_VISIBLE_DEVICES=0,1 GPU_IDS_STRING="0 1" bash 01_train.sh
EXPORT_SPLIT=val bash 03_export.sh
```

## 6. Monitor a running experiment

```bash
tail -f /data/user/SefMIC_Public2/Logs/DCIS_IC/SefMIC_scMFC/train_latest.log
```

GPU monitoring:

```bash
watch -n 1 nvidia-smi
```
