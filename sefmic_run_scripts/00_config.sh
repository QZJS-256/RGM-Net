#!/usr/bin/env bash
# Central configuration for SefMIC training, testing, and result export.
# Edit this file only when your server paths or experiment settings change.

# -------------------- Runtime --------------------
export PROJECT_ROOT="${PROJECT_ROOT:-/data/user/SefMIC_Public2}"
export PYTHON_BIN="${PYTHON_BIN:-/home/user/miniconda3/envs/user/bin/python}"
export MAIN_SCRIPT="${MAIN_SCRIPT:-${PROJECT_ROOT}/SefMIC_main_for_DHMC_Kidney_scMFC.py}"

# Make project modules importable when scripts are launched outside the project directory.
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

# Physical GPUs visible to the process. With this setting, the program sees logical GPUs 0,1,2,3.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

# Logical GPU IDs passed to --parallel_gpu_ids.
GPU_IDS_STRING="${GPU_IDS_STRING:-0 1 2 3}"
read -r -a GPU_IDS <<< "${GPU_IDS_STRING}"

# -------------------- Data --------------------
export DATASET_NAME="${DATASET_NAME:-BRACS_MT_RA82_RD42}"
export DATA_ROOT="${DATA_ROOT:-/data/user/Data/${DATASET_NAME}}"
export TRAIN_DIR="${TRAIN_DIR:-${DATA_ROOT}/Train}"
export VAL_DIR="${VAL_DIR:-${DATA_ROOT}/Test}"
export TEST_DIR="${TEST_DIR:-${DATA_ROOT}/Test}"

# -------------------- Pretrained model --------------------
export PRETRAINED_WEIGHTS="${PRETRAINED_WEIGHTS:-/data/user/Weights/SwinT/swin_tiny_patch4_window7_224_22k.pth}"

# -------------------- Outputs --------------------
export WEIGHT_DIR="${WEIGHT_DIR:-${PROJECT_ROOT}/Weights_Result_Text/user}"
export FEATURE_WEIGHTS="${FEATURE_WEIGHTS:-${WEIGHT_DIR}/SefMIC_Feature_BRACS_MT_RA82_RD42_Tu2.pth}"
export HEAD_WEIGHTS="${HEAD_WEIGHTS:-${WEIGHT_DIR}/SefMIC_Head_BRACS_MT_RA82_RD42_Tu2.pth}"

export RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/Results/BRACS_MT_RA82_RD42/SefMIC_scMFC2}"
export LOG_ROOT="${LOG_ROOT:-${PROJECT_ROOT}/Logs/BRACS_MT_RA82_RD42/SefMIC_scMFC2}"

# -------------------- Experiment settings --------------------
export RANDOM_SEED="${RANDOM_SEED:-1}"
export CLASS_NUM="${CLASS_NUM:-2}"
export BATCH_SIZE="${BATCH_SIZE:-1}"
export EPOCHS="${EPOCHS:-100}"
export BAGS_LEN="${BAGS_LEN:-2000}"
export INPUT_LEN="${INPUT_LEN:-500}"
export NUM_WORKERS="${NUM_WORKERS:-16}"
export WORKER_TIMEOUT="${WORKER_TIMEOUT:-0}"
export EXPORT_SPLIT="${EXPORT_SPLIT:-test}"

# Optional: limit CPU thread oversubscription on a shared server.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
