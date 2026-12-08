#!/usr/bin/env bash
# Central configuration for the w/o PSL ablation.
export PROJECT_ROOT="${PROJECT_ROOT:-/data/user/SefMIC_Public2}"
export PYTHON_BIN="${PYTHON_BIN:-/home/user/miniconda3/envs/user/bin/python}"
export MAIN_SCRIPT="${MAIN_SCRIPT:-${PROJECT_ROOT}/Ablation_Scripts/python/SefMIC_main_for_DHMC_Kidney_GMVAE_ablation.py}"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/Ablation_Scripts/python:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2}"
GPU_IDS_STRING="${GPU_IDS_STRING:-0 1 2}"
read -r -a GPU_IDS <<< "${GPU_IDS_STRING}"

# Dataset paths are kept unchanged.
export DATASET_NAME="${DATASET_NAME:-Yale_HER2_RA82}"
export DATA_ROOT="${DATA_ROOT:-/data/user/Data/Yale_HER2_cohort}"
export TRAIN_DIR="${TRAIN_DIR:-/data/user/Data/Yale_HER2_cohort/Train}"
export VAL_DIR="${VAL_DIR:-/data/user/Data/Yale_HER2_cohort/Test}"
export TEST_DIR="${TEST_DIR:-/data/user/Data/Yale_HER2_cohort/Test}"

export PRETRAINED_WEIGHTS="${PRETRAINED_WEIGHTS:-/data/user/Weights/SwinT/swin_tiny_patch4_window7_224_22k.pth}"

export WEIGHT_DIR="${WEIGHT_DIR:-${PROJECT_ROOT}/Ablation_Results/Yale_HER2_cohort/wo_psl/Weights}"
export FEATURE_WEIGHTS="${FEATURE_WEIGHTS:-${WEIGHT_DIR}/SefMIC_Feature_Yale_HER2_wo_psl.pth}"
export HEAD_WEIGHTS="${HEAD_WEIGHTS:-${WEIGHT_DIR}/SefMIC_Head_Yale_HER2_wo_psl.pth}"
export RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/Ablation_Results/Yale_HER2_cohort/wo_psl/Results}"
export LOG_ROOT="${LOG_ROOT:-${PROJECT_ROOT}/Ablation_Results/Yale_HER2_cohort/wo_psl/Logs}"

export ABLATION_NAME="${ABLATION_NAME:-wo_psl}"
export USE_SOFT_ASSIGNMENT="${USE_SOFT_ASSIGNMENT:-1}"
export USE_PSL="${USE_PSL:-0}"
export GMVAE_K="${GMVAE_K:-2}"
export GMVAE_REG_WEIGHT="${GMVAE_REG_WEIGHT:-0.0}"
export USE_DISTANCE_REWEIGHT="${USE_DISTANCE_REWEIGHT:-1}"

export RANDOM_SEED="${RANDOM_SEED:-1}"
export CLASS_NUM="${CLASS_NUM:-2}"
export BATCH_SIZE="${BATCH_SIZE:-1}"
export EPOCHS="${EPOCHS:-100}"
export BAGS_LEN="${BAGS_LEN:-2000}"
export INPUT_LEN="${INPUT_LEN:-500}"
export NUM_WORKERS="${NUM_WORKERS:-16}"
export WORKER_TIMEOUT="${WORKER_TIMEOUT:-0}"
export EXPORT_SPLIT="${EXPORT_SPLIT:-test}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
