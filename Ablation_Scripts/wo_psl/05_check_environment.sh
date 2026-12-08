#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

prepare_output_dirs

echo "================ Environment Check ================"
echo "Experiment       : ${ABLATION_NAME}"
echo "Train directory  : ${TRAIN_DIR}"
echo "Val directory    : ${VAL_DIR}"
echo "Test directory   : ${TEST_DIR}"
echo "Pretrained       : ${PRETRAINED_WEIGHTS}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "GPU IDs           : ${GPU_IDS[*]}"
echo "Soft assignment   : ${USE_SOFT_ASSIGNMENT}"
echo "PSL               : ${USE_PSL}"
echo "GMVAE reg weight  : ${GMVAE_REG_WEIGHT}"
echo

[[ -d "${PROJECT_ROOT}" ]] && echo "[OK] PROJECT_ROOT" || echo "[ERROR] PROJECT_ROOT"
[[ -d "${TRAIN_DIR}" ]] && echo "[OK] TRAIN_DIR" || echo "[ERROR] TRAIN_DIR"
[[ -d "${TEST_DIR}" ]] && echo "[OK] TEST_DIR" || echo "[ERROR] TEST_DIR"
[[ -f "${PRETRAINED_WEIGHTS}" ]] && echo "[OK] PRETRAINED_WEIGHTS" || echo "[ERROR] PRETRAINED_WEIGHTS"
"${PYTHON_BIN}" --version
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
