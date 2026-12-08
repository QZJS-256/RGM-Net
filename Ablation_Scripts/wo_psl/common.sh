#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/00_config.sh"

timestamp() {
    date +"%Y%m%d_%H%M%S"
}

prepare_output_dirs() {
    mkdir -p "${WEIGHT_DIR}" "${RESULT_ROOT}" "${LOG_ROOT}"
}

validate_common_paths() {
    [[ -d "${PROJECT_ROOT}" ]] || { echo "[ERROR] PROJECT_ROOT not found: ${PROJECT_ROOT}" >&2; exit 1; }
    [[ -d "${TRAIN_DIR}" ]] || { echo "[ERROR] TRAIN_DIR not found: ${TRAIN_DIR}" >&2; exit 1; }
    [[ -d "${TEST_DIR}" ]] || { echo "[ERROR] TEST_DIR not found: ${TEST_DIR}" >&2; exit 1; }
    [[ -f "${PRETRAINED_WEIGHTS}" ]] || { echo "[ERROR] PRETRAINED_WEIGHTS not found: ${PRETRAINED_WEIGHTS}" >&2; exit 1; }
}

validate_trained_weights() {
    [[ -f "${FEATURE_WEIGHTS}" ]] || { echo "[ERROR] Feature weights not found: ${FEATURE_WEIGHTS}" >&2; exit 1; }
    [[ -f "${HEAD_WEIGHTS}" ]] || { echo "[ERROR] Head weights not found: ${HEAD_WEIGHTS}" >&2; exit 1; }
}

save_environment_snapshot() {
    local out="$1"
    {
        echo "date=$(date)"
        echo "hostname=$(hostname)"
        echo "python=${PYTHON_BIN}"
        echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
        echo "project_root=${PROJECT_ROOT}"
        echo "train_dir=${TRAIN_DIR}"
        echo "val_dir=${VAL_DIR}"
        echo "test_dir=${TEST_DIR}"
        echo "ablation_name=${ABLATION_NAME}"
        echo "use_soft_assignment=${USE_SOFT_ASSIGNMENT}"
        echo "use_psl=${USE_PSL}"
        echo "gmvae_reg_weight=${GMVAE_REG_WEIGHT}"
        echo
        "${PYTHON_BIN}" --version || true
        echo
        nvidia-smi || true
    } > "${out}" 2>&1
}

write_run_header() {
    local stage="$1"
    local log_file="$2"
    {
        echo "============================================================"
        echo "SefMIC GMVAE Ablation"
        echo "Stage      : ${stage}"
        echo "Experiment : ${ABLATION_NAME}"
        echo "Time       : $(date)"
        echo "Host       : $(hostname)"
        echo "============================================================"
    } | tee -a "${log_file}"
}

run_logged() {
    local log_file="$1"
    shift
    echo "[CMD] $*" | tee -a "${log_file}"
    "$@" 2>&1 | tee -a "${log_file}"
}
