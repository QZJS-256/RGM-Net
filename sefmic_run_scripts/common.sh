#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=00_config.sh
source "${SCRIPT_DIR}/00_config.sh"

timestamp() {
    date "+%Y%m%d_%H%M%S"
}

die() {
    echo "[ERROR] $*" >&2
    exit 1
}

require_file() {
    local path="$1"
    local name="$2"
    [[ -f "${path}" ]] || die "${name} does not exist: ${path}"
}

require_dir() {
    local path="$1"
    local name="$2"
    [[ -d "${path}" ]] || die "${name} does not exist: ${path}"
}

prepare_output_dirs() {
    mkdir -p "${WEIGHT_DIR}" "${RESULT_ROOT}" "${LOG_ROOT}"
    mkdir -p "${RESULT_ROOT}/Predictions" \
             "${RESULT_ROOT}/Features" \
             "${RESULT_ROOT}/Relations" \
             "${RESULT_ROOT}/Layers"
}

validate_common_paths() {
    require_file "${PYTHON_BIN}" "Python interpreter"
    require_file "${MAIN_SCRIPT}" "Main program"
    require_dir "${TRAIN_DIR}" "Training directory"
    require_dir "${VAL_DIR}" "Validation directory"
    require_dir "${TEST_DIR}" "Test directory"
    require_file "${PRETRAINED_WEIGHTS}" "Swin Transformer pretrained weights"
}

validate_trained_weights() {
    require_file "${FEATURE_WEIGHTS}" "Feature-model weights"
    require_file "${HEAD_WEIGHTS}" "Head-model weights"
}

write_run_header() {
    local stage="$1"
    local log_file="$2"

    {
        echo "============================================================"
        echo "SefMIC stage       : ${stage}"
        echo "Start time         : $(date --iso-8601=seconds)"
        echo "Host               : $(hostname)"
        echo "User               : $(whoami)"
        echo "Working directory  : ${PROJECT_ROOT}"
        echo "Python             : ${PYTHON_BIN}"
        echo "Main program       : ${MAIN_SCRIPT}"
        echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
        echo "Parallel GPU IDs   : ${GPU_IDS[*]}"
        echo "Train directory    : ${TRAIN_DIR}"
        echo "Validation directory: ${VAL_DIR}"
        echo "Test directory     : ${TEST_DIR}"
        echo "Pretrained weights : ${PRETRAINED_WEIGHTS}"
        echo "Feature weights    : ${FEATURE_WEIGHTS}"
        echo "Head weights       : ${HEAD_WEIGHTS}"
        echo "Result root        : ${RESULT_ROOT}"
        echo "Random seed        : ${RANDOM_SEED}"
        echo "Epochs             : ${EPOCHS}"
        echo "Batch size         : ${BATCH_SIZE}"
        echo "Bag length         : ${BAGS_LEN}"
        echo "Input chunk length : ${INPUT_LEN}"
        echo "Workers            : ${NUM_WORKERS}"
        echo "============================================================"
        "${PYTHON_BIN}" --version
        echo
        if command -v nvidia-smi >/dev/null 2>&1; then
            nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu \
                --format=csv,noheader || true
        else
            echo "nvidia-smi was not found."
        fi
        echo "============================================================"
    } | tee -a "${log_file}"
}

run_logged() {
    local log_file="$1"
    shift

    echo "[COMMAND] $*" | tee -a "${log_file}"
    echo "============================================================" | tee -a "${log_file}"

    set +e
    "$@" 2>&1 | tee -a "${log_file}"
    local status=${PIPESTATUS[0]}
    set -e

    {
        echo "============================================================"
        echo "End time : $(date --iso-8601=seconds)"
        echo "Exit code: ${status}"
    } | tee -a "${log_file}"

    return "${status}"
}

save_environment_snapshot() {
    local output_file="$1"
    {
        echo "# Python"
        "${PYTHON_BIN}" --version
        echo
        echo "# Conda environment"
        "${PYTHON_BIN}" -c "import sys; print(sys.executable); print(sys.prefix)"
        echo
        echo "# Key Python packages"
        "${PYTHON_BIN}" - <<'PY'
packages = [
    "torch", "torchvision", "numpy", "pandas", "sklearn",
    "skimage", "cv2", "joblib"
]
for name in packages:
    try:
        module = __import__(name)
        print(f"{name}: {getattr(module, '__version__', 'unknown')}")
    except Exception as exc:
        print(f"{name}: unavailable ({exc})")
PY
        echo
        echo "# GPU"
        if command -v nvidia-smi >/dev/null 2>&1; then
            nvidia-smi || true
        fi
    } > "${output_file}" 2>&1
}
