#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

prepare_output_dirs

echo "Checking SefMIC runtime configuration..."
echo

status=0

check_file() {
    local path="$1"
    local label="$2"
    if [[ -f "${path}" ]]; then
        echo "[OK]      ${label}: ${path}"
    else
        echo "[MISSING] ${label}: ${path}"
        status=1
    fi
}

check_dir() {
    local path="$1"
    local label="$2"
    if [[ -d "${path}" ]]; then
        echo "[OK]      ${label}: ${path}"
    else
        echo "[MISSING] ${label}: ${path}"
        status=1
    fi
}

check_file "${PYTHON_BIN}" "Python interpreter"
check_file "${MAIN_SCRIPT}" "Main program"
check_dir "${TRAIN_DIR}" "Training directory"
check_dir "${VAL_DIR}" "Validation directory"
check_dir "${TEST_DIR}" "Test directory"
check_file "${PRETRAINED_WEIGHTS}" "Pretrained weights"

echo
echo "Python environment:"
if [[ -x "${PYTHON_BIN}" ]]; then
    "${PYTHON_BIN}" --version
    "${PYTHON_BIN}" -c "import sys; print('Executable:', sys.executable); print('Prefix:', sys.prefix)"
fi

echo
echo "CUDA:"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "parallel_gpu_ids=${GPU_IDS[*]}"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || true
else
    echo "nvidia-smi was not found."
fi

echo
if [[ ${status} -ne 0 ]]; then
    echo "One or more required paths are missing."
    echo "Edit ${SCRIPT_DIR}/00_config.sh and run this check again."
    exit ${status}
fi

echo "All required paths exist."
