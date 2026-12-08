#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

prepare_output_dirs
validate_common_paths
validate_trained_weights

RUN_ID="$(timestamp)"
LOG_FILE="${LOG_ROOT}/export_${EXPORT_SPLIT}_${RUN_ID}.log"

cd "${PROJECT_ROOT}"
write_run_header "export:${EXPORT_SPLIT}" "${LOG_FILE}"

CMD=(
    "${PYTHON_BIN}" -u "${MAIN_SCRIPT}"
    --run_mode export
    --export_split "${EXPORT_SPLIT}"
    --result_root "${RESULT_ROOT}"
    --train_read_path "${TRAIN_DIR}"
    --val_read_path "${VAL_DIR}"
    --test_read_path "${TEST_DIR}"
    --pretrained_weights_path "${PRETRAINED_WEIGHTS}"
    --test_weights_feature "${FEATURE_WEIGHTS}"
    --test_weights_head "${HEAD_WEIGHTS}"
    --parallel_gpu_ids "${GPU_IDS[@]}"
    --random_seed "${RANDOM_SEED}"
    --class_num "${CLASS_NUM}"
    --batch_size "${BATCH_SIZE}"
    --bags_len "${BAGS_LEN}"
    --input_len "${INPUT_LEN}"
    --num_workers "${NUM_WORKERS}"
    --worker_time_out "${WORKER_TIMEOUT}"
)

run_logged "${LOG_FILE}" "${CMD[@]}"
ln -sfn "$(basename "${LOG_FILE}")" "${LOG_ROOT}/export_latest.log"

echo "[OK] Export completed."
echo "[LOG] ${LOG_FILE}"
echo "[RESULTS] ${RESULT_ROOT}"
