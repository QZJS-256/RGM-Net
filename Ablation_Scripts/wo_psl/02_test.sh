#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

prepare_output_dirs
validate_common_paths
validate_trained_weights

RUN_ID="$(timestamp)"
LOG_FILE="${LOG_ROOT}/test_${RUN_ID}.log"
ROC_FILE="${RESULT_ROOT}/Predictions/roc_${RUN_ID}.csv"
mkdir -p "$(dirname "${ROC_FILE}")"

cd "${PROJECT_ROOT}"
write_run_header "test" "${LOG_FILE}"

CMD=(
    "${PYTHON_BIN}" -u "${MAIN_SCRIPT}"
    --run_mode test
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
    --gmvae_k "${GMVAE_K}"
    --gmvae_reg_weight "${GMVAE_REG_WEIGHT}"
    --use_distance_reweight "${USE_DISTANCE_REWEIGHT}"
    --use_soft_assignment "${USE_SOFT_ASSIGNMENT}"
    --use_psl "${USE_PSL}"
    --ablation_name "${ABLATION_NAME}"
    --dataset_name "${DATASET_NAME}"
    --model_name "GMVAE_SefMIC_${ABLATION_NAME}"
    --results_root "${RESULT_ROOT}"
    --roc_save_path "${ROC_FILE}"
)

run_logged "${LOG_FILE}" "${CMD[@]}"
ln -sfn "$(basename "${LOG_FILE}")" "${LOG_ROOT}/test_latest.log"
echo "[OK] Testing completed."
