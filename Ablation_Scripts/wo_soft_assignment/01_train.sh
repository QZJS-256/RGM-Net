#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

prepare_output_dirs
validate_common_paths

RUN_ID="$(timestamp)"
LOG_FILE="${LOG_ROOT}/train_${RUN_ID}.log"
ENV_FILE="${LOG_ROOT}/environment_${RUN_ID}.txt"

cd "${PROJECT_ROOT}"
save_environment_snapshot "${ENV_FILE}"
write_run_header "train" "${LOG_FILE}"

CMD=(
    "${PYTHON_BIN}" -u "${MAIN_SCRIPT}"
    --run_mode train
    --train_read_path "${TRAIN_DIR}"
    --val_read_path "${VAL_DIR}"
    --test_read_path "${TEST_DIR}"
    --pretrained_weights_path "${PRETRAINED_WEIGHTS}"
    --weights_save_feature "${FEATURE_WEIGHTS}"
    --weights_save_head "${HEAD_WEIGHTS}"
    --parallel_gpu_ids "${GPU_IDS[@]}"
    --random_seed "${RANDOM_SEED}"
    --class_num "${CLASS_NUM}"
    --batch_size "${BATCH_SIZE}"
    --epochs "${EPOCHS}"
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
)

run_logged "${LOG_FILE}" "${CMD[@]}"
ln -sfn "$(basename "${LOG_FILE}")" "${LOG_ROOT}/train_latest.log"
echo "[OK] Training completed."
