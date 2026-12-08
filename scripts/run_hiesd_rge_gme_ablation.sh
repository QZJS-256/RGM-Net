#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
MAIN="${MAIN:-$PROJECT_ROOT/RGM_Net_main.py}"

DATA_ROOT="${DATA_ROOT:-/data/user/Data/HiESD_S82_R42}"
TRAIN_PATH="${TRAIN_PATH:-$DATA_ROOT/Train}"
VAL_PATH="${VAL_PATH:-$DATA_ROOT/Test}"
TEST_PATH="${TEST_PATH:-$DATA_ROOT/Test}"

OUT_ROOT="${OUT_ROOT:-/data/user/SefMIC_Public2/Weights_Result_Text/user/HiESD_XiaoRong_Ablation}"
PRETRAINED="${PRETRAINED:-/data/user/Weights/SwinT/swin_tiny_patch4_window7_224_22k.pth}"

POSITIVE_CLASS_INDEX="${POSITIVE_CLASS_INDEX:-0}"
SEEDS=(1 42 100)     #1 42 100
RUN_ONLY="${RUN_ONLY:-ALL}"

COMMON_ARGS=(
  --run_mode train
  --dataset_name HiESD_S82_R42
  --class_num 2
  --class_names carcinoma non_carcinoma
  --train_read_path "$TRAIN_PATH"
  --val_read_path "$VAL_PATH"
  --test_read_path "$TEST_PATH"
  --no-strict_split_check
  --positive_class_index "$POSITIVE_CLASS_INDEX"
  --decision_threshold 0.50
  --epochs 100
  --early_stopping_patience 0
  --selection_metric val_macro_f1
  --bags_len 2000
  --input_len 700
  --batch_size 1
  --parallel_gpu_ids 0 1 2 3
  --data_parallel
  --backbone_lr 1e-4
  --leg_lr 1e-4
  --head_lr 1e-4
  --weight_decay 1e-2
  --grad_clip 5.0
  --label_smoothing 0.0
  --head_type mean_pool
  --distance_loss_weight 0
  --leg_drop_path 0.1
  --leg_mlp_ratio 2.0
  --no-leg_lightweight
  --no-leg_learnable_filter
  --no-export_interpretability
  --pretrained_weights_path "$PRETRAINED"
)

run_one() {
  local exp_id="$1"
  local exp_label="$2"
  local leg_flag="$3"
  local leg_mode="$4"
  local leg_fusion="$5"
  local seed="$6"

  if [[ "$RUN_ONLY" != "ALL" && "$RUN_ONLY" != "$exp_id" ]]; then
    return 0
  fi

  local exp_name="${exp_id}_${exp_label}_seed${seed}"
  local run_dir="$OUT_ROOT/$exp_id/seed_${seed}"
  mkdir -p "$run_dir"

  local mode_args=()
  if [[ "$leg_flag" == "off" ]]; then
    mode_args+=(--no-use_leg)
  else
    mode_args+=(--use_leg --leg_mode "$leg_mode")
    if [[ "$leg_mode" == "parallel" ]]; then
      mode_args+=(--leg_fusion "$leg_fusion")
    fi
  fi

  python "$MAIN" \
    "${COMMON_ARGS[@]}" \
    "${mode_args[@]}" \
    --random_seed "$seed" \
    --experiment_name "$exp_name" \
    --output_dir "$run_dir" \
    --metrics_json_path "$run_dir/${exp_name}_metrics.json" \
    --predictions_save_path "$run_dir/${exp_name}_predictions.csv" \
    --roc_save_path "$run_dir/${exp_name}_roc.csv" \
    --confusion_matrix_save_path "$run_dir/${exp_name}_confusion_matrix.csv" \
    --history_save_path "$run_dir/${exp_name}_training_history.csv"
}

for seed in "${SEEDS[@]}"; do
  run_one E0 SwinT_base off none none "$seed"
  run_one E1 Gaussian_Guidance on gaussian none "$seed"
  run_one E2 Gaussian_Guidance_DropPath on gaussian_droppath none "$seed"
  run_one E3 GME_only on gme none "$seed"
  run_one E4 RGE_only on rge none "$seed"
  run_one E5 RGE_GME_Parallel on parallel concat "$seed"
done

echo "Finished."
echo "Collect with:"
echo "python scripts/collect_ablation_results.py --root '$OUT_ROOT'"
