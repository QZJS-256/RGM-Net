#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
MAIN="${MAIN:-$PROJECT_ROOT/RGM_Net_main.py}"

DATA_ROOT="${DATA_ROOT:-/data/user/Data/HiESD_S82_R42}"
TRAIN_PATH="${TRAIN_PATH:-$DATA_ROOT/Train}"
VAL_PATH="${VAL_PATH:-$DATA_ROOT/Test}"
TEST_PATH="${TEST_PATH:-$DATA_ROOT/Test}"

OUT_ROOT="${OUT_ROOT:-/data/user/SefMIC_Public2/Weights_Result_Text/user/HiESD_RGM-Netfull_Ablation}"
PRETRAINED="${PRETRAINED:-/data/user/Weights/SwinT/swin_tiny_patch4_window7_224_22k.pth}"

SEEDS=(1 42 100)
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
  --positive_class_index 0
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
  --head_type sefmic
  --use_leg
  --leg_mode parallel
  --leg_fusion concat
  --leg_drop_path 0.1
  --leg_mlp_ratio 2.0
  --no-leg_lightweight
  --no-leg_learnable_filter
  --cluster_num 3
  --non_cluster_len 5
  --dis_rate_lambda 0.01
  --sparsity_lambda 1e-4
  --distance_loss_weight 0.1
  --no-export_interpretability
  --pretrained_weights_path "$PRETRAINED"
)

run_seed() {
  local seed="$1"
  if [[ "$RUN_ONLY" != "ALL" && "$RUN_ONLY" != "$seed" ]]; then
    return 0
  fi

  local exp_name="Full_RGMNet_seed${seed}"
  local run_dir="$OUT_ROOT/seed_${seed}"
  mkdir -p "$run_dir"

  echo "============================================================"
  echo "Full RGM-Net | seed=${seed}"
  echo "Output: ${run_dir}"
  echo "============================================================"

  python "$MAIN" \
    "${COMMON_ARGS[@]}" \
    --random_seed "$seed" \
    --experiment_name "$exp_name" \
    --output_dir "$run_dir" \
    --weights_save_feature "$run_dir/${exp_name}_feature.pth" \
    --weights_save_head "$run_dir/${exp_name}_head.pth" \
    --roc_save_path "$run_dir/${exp_name}_roc.csv" \
    --predictions_save_path "$run_dir/${exp_name}_predictions.csv" \
    --metrics_json_path "$run_dir/${exp_name}_metrics.json" \
    --confusion_matrix_save_path "$run_dir/${exp_name}_confusion_matrix.csv" \
    --history_save_path "$run_dir/${exp_name}_training_history.csv"
}

for seed in "${SEEDS[@]}"; do
  run_seed "$seed"
done

echo
echo "All requested Full RGM-Net runs finished."
echo "Collect statistics with:"
echo "python scripts/collect_full_rgmnet_results.py --root '$OUT_ROOT'"
