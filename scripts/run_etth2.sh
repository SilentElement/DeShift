#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:?}"
CHRONOS_MODEL="${CHRONOS_MODEL:-amazon/chronos-2}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-256}"
TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-32}"
CHRONOS_BATCH_SIZE="${CHRONOS_BATCH_SIZE:-128}"
ADAPTER_BATCH_SIZE="${ADAPTER_BATCH_SIZE:-4}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-100}"
SEED="${SEED:-2021}"
GPU="${GPU:-0}"
NUM_WORKERS="${NUM_WORKERS:-4}"
CHRONOS_DEVICE_MAP="${CHRONOS_DEVICE_MAP:-cuda}"

python -u runner.py \
  --is_training \
  --seed "$SEED" \
  --root_path "$DATA_ROOT/" \
  --data_path ETTh2.csv \
  --model_id ETTh2_720_192_DeShift \
  --model Chronos2 \
  --data ETTh2 \
  --data_name ETTh2 \
  --features M \
  --seq_len 720 \
  --label_len 48 \
  --pred_len 192 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --e_layers_c 2 \
  --n_heads_c 8 \
  --d_model_c 512 \
  --d_ff 512 \
  --dropout 0.2 \
  --fc_dropout 0.2 \
  --head_dropout 0 \
  --patch_size 16 \
  --stride 8 \
  --padding_patch end \
  --length 720 \
  --depth 1 \
  --d_model_d 128 \
  --num_workers "$NUM_WORKERS" \
  --itr 1 \
  --train_epochs "$TRAIN_EPOCHS" \
  --timesteps 100 \
  --batch_size "$TRAIN_BATCH_SIZE" \
  --test_batch_size "$TEST_BATCH_SIZE" \
  --checkpoints ./checkpoints/ \
  --pretrain_checkpoints ./pretrain_checkpoints/ \
  --diffusion_config_dir ./models/configs/toy_8gauss.yml \
  --des DeShift_720_192 \
  --lradj type1 \
  --denoise_model PatchDN \
  --kernel_size 15 \
  --fourier_factor 1.0 \
  --svq 1 \
  --wFFN 0 \
  --num_codebook 1 \
  --codebook_size 256 \
  --type_sampler DPM_solver \
  --DPMsolver_step 20 \
  --gpu "$GPU" \
  --parameterization x_start \
  --bias \
  --use_pretraining_condition \
  --chronos_model_path "$CHRONOS_MODEL" \
  --chronos_device_map "$CHRONOS_DEVICE_MAP" \
  --chronos_context_length 720 \
  --chronos_batch_size "$CHRONOS_BATCH_SIZE" \
  --condition_norm_moment_adapter \
  --condition_norm_moment_adapter_lr 0.001 \
  --condition_norm_moment_adapter_weight_decay 0.0 \
  --condition_norm_moment_adapter_val_epochs 5 \
  --condition_norm_moment_adapter_batch_size "$ADAPTER_BATCH_SIZE" \
  --condition_norm_moment_adapter_recency_floor 0.5 \
  --condition_norm_moment_adapter_recency_power 1.0 \
  --condition_prototype_num 40 \
  --condition_prototype_scope global \
  --condition_prototype_mode hard \
  --condition_prototype_temperature 1.0 \
  --condition_prototype_swav_weight 0.1 \
  --condition_prototype_swav_temperature 0.1 \
  --condition_prototype_swav_sinkhorn_epsilon 0.05 \
  --condition_prototype_swav_sinkhorn_iterations 3 \
  --condition_prototype_swav_view_dropout 0.1
