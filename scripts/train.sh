#!/usr/bin/env bash
# DeShift, multivariate forecasting with 720 historical and 192 future steps.
set -euo pipefail

datasets=(ETTh1 ETTh2 ETTm1 ETTm2 Weather Solar-Energy Electricity Traffic)
usage() {
  echo "Usage: bash scripts/train.sh {ETTh1|ETTh2|ETTm1|ETTm2|Weather|Solar-Energy|Electricity|Traffic|all} [--dry-run]"
  echo "PROTOTYPE_FUSION=prototype_only (default) or additive (original release)"
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if [[ $# -lt 1 || $# -gt 2 || ( $# -eq 2 && $2 != --dry-run ) ]]; then
  usage >&2
  exit 2
fi
if [[ $1 != all ]]; then datasets=("$1"); fi
dry_run=${2:-}
fusion=${PROTOTYPE_FUSION:-prototype_only}
case "$fusion" in
  prototype_only|additive) ;;
  *) echo "PROTOTYPE_FUSION must be prototype_only or additive." >&2; exit 2 ;;
esac
case "${TEST_SAMPLE_DEPART:-1}" in
  1|2|4|5|10|20|25|50|100) ;;
  *) echo "TEST_SAMPLE_DEPART must be a positive divisor of 100." >&2; exit 2 ;;
esac

# Resolve caller-supplied paths before switching to the project root.
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
root=${DATA_ROOT:-"$project/datasets"}
if [[ $root != /* ]]; then root="$PWD/$root"; fi
chronos=${CHRONOS_MODEL:-amazon/chronos-2}
if [[ $chronos != /* && -d $chronos ]]; then chronos="$PWD/$chronos"; fi
cd "$project"

configure() {
  name=$1
  loader=custom
  depth=1
  hidden=128
  enc_layers=2
  enc_heads=8
  enc_width=512
  ff=512
  case "$1" in
    ETTh1|ETTh2|ETTm1|ETTm2)
      loader=$1
      file="ETT-small/$1.csv"
      # Keep the original DATA_ROOT=/path/to/ETT-small invocation working.
      if [[ -f "$root/$1.csv" || ${root%/} == */ETT-small ]]; then file="$1.csv"; fi
      channels=7
      train_batch=2048; test_batch=64; chronos_batch=512; adapter_batch=16
      ;;
    Weather)
      name=weather
      file=weather/weather.csv
      channels=21
      enc_width=256
      hidden=256
      train_batch=384; test_batch=32; chronos_batch=256; adapter_batch=8
      ;;
    Solar-Energy)
      name=solar
      loader=Solar
      file=Solar/solar_AL.txt
      channels=137
      enc_width=256
      train_batch=32; test_batch=4; chronos_batch=256; adapter_batch=2
      ;;
    Electricity)
      name=ECL
      file=electricity/electricity.csv
      channels=321
      depth=2
      train_batch=16; test_batch=2; chronos_batch=256; adapter_batch=1
      ;;
    Traffic)
      name=traffic
      file=traffic/traffic.csv
      channels=862
      enc_layers=3
      enc_heads=16
      enc_width=256
      ff=256
      train_batch=4; test_batch=2; chronos_batch=512; adapter_batch=1
      ;;
    *) echo "Unknown dataset: $1" >&2; usage >&2; exit 2 ;;
  esac
  path="${root%/}/$file"
}

# Check every requested file before starting the first training job.
if [[ -z $dry_run ]]; then
  for dataset in "${datasets[@]}"; do
    configure "$dataset"
    if [[ ! -f $path || ! -r $path || ! -s $path ]]; then
      echo "Missing, unreadable or empty dataset: $path" >&2
      exit 1
    fi
  done
fi

for dataset in "${datasets[@]}"; do
  configure "$dataset"
  cmd=(
    python -u runner.py --is_training
    --seed "${SEED:-2021}"
    --root_path "${path%/*}/" --data_path "${path##*/}"
    --model_id "${name}_720_192_DeShift" --des DeShift_720_192
    --model Chronos2 --data "$loader" --data_name "$name" --features M
    --seq_len 720 --label_len 48 --pred_len 192
    --enc_in "$channels" --dec_in "$channels" --c_out "$channels"
    --e_layers_c "$enc_layers" --n_heads_c "$enc_heads" --d_model_c "$enc_width" --d_ff "$ff"
    --dropout 0.2 --fc_dropout 0.2 --head_dropout 0
    --patch_size 16 --stride 8 --padding_patch end --length 720
    --depth "$depth" --d_model_d "$hidden" --n_heads_d 8
    --itr 1 --train_epochs "${TRAIN_EPOCHS:-100}" --patience 15 --learning_rate 0.0001
    --batch_size "${TRAIN_BATCH_SIZE:-$train_batch}" --test_batch_size "${TEST_BATCH_SIZE:-$test_batch}"
    --checkpoints ./checkpoints/ --pretrain_checkpoints ./pretrain_checkpoints/
    --diffusion_config_dir ./models/configs/toy_8gauss.yml
    --denoise_model PatchDN --timesteps 100 --type_sampler DPM_solver --DPMsolver_step 20
    --test_sample_depart "${TEST_SAMPLE_DEPART:-1}"
    --gpu "${GPU:-0}" --parameterization x_start --bias --use_pretraining_condition
    --chronos_model_path "$chronos" --chronos_device_map "${CHRONOS_DEVICE_MAP:-cuda}"
    --chronos_context_length 720 --chronos_batch_size "${CHRONOS_BATCH_SIZE:-$chronos_batch}"
    --condition_norm_moment_adapter
    --condition_norm_moment_adapter_lr 0.001 --condition_norm_moment_adapter_weight_decay 0.0
    --condition_norm_moment_adapter_val_epochs 5
    --condition_norm_moment_adapter_batch_size "${ADAPTER_BATCH_SIZE:-$adapter_batch}"
    --condition_norm_moment_adapter_recency_floor 0.5 --condition_norm_moment_adapter_recency_power 1.0
    --condition_prototype_fusion "$fusion"
    --condition_prototype_num 40 --condition_prototype_scope global --condition_prototype_mode hard
    --condition_prototype_temperature 1.0 --condition_prototype_swav_weight 0.1
    --condition_prototype_swav_temperature 0.1 --condition_prototype_swav_sinkhorn_epsilon 0.05
    --condition_prototype_swav_sinkhorn_iterations 3 --condition_prototype_swav_view_dropout 0.1
  )
  if [[ -n $dry_run ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
  else
    echo "Training DeShift on $dataset (fusion $fusion, seed ${SEED:-2021})"
    "${cmd[@]}"
  fi
done
