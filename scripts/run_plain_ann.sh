#!/usr/bin/env bash
set -euo pipefail

if [[ ! -f models/bathy_mlp.py ]]; then
  printf '%s\n' 'Run this from the Pi-CFO project folder after applying the plain ANN patch.' >&2
  exit 1
fi

id_data="${ANN_ID_DATA:-data/shallow_water_bathy/swe_bathy_64_id.h5}"
gaussian_data="${ANN_GAUSSIAN_DATA:-data/shallow_water_bathy/gaussian_counterfactual_64.h5}"
ood_data="${ANN_OOD_DATA:-data/shallow_water_bathy/swe_bathy_ood_64.h5}"
run_dir="${ANN_RUN_DIR:-checkpoints/plain_ann_baseline/res64/seed0}"
output_dir="${ANN_OUTPUT_DIR:-results/plain_ann_comparison}"
base_epochs="${ANN_BASE_EPOCHS:-1000}"
fine_epochs="${ANN_FINETUNE_EPOCHS:-200}"

for dataset in "$id_data" "$gaussian_data" "$ood_data"; do
  if [[ ! -f "$dataset" ]]; then
    printf 'PyClaw dataset missing: %s\n' "$dataset" >&2
    exit 1
  fi
done

export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"

python -m scripts.train_geometry_wb_bathy_bed_pi_cfo \
  --architecture bathy_mlp --dataset-path "$id_data" \
  --epochs "$base_epochs" --seed 0 --lr 1e-4 --batch-size 1 --spline-batch-size 1 \
  --lambda-pde 0.01 --lambda-bed 0.70 --lambda-wb 0.10 \
  --eval-interval "$((base_epochs < 100 ? base_epochs : 100))" \
  --steps-per-segment 4 --ckpt-dir "$run_dir/base" --results-dir "$output_dir/base_training"

python -m scripts.finetune_rollout_geometry_ufno \
  --architecture bathy_mlp --dataset-path "$id_data" \
  --base-ckpt-dir "$run_dir/base" --ckpt-dir "$run_dir/rollout" \
  --epochs "$fine_epochs" --seed 0 --lr 1e-5 --batch-size 1 --spline-batch-size 1 \
  --lambda-rollout 0.10 --rollout-horizon 2 --rollout-substeps 4 \
  --eval-interval "$((fine_epochs < 20 ? fine_epochs : 20))" \
  --rollout-batch-size 1 --eval-steps-per-segment 4 --results-dir "$output_dir/fine_tuning"

python -m experiments.evaluate_bathy_mlp \
  --id-data "$id_data" --counterfactual-data "$gaussian_data" --ood-data "$ood_data" \
  --ckpt-dir "$run_dir/rollout" --output-dir "$output_dir" --steps-per-segment 4
