# Plain ANN baseline for Pi-CFO

The comparison row is **Bathy-PI-CFO (ANN)**. The fixed-grid ANN flattens
the state `[h, hu, hv]` and raw bathymetry `b`, adds scalar time, and
predicts the full state derivative with four fully connected layers of
width 128 followed by a linear output layer. The model uses ReLU
activations. Its inputs include only the raw bed values. Bathymetry
gradients are computed as needed by the existing physics losses.

The baseline uses the existing CFO flow-matching, SWE residual,
bed-response, lake-at-rest, and rollout objectives. This keeps training
and the RK4 evaluation shared with the final model while removing its
U-FNO and geometry encoder from the ANN. Evaluate the dense model on
its training grid.

## Run in VS Code

Extract this ZIP to `~/Downloads/pi-cfo-plain-ann`. Open
`~/Downloads/CFO_official-main` as a VS Code folder. In the integrated
terminal, activate your existing environment and enter the project:

```bash
conda activate "/Volumes/mac/opt/anaconda3/envs/cfo"
cd "$HOME/Downloads/CFO_official-main"
ann_pkg="$HOME/Downloads/pi-cfo-plain-ann"
```

Use **one** of the following commands. If you have the original
`bathymetry-picfo` code (tested on commit `ef54038`):

```bash
git apply --check "$ann_pkg/plain-ann.patch" &&
git apply "$ann_pkg/plain-ann.patch"
```

If you previously applied `ann-baseline.patch` from the geometry-encoded
ANN package:

```bash
git apply --check "$ann_pkg/upgrade-from-geometry-ann.patch" &&
git apply "$ann_pkg/upgrade-from-geometry-ann.patch"
```

The runner expects your original PyClaw HDF5 files in
`data/shallow_water_bathy/`.

- `swe_bathy_64_id.h5`
- `gaussian_counterfactual_64.h5`
- `swe_bathy_ood_64.h5`

If necessary, set `ANN_ID_DATA`, `ANN_GAUSSIAN_DATA`, and `ANN_OOD_DATA`
to the corresponding file paths. Then run:

```bash
bash "$ann_pkg/run_plain_ann.sh"
```

The runner trains for 1,000 base epochs and 200 fine-tuning epochs with
seed 0 and CPU JAX by default. It uses learning rates of `1e-4` and
`1e-5` for base training and fine-tuning, respectively, and batch size 1.
Match your Geo-U-FNO optimizer and evaluation settings if they differ
from these defaults. Use a fresh `ANN_RUN_DIR` for a new training run.

The selected checkpoint is under
`checkpoints/plain_ann_baseline/res64/seed0/rollout/best`.
The results folder, `results/plain_ann_comparison/`, contains
`ann_row.tex`, `ann_metrics.csv`, and the per-terrain errors. The row
reports ID relative L2, final ID mass drift, mean Gaussian
terrain-effect error, and mean unseen-terrain effect error.
