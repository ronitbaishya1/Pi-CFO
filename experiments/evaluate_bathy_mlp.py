"""Evaluate the ANN on the same cases and metrics as the final Pi-CFO table."""

import argparse
import csv
from pathlib import Path

import numpy as np

from experiments import plot_final_cfo_vs_geometry_ufno as suite
from experiments import plot_wb_bed_diagnostics as diag
from models.bathy_mlp import BathyMLP2d
from train import init_cfo_train_state
from utils.bathy_data import load_bathymetry_dataset, require_split
from utils.checkpoints import load_train_state
from wb_bathy_bed_pi_cfo import WellBalancedBathymetryBedPICFO


DATA = Path("data/shallow_water_bathy")
LABEL = "Bathy-PI-CFO (ANN)"
COLUMNS = (
    "id_rel_l2",
    "id_final_mass_drift",
    "gaussian_mean_effect_rel_l2",
    "ood_mean_effect_rel_l2",
)


def terrain_errors(path, names, method, state, args):
    errors = {}
    archive = diag.H5Archive(path)
    try:
        for name in names:
            pair = archive.get_pair(name, sample_index=args.sample_index)
            actual = pair["terrain_q"] - pair["flat_q"]
            hill, flat = diag.model_pair_rollout(
                method, state, pair, steps_per_segment=args.steps_per_segment
            )
            errors[name] = suite.relative_l2(actual, hill - flat)
    finally:
        archive.close()
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id-data", type=Path, default=DATA / "swe_bathy_64_id.h5")
    parser.add_argument("--counterfactual-data", type=Path, default=DATA / "gaussian_counterfactual_64.h5")
    parser.add_argument("--ood-data", type=Path, default=DATA / "swe_bathy_ood_64.h5")
    parser.add_argument("--ckpt-dir", type=Path, required=True, help="Parent of the best checkpoint folder")
    parser.add_argument("--output-dir", type=Path, default=Path("results/plain_ann_comparison"))
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--steps-per-segment", type=int, default=4)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument("--ann-hidden-width", type=int, default=128)
    args = parser.parse_args()

    data = require_split(load_bathymetry_dataset(args.id_data), "test_id")
    truth, bed = data["q"], data["bathymetry"]
    nx, ny = truth.shape[2:4]
    if nx != ny:
        raise ValueError("The existing final diagnostic suite expects a square grid.")
    dx = dy = 5.0 / nx
    suite.RESOLUTION = nx
    suite.DX, suite.DY, suite.CELL_AREA = dx, dy, dx * dy
    suite.configure_diag()

    model = BathyMLP2d(num_blocks=args.num_blocks, hidden_width=args.ann_hidden_width)
    method = WellBalancedBathymetryBedPICFO(
        model=model, input_shape=truth.shape[2:], condition_shape=bed.shape[1:],
        gamma=1e-5, spline_type="quintic", lambda_pde=0.01, lambda_bed=0.70,
        lambda_wb=0.10, wb_eta0=1.5, dx=dx, dy=dy, gravity=1.0,
    )
    target = init_cfo_train_state(method, seed=0, learning_rate=1e-5, beta1=0.9, beta2=0.99)
    state = load_train_state(target, str(args.ckpt_dir.resolve()), prefix="best", max_to_keep=1)

    prediction = suite.run_id_rollout(method, state, truth, bed, steps_per_segment=args.steps_per_segment)
    id_metrics = suite.rollout_metrics(truth, prediction, bed)
    gaussian = terrain_errors(args.counterfactual_data, suite.GAUSSIAN_CASES, method, state, args)
    ood = terrain_errors(args.ood_data, suite.OOD_CASES, method, state, args)
    values = (
        id_metrics["rel_l2"], id_metrics["final_mass_drift"],
        np.mean(list(gaussian.values())), np.mean(list(ood.values())),
    )
    if not np.isfinite([*values, *gaussian.values(), *ood.values()]).all():
        raise ValueError("The ANN produced non-finite rollout metrics.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "ann_metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("model", *COLUMNS))
        writer.writerow((LABEL, *values))
    with (args.output_dir / "ann_terrain_cases.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dataset", "case", "effect_rel_l2"))
        for dataset, errors in (("Gaussian", gaussian), ("OOD", ood)):
            writer.writerows((dataset, case, value) for case, value in errors.items())

    row = " & ".join((LABEL, *(f"{value:.6g}" for value in values))) + r" \\"
    (args.output_dir / "ann_row.tex").write_text(row + "\n")
    print(row)


if __name__ == "__main__":
    main()
