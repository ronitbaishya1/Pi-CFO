"""Train or evaluate a dense ANN with the original Bathy-CFO objective."""

import argparse
import csv
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax import serialization

from cfo import ContinuousFlowOperator
from experiments import plot_final_cfo_vs_geometry_ufno as suite
from experiments import plot_wb_bed_diagnostics as diagnostics
from models.mlp import SimpleMLP
from train import CFOTrainArgs, init_cfo_train_state, train_cfo
from utils.bathy_data import load_bathymetry_dataset, require_split
from utils.bathy_training import build_conditioned_spline_dataloader


DATA = Path("data/shallow_water_bathy")
LABEL = "Bathy-CFO (ANN)"
METRICS = (
    "id_rel_l2",
    "id_final_mass_drift",
    "gaussian_mean_effect_rel_l2",
    "ood_mean_effect_rel_l2",
)


class BathyANN(nn.Module):
    """Use a dense fixed-grid vector field with raw bathymetry conditioning."""

    @nn.compact
    def __call__(self, q, t, b):
        batch = q.shape[0]
        state = q.reshape(batch, -1)
        time = jnp.broadcast_to(jnp.asarray(t).reshape(-1), (batch,))
        velocity = SimpleMLP(
            hidden_dims=(128, 128, 128, 128),
            time_embed_L=0,
            residual=False,
            use_condition=True,
            output_dim=state.shape[-1],
        )(state, time, b.reshape(batch, -1))
        return velocity.reshape(q.shape)


def train_ann(method, data, args):
    train = require_split(data, "train")
    validation = require_split(data, "eval")
    loader = build_conditioned_spline_dataloader(
        train_data=train["q"],
        bathymetry=train["bathymetry"],
        time=train["time"],
        spline_type="quintic",
        batch_size=args.batch_size,
        spline_batch_size=2,
        epochs=args.epochs,
        seed=args.seed,
    )
    print("Training Bathy-CFO (ANN) with the CFO flow-matching loss.")
    result = train_cfo(
        method,
        loader,
        CFOTrainArgs(
            num_epochs=args.epochs,
            random_seed=args.seed,
            learning_rate=args.lr,
            beta1=0.9,
            beta2=0.99,
            do_eval=True,
            eval_interval=args.eval_interval,
        ),
        eval_dataset=(validation["q"][:, 0], validation["q"], validation["bathymetry"]),
    )
    return result["best_state"] if np.isfinite(result["best_l2_error"]) else result["state"]


def terrain_errors(path, cases, method, state, args):
    errors = {}
    archive = diagnostics.H5Archive(path)
    try:
        for name in cases:
            case = archive.get_pair(name, sample_index=args.sample_index)
            terrain, flat = diagnostics.model_pair_rollout(
                method, state, case, steps_per_segment=args.steps_per_segment
            )
            errors[name] = suite.relative_l2(case["terrain_q"] - case["flat_q"], terrain - flat)
    finally:
        archive.close()
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id-data", type=Path, default=DATA / "swe_bathy_64_id.h5")
    parser.add_argument("--counterfactual-data", type=Path, default=DATA / "gaussian_counterfactual_64.h5")
    parser.add_argument("--ood-data", type=Path, default=DATA / "swe_bathy_ood_64.h5")
    parser.add_argument("--output-dir", type=Path, default=Path("results/bathy_cfo_ann"))
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--steps-per-segment", type=int, default=4)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--evaluate-only", action="store_true", help="Reload ann_params.msgpack.")
    args = parser.parse_args()

    for path in (args.id_data, args.counterfactual_data, args.ood_data):
        if not path.is_file():
            parser.error(f"PyClaw dataset missing: {path}")

    data = load_bathymetry_dataset(args.id_data)
    test = require_split(data, "test_id")
    q, b = test["q"], test["bathymetry"]
    nx, ny = q.shape[2:4]
    if nx != ny:
        parser.error("The final diagnostic suite expects a square SWE grid.")
    suite.RESOLUTION = nx
    suite.DX = suite.DY = 5.0 / nx
    suite.CELL_AREA = suite.DX * suite.DY
    suite.configure_diag()

    method = ContinuousFlowOperator(
        model=BathyANN(),
        input_shape=q.shape[2:],
        condition_shape=b.shape[1:],
        use_condition=True,
        gamma=1e-5,
        spline_type="quintic",
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "ann_params.msgpack"
    if args.evaluate_only:
        state = init_cfo_train_state(method, seed=args.seed)
        params = serialization.from_bytes(state.params, checkpoint.read_bytes())
        state = state.replace(params=params)
    else:
        state = train_ann(method, data, args)
        temporary_checkpoint = checkpoint.with_suffix(".tmp")
        temporary_checkpoint.write_bytes(serialization.to_bytes(state.params))
        temporary_checkpoint.replace(checkpoint)

    prediction = suite.run_id_rollout(
        method, state, q, b, steps_per_segment=args.steps_per_segment
    )
    id_metrics = suite.rollout_metrics(q, prediction, b)
    gaussian = terrain_errors(args.counterfactual_data, suite.GAUSSIAN_CASES, method, state, args)
    ood = terrain_errors(args.ood_data, suite.OOD_CASES, method, state, args)
    values = (
        id_metrics["rel_l2"],
        id_metrics["final_mass_drift"],
        np.mean(list(gaussian.values())),
        np.mean(list(ood.values())),
    )
    if not np.isfinite(values).all():
        raise ValueError("The ANN rollout produced non-finite metrics.")

    with (args.output_dir / "ann_metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("model", *METRICS))
        writer.writerow((LABEL, *values))

    row = " & ".join((LABEL, *(f"{value:.6g}" for value in values))) + r" \\"
    table_row = args.output_dir / "ann_row.tex"
    table_row.write_text(row + "\n")
    print(f"Slide row saved to {table_row}")
    print(row)


if __name__ == "__main__":
    main()
