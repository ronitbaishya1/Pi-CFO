"""
EVALUATE PHYSICS-VALID BATHYMETRY COUNTERFACTUALS
=================================================

Compares:

    PyClaw
    Bathy-CFO
    Final rollout-stable Geometry-U-FNO

for:

    original bathymetry
    high-gradient intervention
    area-matched random interventions

The important quantity is the CHANGE caused by the intervention:

    Delta q = q_modified - q_original

We compare:

    Delta q_model

against:

    Delta q_PyClaw

This gives solver-grounded counterfactual validation.

Outputs
-------
01_counterfactual_masks_and_beds.png
02_counterfactual_response_error.png
03_counterfactual_response_strength.png
04_counterfactual_response_maps.png

counterfactual_metrics.csv
"""

from __future__ import annotations

import argparse
import csv
import sys

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np


# =====================================================================
# PROJECT
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import experiments.run_final_zero_shot_8plots as base

from experiments.run_physics_grounded_diagnostics import (
    build_native_models,
    relative_l2,
    speed,
)


# =====================================================================
# ARGUMENTS
# =====================================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default=(
            "data/shallow_water_bathy/"
            "gradient_counterfactual_64.h5"
        ),
    )

    parser.add_argument(
        "--cfo-ckpt-dir",
        default=(
            "checkpoints/final_resolution_study/"
            "bathy_cfo/res64/seed0/best"
        ),
    )

    parser.add_argument(
        "--cfo-prefix",
        default="bathy_cfo",
    )

    parser.add_argument(
        "--final-ckpt",
        default=(
            "checkpoints/rollout_stable/"
            "geometry_ufno/res64/"
            "K2_lamroll_0p1_lamhf_0/"
            "seed0/best"
        ),
    )

    parser.add_argument(
        "--steps-per-segment",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--plot-time",
        type=float,
        default=0.50,
    )

    parser.add_argument(
        "--output-dir",
        default=(
            "results/physics_grounded/"
            "gradient_counterfactual"
        ),
    )

    return parser.parse_args()


# =====================================================================
# PATH
# =====================================================================

def resolve(value):

    path = Path(value).expanduser()

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()


# =====================================================================
# LOAD DATA
# =====================================================================

def load_dataset(
    path,
):

    path = resolve(path)

    output = {}

    with h5py.File(
        path,
        "r",
    ) as h5:

        output["x"] = np.asarray(
            h5["x"],
            dtype=np.float32,
        )

        output["y"] = np.asarray(
            h5["y"],
            dtype=np.float32,
        )

        output["time"] = np.asarray(
            h5["time"],
            dtype=np.float32,
        )

        output[
            "gradient_magnitude"
        ] = np.asarray(
            h5[
                "gradient_magnitude"
            ],
            dtype=np.float32,
        )

        cases = {}

        for name in (
            h5["cases"].keys()
        ):

            group = (
                h5["cases"][name]
            )

            q = np.asarray(
                group["q"],
                dtype=np.float32,
            )

            bed = np.asarray(
                group["bathymetry"],
                dtype=np.float32,
            )

            if (
                bed.ndim == 3
                and
                bed.shape[-1] == 1
            ):
                bed = bed[..., 0]

            mask = np.asarray(
                group["mask"],
                dtype=np.float32,
            )

            cases[name] = {
                "q": q,
                "bed": bed,
                "mask": mask,
                "bed_change_l2":
                    float(
                        group.attrs[
                            "bed_change_l2"
                        ]
                    ),
            }

        output["cases"] = cases

    return output


# =====================================================================
# MODEL ROLLOUT
# =====================================================================

def rollout_case(
    method,
    state,
    case,
    *,
    steps,
):

    return base.model_rollout(
        method,
        state,
        case["q"],
        case["bed"],
        steps_per_segment=steps,
    )


# =====================================================================
# RESPONSE ERROR
# =====================================================================

def response_error_time(
    q_true_original,
    q_true_modified,
    q_model_original,
    q_model_modified,
):

    true_response = (
        q_true_modified
        -
        q_true_original
    )

    model_response = (
        q_model_modified
        -
        q_model_original
    )

    error = []

    for index in range(
        true_response.shape[0]
    ):

        truth = true_response[
            index
        ]

        prediction = (
            model_response[
                index
            ]
        )

        denominator = np.linalg.norm(
            truth.ravel()
        )

        numerator = np.linalg.norm(
            (
                prediction
                -
                truth
            ).ravel()
        )

        if denominator < 1.0e-10:

            error.append(
                0.0
                if numerator < 1.0e-10
                else
                numerator
            )

        else:

            error.append(
                numerator
                /
                denominator
            )

    return np.asarray(
        error
    )


# =====================================================================
# RESPONSE STRENGTH
# =====================================================================

def response_strength(
    q_original,
    q_modified,
    bed_change_l2,
):

    response = (
        q_modified
        -
        q_original
    )

    output = []

    denominator = max(
        bed_change_l2,
        1.0e-12,
    )

    for index in range(
        response.shape[0]
    ):

        output.append(
            np.linalg.norm(
                response[
                    index
                ].ravel()
            )
            /
            denominator
        )

    return np.asarray(
        output
    )


# =====================================================================
# MAIN
# =====================================================================

def main():

    args = parse_args()

    output_dir = resolve(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = load_dataset(
        args.data
    )

    cases = data["cases"]

    if "original" not in cases:
        raise RuntimeError(
            "Dataset requires an original case."
        )

    if "high_gradient" not in cases:
        raise RuntimeError(
            "Dataset requires a high_gradient case."
        )

    random_names = sorted([
        name
        for name
        in cases
        if name.startswith(
            "random_"
        )
    ])

    if not random_names:
        raise RuntimeError(
            "No random controls found."
        )

    (
        cfo_method,
        cfo_state,
        final_method,
        final_state,
    ) = build_native_models(
        args
    )

    # =================================================================
    # MODEL PREDICTIONS
    # =================================================================

    predictions = {
        "cfo": {},
        "final": {},
    }

    for case_name, case in (
        cases.items()
    ):

        print()
        print("Evaluating:", case_name)

        predictions[
            "cfo"
        ][
            case_name
        ] = rollout_case(
            cfo_method,
            cfo_state,
            case,
            steps=args.steps_per_segment,
        )

        predictions[
            "final"
        ][
            case_name
        ] = rollout_case(
            final_method,
            final_state,
            case,
            steps=args.steps_per_segment,
        )

    original_true = (
        cases[
            "original"
        ][
            "q"
        ]
    )

    original_cfo = (
        predictions[
            "cfo"
        ][
            "original"
        ]
    )

    original_final = (
        predictions[
            "final"
        ][
            "original"
        ]
    )

    time = data["time"]

    # =================================================================
    # FIGURE 1 — INTERVENTION MAPS
    # =================================================================

    first_random = (
        random_names[0]
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(14, 8),
    )

    extent = [
        data["x"][0],
        data["x"][-1],
        data["y"][0],
        data["y"][-1],
    ]

    original_bed = (
        cases[
            "original"
        ][
            "bed"
        ]
    )

    image = axes[0, 0].imshow(
        original_bed.T,
        origin="lower",
        extent=extent,
        aspect="equal",
    )

    axes[0, 0].set_title(
        "Original bathymetry"
    )

    fig.colorbar(
        image,
        ax=axes[0, 0],
    )

    image = axes[0, 1].imshow(
        data[
            "gradient_magnitude"
        ].T,
        origin="lower",
        extent=extent,
        aspect="equal",
    )

    axes[0, 1].set_title(
        r"$|\nabla b|$"
    )

    fig.colorbar(
        image,
        ax=axes[0, 1],
    )

    image = axes[0, 2].imshow(
        cases[
            "high_gradient"
        ][
            "mask"
        ].T,
        origin="lower",
        extent=extent,
        aspect="equal",
        vmin=0,
        vmax=1,
    )

    axes[0, 2].set_title(
        "High-gradient intervention mask"
    )

    fig.colorbar(
        image,
        ax=axes[0, 2],
    )

    image = axes[1, 0].imshow(
        cases[
            first_random
        ][
            "mask"
        ].T,
        origin="lower",
        extent=extent,
        aspect="equal",
        vmin=0,
        vmax=1,
    )

    axes[1, 0].set_title(
        "Area-matched random mask"
    )

    fig.colorbar(
        image,
        ax=axes[1, 0],
    )

    image = axes[1, 1].imshow(
        cases[
            "high_gradient"
        ][
            "bed"
        ].T,
        origin="lower",
        extent=extent,
        aspect="equal",
    )

    axes[1, 1].set_title(
        "High-gradient modified bed"
    )

    fig.colorbar(
        image,
        ax=axes[1, 1],
    )

    image = axes[1, 2].imshow(
        cases[
            first_random
        ][
            "bed"
        ].T,
        origin="lower",
        extent=extent,
        aspect="equal",
    )

    axes[1, 2].set_title(
        "Random modified bed"
    )

    fig.colorbar(
        image,
        ax=axes[1, 2],
    )

    for ax in axes.ravel():

        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.suptitle(
        "Physics-grounded bathymetry interventions"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        /
        "01_counterfactual_masks_and_beds.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

    # =================================================================
    # RESPONSE ERRORS
    # =================================================================

    high_cfo_error = (
        response_error_time(
            original_true,
            cases[
                "high_gradient"
            ][
                "q"
            ],
            original_cfo,
            predictions[
                "cfo"
            ][
                "high_gradient"
            ],
        )
    )

    high_final_error = (
        response_error_time(
            original_true,
            cases[
                "high_gradient"
            ][
                "q"
            ],
            original_final,
            predictions[
                "final"
            ][
                "high_gradient"
            ],
        )
    )

    random_cfo_errors = []

    random_final_errors = []

    for name in random_names:

        random_cfo_errors.append(
            response_error_time(
                original_true,
                cases[name]["q"],
                original_cfo,
                predictions[
                    "cfo"
                ][name],
            )
        )

        random_final_errors.append(
            response_error_time(
                original_true,
                cases[name]["q"],
                original_final,
                predictions[
                    "final"
                ][name],
            )
        )

    random_cfo_errors = (
        np.stack(
            random_cfo_errors
        )
    )

    random_final_errors = (
        np.stack(
            random_final_errors
        )
    )

    random_cfo_mean = np.mean(
        random_cfo_errors,
        axis=0,
    )

    random_cfo_std = np.std(
        random_cfo_errors,
        axis=0,
    )

    random_final_mean = np.mean(
        random_final_errors,
        axis=0,
    )

    random_final_std = np.std(
        random_final_errors,
        axis=0,
    )

    # =================================================================
    # FIGURE 2
    # =================================================================

    fig, ax = plt.subplots(
        figsize=(10, 6.5)
    )

    ax.plot(
        time,
        high_cfo_error,
        linewidth=2,
        label="Bathy-CFO: high-gradient",
    )

    ax.plot(
        time,
        high_final_error,
        linewidth=2,
        label="Final Geo-U-FNO: high-gradient",
    )

    ax.plot(
        time,
        random_cfo_mean,
        linestyle="--",
        linewidth=2,
        label="Bathy-CFO: random mean",
    )

    ax.fill_between(
        time,
        random_cfo_mean
        -
        random_cfo_std,
        random_cfo_mean
        +
        random_cfo_std,
        alpha=0.15,
    )

    ax.plot(
        time,
        random_final_mean,
        linestyle="--",
        linewidth=2,
        label="Final Geo-U-FNO: random mean",
    )

    ax.fill_between(
        time,
        random_final_mean
        -
        random_final_std,
        random_final_mean
        +
        random_final_std,
        alpha=0.15,
    )

    ax.set_xlabel("Time")

    ax.set_ylabel(
        "Relative error in "
        "counterfactual response"
    )

    ax.set_title(
        "Does the model reproduce the "
        "PyClaw response to terrain intervention?"
    )

    ax.grid(
        alpha=0.25
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        /
        "02_counterfactual_response_error.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

    # =================================================================
    # FIGURE 3 — RESPONSE STRENGTH
    # =================================================================

    high_bed_change = (
        cases[
            "high_gradient"
        ][
            "bed_change_l2"
        ]
    )

    pyclaw_high_strength = (
        response_strength(
            original_true,
            cases[
                "high_gradient"
            ][
                "q"
            ],
            high_bed_change,
        )
    )

    cfo_high_strength = (
        response_strength(
            original_cfo,
            predictions[
                "cfo"
            ][
                "high_gradient"
            ],
            high_bed_change,
        )
    )

    final_high_strength = (
        response_strength(
            original_final,
            predictions[
                "final"
            ][
                "high_gradient"
            ],
            high_bed_change,
        )
    )

    fig, ax = plt.subplots(
        figsize=(9.5, 6)
    )

    ax.plot(
        time,
        pyclaw_high_strength,
        label="PyClaw",
        linewidth=2,
    )

    ax.plot(
        time,
        cfo_high_strength,
        label="Bathy-CFO",
        linewidth=2,
    )

    ax.plot(
        time,
        final_high_strength,
        label="Final Geometry-U-FNO",
        linewidth=2,
    )

    ax.set_xlabel("Time")

    ax.set_ylabel(
        r"$\|\Delta q\|_2/"
        r"\|\Delta b\|_2$"
    )

    ax.set_title(
        "Response strength to the "
        "high-gradient terrain intervention"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        /
        "03_counterfactual_response_strength.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

    # =================================================================
    # FIGURE 4 — SPATIAL RESPONSE MAPS
    # =================================================================

    index = int(
        np.argmin(
            np.abs(
                time
                -
                args.plot_time
            )
        )
    )

    def speed_response(
        original,
        modified,
    ):

        return (
            speed(
                modified[
                    index
                ]
            )
            -
            speed(
                original[
                    index
                ]
            )
        )

    response_maps = [
        (
            "High-gradient\nPyClaw",
            speed_response(
                original_true,
                cases[
                    "high_gradient"
                ][
                    "q"
                ],
            ),
        ),

        (
            "High-gradient\nBathy-CFO",
            speed_response(
                original_cfo,
                predictions[
                    "cfo"
                ][
                    "high_gradient"
                ],
            ),
        ),

        (
            "High-gradient\nFinal Geo-U-FNO",
            speed_response(
                original_final,
                predictions[
                    "final"
                ][
                    "high_gradient"
                ],
            ),
        ),

        (
            "Random\nPyClaw",
            speed_response(
                original_true,
                cases[
                    first_random
                ][
                    "q"
                ],
            ),
        ),

        (
            "Random\nBathy-CFO",
            speed_response(
                original_cfo,
                predictions[
                    "cfo"
                ][
                    first_random
                ],
            ),
        ),

        (
            "Random\nFinal Geo-U-FNO",
            speed_response(
                original_final,
                predictions[
                    "final"
                ][
                    first_random
                ],
            ),
        ),
    ]

    vmax = max(
        float(
            np.max(
                np.abs(field)
            )
        )
        for _, field
        in response_maps
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(14, 8),
    )

    for ax, (
        title,
        field,
    ) in zip(
        axes.ravel(),
        response_maps,
    ):

        image = ax.imshow(
            field.T,
            origin="lower",
            extent=extent,
            aspect="equal",
            cmap="coolwarm",
            vmin=-vmax,
            vmax=vmax,
        )

        ax.set_title(title)

        ax.set_xlabel("x")
        ax.set_ylabel("y")

        fig.colorbar(
            image,
            ax=ax,
        )

    fig.suptitle(
        "Counterfactual speed response "
        f"at t={time[index]:.2f}"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        /
        "04_counterfactual_response_maps.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

    # =================================================================
    # CSV
    # =================================================================

    rows = []

    rows.append({
        "intervention":
            "high_gradient",

        "model":
            "Bathy-CFO",

        "mean_response_error":
            float(
                np.mean(
                    high_cfo_error[1:]
                )
            ),

        "final_response_error":
            float(
                high_cfo_error[-1]
            ),
    })

    rows.append({
        "intervention":
            "high_gradient",

        "model":
            "Final Geometry-U-FNO",

        "mean_response_error":
            float(
                np.mean(
                    high_final_error[1:]
                )
            ),

        "final_response_error":
            float(
                high_final_error[-1]
            ),
    })

    for index_random, name in enumerate(
        random_names
    ):

        rows.append({
            "intervention":
                name,

            "model":
                "Bathy-CFO",

            "mean_response_error":
                float(
                    np.mean(
                        random_cfo_errors[
                            index_random,
                            1:
                        ]
                    )
                ),

            "final_response_error":
                float(
                    random_cfo_errors[
                        index_random,
                        -1
                    ]
                ),
        })

        rows.append({
            "intervention":
                name,

            "model":
                "Final Geometry-U-FNO",

            "mean_response_error":
                float(
                    np.mean(
                        random_final_errors[
                            index_random,
                            1:
                        ]
                    )
                ),

            "final_response_error":
                float(
                    random_final_errors[
                        index_random,
                        -1
                    ]
                ),
        })

    with open(
        output_dir
        /
        "counterfactual_metrics.csv",
        "w",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "intervention",
                "model",
                "mean_response_error",
                "final_response_error",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print()
    print("=" * 72)
    print("COUNTERFACTUAL EVALUATION COMPLETE")
    print("=" * 72)
    print("Output:", output_dir)


if __name__ == "__main__":
    main()