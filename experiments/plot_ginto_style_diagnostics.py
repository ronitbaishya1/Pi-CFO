"""
GINTO-STYLE DIAGNOSTICS FOR THE FINAL BATHYMETRY PROJECT
=========================================================

Purpose
-------
Generate GINTO-style plots for the current shallow-water project using:

    1. Bathy-CFO
    2. Final rollout-stabilized Geometry-U-FNO

at native 64x64 resolution.

NO NEW TRAINING IS PERFORMED.

Generated figures
-----------------
01_training_loss_curves.png

02_ood_absolute_error_maps.png
    Similar spirit to GINTO Fig. 6.
    Shows spatial error in terrain-induced momentum response
    for unseen terrain families.

03_ood_relative_error_distributions.png
    Similar spirit to GINTO Fig. 7 / Fig. 12.
    Shows distributions of relative error for:
        h
        hu
        hv

04_mean_error_by_terrain_family.png
    Similar spirit to GINTO Fig. 8.
    Shows mean component error across unseen terrain families.

05_worst_ood_spatial_error.png
    Similar spirit to GINTO Fig. 11.
    Shows spatial absolute error for h, hu, hv on the
    OOD case where Bathy-CFO performs worst.

06_ood_summary.csv
    Numerical values behind the plots.
"""

from __future__ import annotations


# =====================================================================
# IMPORTS
# =====================================================================

import argparse
import csv
import sys

from pathlib import Path
from types import SimpleNamespace

import h5py
import matplotlib.pyplot as plt
import numpy as np


# =====================================================================
# PROJECT ROOT
# =====================================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )


# =====================================================================
# EXISTING PROJECT CODE
# =====================================================================

import experiments.plot_final_cfo_vs_geometry_ufno as suite
import experiments.plot_wb_bed_diagnostics as diag


# =====================================================================
# CONSTANTS
# =====================================================================

RESOLUTION = 64

X_MIN = -2.5
X_MAX = 2.5

Y_MIN = -2.5
Y_MAX = 2.5

DX = (
    X_MAX
    -
    X_MIN
) / RESOLUTION

DY = (
    Y_MAX
    -
    Y_MIN
) / RESOLUTION


OOD_FAMILIES = [
    "two_hills",
    "narrow_tall",
    "elongated_ridge",
    "rotated_ridge",
    "multi_hill",
]


MODEL_KEYS = [
    "cfo",
    "final",
]


MODEL_LABELS = {
    "cfo":
        "Bathy-CFO",

    "final":
        "Final Geometry-U-FNO",
}


CHANNEL_NAMES = [
    "h",
    "hu",
    "hv",
]


# =====================================================================
# ARGUMENTS
# =====================================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Generate GINTO-style diagnostics for "
            "Bathy-CFO and final Geometry-U-FNO."
        )
    )

    parser.add_argument(
        "--ood-data",
        type=str,
        default=(
            "data/shallow_water_bathy/"
            "swe_bathy_ood_64.h5"
        ),
    )

    parser.add_argument(
        "--cfo-ckpt-dir",
        type=str,
        default=(
            "checkpoints/"
            "final_resolution_study/"
            "bathy_cfo/"
            "res64/"
            "seed0/"
            "best"
        ),
    )

    parser.add_argument(
        "--cfo-prefix",
        type=str,
        default="bathy_cfo",
    )

    parser.add_argument(
        "--final-ckpt",
        type=str,
        default=(
            "checkpoints/"
            "rollout_stable/"
            "geometry_ufno/"
            "res64/"
            "K2_lamroll_0p1_lamhf_0/"
            "seed0/"
            "best"
        ),
    )

    # -------------------------------------------------------------
    # SAVED TRAINING HISTORY
    # -------------------------------------------------------------

    parser.add_argument(
        "--base-training-summary",
        type=str,
        default=(
            "results/"
            "geometry_wb_bed_pi/"
            "geometry_ufno/"
            "res64/"
            "lamwb_0p1/"
            "seed0/"
            "metrics.npz"
        ),
    )

    parser.add_argument(
        "--rollout-training-summary",
        type=str,
        default=(
            "results/"
            "rollout_stable/"
            "geometry_ufno/"
            "res64/"
            "K2_lamroll_0p1_lamhf_0/"
            "seed0/"
            "training_summary.npz"
        ),
    )

    # -------------------------------------------------------------
    # FINAL MODEL LOSS WEIGHTS
    # -------------------------------------------------------------

    parser.add_argument(
        "--lambda-pde",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--lambda-bed",
        type=float,
        default=0.70,
    )

    parser.add_argument(
        "--lambda-wb",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--wb-eta0",
        type=float,
        default=1.5,
    )

    # -------------------------------------------------------------
    # ROLLOUT
    # -------------------------------------------------------------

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
        "--max-cases-per-family",
        type=int,
        default=4,
    )

    # -------------------------------------------------------------
    # OUTPUT
    # -------------------------------------------------------------

    parser.add_argument(
        "--output-dir",
        type=str,
        default=(
            "results/"
            "ginto_style_diagnostics/"
            "native64"
        ),
    )

    return parser.parse_args()


# =====================================================================
# PATH
# =====================================================================

def resolve_path(value):

    path = Path(
        value
    ).expanduser()

    if not path.is_absolute():

        path = (
            PROJECT_ROOT
            /
            path
        )

    return path.resolve()


# =====================================================================
# CONFIGURE EXISTING SUITE FOR 64x64
# =====================================================================

def configure_suite():

    suite.RESOLUTION = RESOLUTION

    suite.X_MIN = X_MIN
    suite.X_MAX = X_MAX

    suite.Y_MIN = Y_MIN
    suite.Y_MAX = Y_MAX

    suite.DX = DX
    suite.DY = DY

    suite.CELL_AREA = (
        DX
        *
        DY
    )

    suite.GRAVITY = 1.0

    suite.configure_diag()


# =====================================================================
# MODEL ARGUMENTS
# =====================================================================

def make_model_args(args):

    return SimpleNamespace(

        cfo_ckpt_dir=(
            args.cfo_ckpt_dir
        ),

        cfo_prefix=(
            args.cfo_prefix
        ),

        final_ckpt=(
            args.final_ckpt
        ),

        lambda_pde=(
            args.lambda_pde
        ),

        lambda_bed=(
            args.lambda_bed
        ),

        lambda_wb=(
            args.lambda_wb
        ),

        wb_eta0=(
            args.wb_eta0
        ),
    )


# =====================================================================
# FIND OOD CASES IN HDF5
# =====================================================================

def discover_cases(
    file_path,
    family,
    max_cases,
):

    file_path = resolve_path(
        file_path
    )

    found = []

    with h5py.File(
        file_path,
        "r",
    ) as h5:

        if "cases" in h5:

            names = list(
                h5[
                    "cases"
                ].keys()
            )

            found = [
                name
                for name in names
                if (
                    name == family
                    or
                    name.startswith(
                        family + "_"
                    )
                )
            ]

    if len(found) == 0:

        found = [
            family
        ]

    found = sorted(
        found
    )

    return found[
        :max_cases
    ]


# =====================================================================
# RELATIVE L2
# =====================================================================

def relative_l2(
    truth,
    prediction,
    eps=1.0e-12,
):

    truth = np.asarray(
        truth,
        dtype=np.float64,
    )

    prediction = np.asarray(
        prediction,
        dtype=np.float64,
    )

    denominator = np.linalg.norm(
        truth.ravel()
    )

    if denominator < eps:

        return np.nan

    return float(
        np.linalg.norm(
            (
                prediction
                -
                truth
            ).ravel()
        )
        /
        denominator
    )


# =====================================================================
# TIME SERIES: CHANNEL ERRORS
# =====================================================================

def channel_error_series(
    truth,
    prediction,
    channel,
):

    values = []

    for t in range(
        1,
        truth.shape[0],
    ):

        value = relative_l2(
            truth[
                t,
                ...,
                channel
            ],
            prediction[
                t,
                ...,
                channel
            ],
        )

        if np.isfinite(
            value
        ):

            values.append(
                value
            )

    return np.asarray(
        values,
        dtype=np.float64,
    )


# =====================================================================
# TIME SERIES: FULL STATE ERROR
# =====================================================================

def state_error_series(
    truth,
    prediction,
):

    values = []

    for t in range(
        1,
        truth.shape[0],
    ):

        value = relative_l2(
            truth[
                t
            ],
            prediction[
                t
            ],
        )

        if np.isfinite(
            value
        ):

            values.append(
                value
            )

    return np.asarray(
        values,
        dtype=np.float64,
    )


# =====================================================================
# TERRAIN-EFFECT ERROR
# =====================================================================

def terrain_effect_series(
    true_hill,
    true_flat,
    pred_hill,
    pred_flat,
):

    true_effect = (
        true_hill
        -
        true_flat
    )

    pred_effect = (
        pred_hill
        -
        pred_flat
    )

    values = []

    for t in range(
        1,
        true_effect.shape[0],
    ):

        value = relative_l2(
            true_effect[
                t
            ],
            pred_effect[
                t
            ],
        )

        if np.isfinite(
            value
        ):

            values.append(
                value
            )

    return np.asarray(
        values,
        dtype=np.float64,
    )


# =====================================================================
# LOAD AND RUN ALL OOD CASES
# =====================================================================

def evaluate_ood(
    args,
    methods,
    states,
):

    archive = diag.H5Archive(
        args.ood_data
    )

    all_results = []

    try:

        for family in OOD_FAMILIES:

            cases = discover_cases(
                args.ood_data,
                family,
                args.max_cases_per_family,
            )

            print()
            print(
                "=" * 72
            )
            print(
                "OOD FAMILY:",
                family
            )
            print(
                "CASES:",
                cases
            )
            print(
                "=" * 72
            )

            for case_name in cases:

                result = suite.evaluate_case(
                    archive,
                    case_name,

                    methods=methods,
                    states=states,

                    sample_index=0,

                    steps_per_segment=(
                        args.steps_per_segment
                    ),
                )

                all_results.append(
                    {
                        "family":
                            family,

                        "case":
                            case_name,

                        "result":
                            result,
                    }
                )

    finally:

        archive.close()

    return all_results


# =====================================================================
# COORDINATES
# =====================================================================

def coordinates():

    x = (
        X_MIN
        +
        (
            np.arange(
                RESOLUTION
            )
            +
            0.5
        )
        *
        DX
    )

    y = (
        Y_MIN
        +
        (
            np.arange(
                RESOLUTION
            )
            +
            0.5
        )
        *
        DY
    )

    return (
        x,
        y,
    )


# =====================================================================
# FIND TIME INDEX
# =====================================================================

def time_index(
    time,
    requested_time,
):

    return int(
        np.argmin(
            np.abs(
                np.asarray(
                    time
                )
                -
                requested_time
            )
        )
    )


# =====================================================================
# TRAINING LOSS FIGURE
# =====================================================================

def plot_training_losses(
    args,
    output_dir,
):

    base_path = resolve_path(
        args.base_training_summary
    )

    rollout_path = resolve_path(
        args.rollout_training_summary
    )

    if (
        not base_path.exists()
        and
        not rollout_path.exists()
    ):

        print()
        print(
            "Skipping training-loss figure."
        )

        print(
            "Could not find either training summary."
        )

        return

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(
            14,
            5,
        ),
    )

    # -------------------------------------------------------------
    # BASE TRAINING
    # -------------------------------------------------------------

    ax = axes[0]

    if base_path.exists():

        data = np.load(
            base_path
        )

        total = np.asarray(
            data[
                "total_loss"
            ],
            dtype=float,
        )

        epochs = np.arange(
            1,
            len(total)
            +
            1,
        )

        ax.plot(
            epochs,
            total,
            label="Total loss",
        )

        if "cfo_loss" in data:

            ax.plot(
                epochs,
                np.asarray(
                    data[
                        "cfo_loss"
                    ]
                ),
                label="CFO",
                alpha=0.8,
            )

        if "pde_loss" in data:

            ax.plot(
                epochs,
                args.lambda_pde
                *
                np.asarray(
                    data[
                        "pde_loss"
                    ]
                ),
                label=r"$\lambda_{\rm PDE}L_{\rm PDE}$",
                alpha=0.8,
            )

        if "bed_loss" in data:

            ax.plot(
                epochs,
                args.lambda_bed
                *
                np.asarray(
                    data[
                        "bed_loss"
                    ]
                ),
                label=r"$\lambda_{\rm bed}L_{\rm bed}$",
                alpha=0.8,
            )

        if "wb_loss" in data:

            ax.plot(
                epochs,
                args.lambda_wb
                *
                np.asarray(
                    data[
                        "wb_loss"
                    ]
                ),
                label=r"$\lambda_{\rm WB}L_{\rm WB}$",
                alpha=0.8,
            )

        ax.set_yscale(
            "log"
        )

        ax.set_title(
            "Base Geometry-U-FNO training"
        )

        ax.set_xlabel(
            "Epoch"
        )

        ax.set_ylabel(
            "Loss"
        )

        ax.grid(
            True,
            alpha=0.25,
        )

        ax.legend()

    else:

        ax.text(
            0.5,
            0.5,
            "Base metrics.npz not found",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

        ax.set_axis_off()

    # -------------------------------------------------------------
    # ROLLOUT FINE-TUNING
    # -------------------------------------------------------------

    ax = axes[1]

    if rollout_path.exists():

        data = np.load(
            rollout_path
        )

        total = np.asarray(
            data[
                "total_loss"
            ],
            dtype=float,
        )

        epochs = np.arange(
            1,
            len(total)
            +
            1,
        )

        ax.plot(
            epochs,
            total,
            label="Total fine-tuning loss",
        )

        if "base_loss" in data:

            ax.plot(
                epochs,
                np.asarray(
                    data[
                        "base_loss"
                    ]
                ),
                label="Base loss",
            )

        if "rollout_loss" in data:

            lambda_rollout = float(
                np.asarray(
                    data[
                        "lambda_rollout"
                    ]
                )
            )

            ax.plot(
                epochs,
                lambda_rollout
                *
                np.asarray(
                    data[
                        "rollout_loss"
                    ]
                ),
                label=(
                    r"$\lambda_{\rm rollout}"
                    r"L_{\rm rollout}$"
                ),
            )

        if (
            "high_frequency_loss" in data
            and
            "lambda_hf" in data
        ):

            lambda_hf = float(
                np.asarray(
                    data[
                        "lambda_hf"
                    ]
                )
            )

            if lambda_hf > 0:

                ax.plot(
                    epochs,
                    lambda_hf
                    *
                    np.asarray(
                        data[
                            "high_frequency_loss"
                        ]
                    ),
                    label=(
                        r"$\lambda_{\rm HF}"
                        r"L_{\rm HF}$"
                    ),
                )

        ax.set_yscale(
            "log"
        )

        ax.set_title(
            "Rollout-stability fine-tuning"
        )

        ax.set_xlabel(
            "Fine-tuning epoch"
        )

        ax.set_ylabel(
            "Loss"
        )

        ax.grid(
            True,
            alpha=0.25,
        )

        ax.legend()

    else:

        ax.text(
            0.5,
            0.5,
            "training_summary.npz not found",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

        ax.set_axis_off()

    figure.suptitle(
        "Training and rollout-fine-tuning loss histories",
        fontsize=16,
    )

    figure.tight_layout()

    figure.savefig(
        output_dir
        /
        "01_training_loss_curves.png",

        dpi=250,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


# =====================================================================
# OOD SPATIAL TERRAIN-EFFECT ERROR MAPS
# =====================================================================

def plot_ood_error_maps(
    all_results,
    args,
    output_dir,
):

    representative = {}

    for family in OOD_FAMILIES:

        for item in all_results:

            if (
                item[
                    "family"
                ]
                ==
                family
            ):

                representative[
                    family
                ] = item

                break

    all_maps = []

    cached = {}

    for family in OOD_FAMILIES:

        item = representative[
            family
        ]

        result = item[
            "result"
        ]

        data = result[
            "data"
        ]

        idx = time_index(
            data[
                "time"
            ],
            args.plot_time,
        )

        true_effect = (
            data[
                "terrain_q"
            ]
            -
            data[
                "flat_q"
            ]
        )

        cached[
            family
        ] = {}

        for key in MODEL_KEYS:

            pred_effect = (
                result[
                    "models"
                ][
                    key
                ][
                    "hill"
                ]
                -
                result[
                    "models"
                ][
                    key
                ][
                    "flat"
                ]
            )

            error_hu = (
                pred_effect[
                    idx,
                    ...,
                    1
                ]
                -
                true_effect[
                    idx,
                    ...,
                    1
                ]
            )

            error_hv = (
                pred_effect[
                    idx,
                    ...,
                    2
                ]
                -
                true_effect[
                    idx,
                    ...,
                    2
                ]
            )

            momentum_error = np.sqrt(
                error_hu**2
                +
                error_hv**2
            )

            cached[
                family
            ][
                key
            ] = momentum_error

            all_maps.append(
                momentum_error
            )

    vmax = max(
        float(
            np.max(
                field
            )
        )
        for field in all_maps
    )

    x, y = coordinates()

    figure, axes = plt.subplots(
        len(
            OOD_FAMILIES
        ),
        2,
        figsize=(
            11,
            20,
        ),
        squeeze=False,
    )

    last_image = None

    for row, family in enumerate(
        OOD_FAMILIES
    ):

        item = representative[
            family
        ]

        bed = item[
            "result"
        ][
            "data"
        ][
            "b"
        ]

        positive = bed[
            bed
            >
            1.0e-8
        ]

        if positive.size > 0:

            levels = np.linspace(
                np.min(
                    positive
                ),
                np.max(
                    positive
                ),
                6,
            )

        else:

            levels = None

        for column, key in enumerate(
            MODEL_KEYS
        ):

            ax = axes[
                row,
                column
            ]

            field = cached[
                family
            ][
                key
            ]

            last_image = ax.imshow(
                field.T,

                origin="lower",

                extent=[
                    X_MIN,
                    X_MAX,
                    Y_MIN,
                    Y_MAX,
                ],

                vmin=0.0,
                vmax=vmax,

                aspect="equal",
            )

            if levels is not None:

                try:

                    ax.contour(
                        x,
                        y,
                        bed.T,

                        levels=levels,

                        linewidths=0.7,

                        alpha=0.7,
                    )

                except Exception:

                    pass

            ax.set_title(
                (
                    f"{family}\n"
                    f"{MODEL_LABELS[key]}"
                )
            )

            ax.set_xlabel(
                "x"
            )

            ax.set_ylabel(
                "y"
            )

    figure.suptitle(
        (
            "Absolute error in terrain-induced momentum response "
            f"at t={args.plot_time:.2f}"
        ),
        fontsize=16,
    )

    if last_image is not None:

        figure.colorbar(
            last_image,
            ax=axes.ravel().tolist(),
            shrink=0.75,
            label=(
                r"$\|\Delta(hu,hv)_{\rm model}"
                r"-\Delta(hu,hv)_{\rm PyClaw}\|_2$"
            ),
        )

    figure.subplots_adjust(
        top=0.95,
        right=0.88,
        hspace=0.35,
        wspace=0.22,
    )

    figure.savefig(
        output_dir
        /
        "02_ood_absolute_error_maps.png",

        dpi=250,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


# =====================================================================
# ERROR DISTRIBUTIONS
# =====================================================================

def collect_channel_errors(
    all_results,
):

    collected = {

        key: {
            channel: []

            for channel
            in range(3)
        }

        for key
        in MODEL_KEYS
    }

    for item in all_results:

        result = item[
            "result"
        ]

        truth = result[
            "data"
        ][
            "terrain_q"
        ]

        for key in MODEL_KEYS:

            prediction = result[
                "models"
            ][
                key
            ][
                "hill"
            ]

            for channel in range(
                3
            ):

                values = channel_error_series(
                    truth,
                    prediction,
                    channel,
                )

                collected[
                    key
                ][
                    channel
                ].extend(
                    values.tolist()
                )

    return collected


def plot_error_distributions(
    all_results,
    output_dir,
):

    collected = collect_channel_errors(
        all_results
    )

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(
            16,
            4.8,
        ),
    )

    for channel in range(
        3
    ):

        ax = axes[
            channel
        ]

        combined = []

        for key in MODEL_KEYS:

            values = np.asarray(
                collected[
                    key
                ][
                    channel
                ],
                dtype=float,
            )

            values = values[
                np.isfinite(
                    values
                )
            ]

            combined.extend(
                values.tolist()
            )

            ax.hist(
                values,

                bins=35,

                density=True,

                histtype="step",

                linewidth=2,

                label=(
                    MODEL_LABELS[
                        key
                    ]
                ),
            )

        if len(
            combined
        ) > 0:

            upper = np.percentile(
                combined,
                99.0,
            )

            if (
                np.isfinite(
                    upper
                )
                and
                upper
                >
                0
            ):

                ax.set_xlim(
                    left=0,
                    right=upper,
                )

        ax.set_title(
            (
                "Relative error "
                f"{CHANNEL_NAMES[channel]}"
            )
        )

        ax.set_xlabel(
            "Relative error"
        )

        ax.set_ylabel(
            "Density"
        )

        ax.grid(
            True,
            alpha=0.25,
        )

        ax.legend()

    figure.suptitle(
        (
            "Distribution of approximation errors "
            "over unseen bathymetry"
        ),
        fontsize=16,
    )

    figure.tight_layout()

    figure.savefig(
        output_dir
        /
        "03_ood_relative_error_distributions.png",

        dpi=250,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


# =====================================================================
# MEAN ERROR BY TERRAIN FAMILY
# =====================================================================

def family_component_errors(
    all_results,
):

    result_dict = {

        family: {

            key: {

                channel: []

                for channel
                in range(3)
            }

            for key
            in MODEL_KEYS
        }

        for family
        in OOD_FAMILIES
    }

    for item in all_results:

        family = item[
            "family"
        ]

        result = item[
            "result"
        ]

        truth = result[
            "data"
        ][
            "terrain_q"
        ]

        for key in MODEL_KEYS:

            prediction = result[
                "models"
            ][
                key
            ][
                "hill"
            ]

            for channel in range(
                3
            ):

                values = channel_error_series(
                    truth,
                    prediction,
                    channel,
                )

                result_dict[
                    family
                ][
                    key
                ][
                    channel
                ].extend(
                    values.tolist()
                )

    return result_dict


def plot_mean_error_by_family(
    all_results,
    output_dir,
):

    family_data = family_component_errors(
        all_results
    )

    x = np.arange(
        len(
            OOD_FAMILIES
        )
    )

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(
            17,
            5,
        ),
    )

    for channel in range(
        3
    ):

        ax = axes[
            channel
        ]

        for key in MODEL_KEYS:

            means = []

            for family in OOD_FAMILIES:

                values = np.asarray(
                    family_data[
                        family
                    ][
                        key
                    ][
                        channel
                    ],
                    dtype=float,
                )

                values = values[
                    np.isfinite(
                        values
                    )
                ]

                if values.size == 0:

                    means.append(
                        np.nan
                    )

                else:

                    means.append(
                        float(
                            np.mean(
                                values
                            )
                        )
                    )

            ax.plot(
                x,
                means,

                marker="o",

                label=(
                    MODEL_LABELS[
                        key
                    ]
                ),
            )

        ax.set_title(
            (
                "Mean relative error: "
                f"{CHANNEL_NAMES[channel]}"
            )
        )

        ax.set_xticks(
            x
        )

        ax.set_xticklabels(
            OOD_FAMILIES,
            rotation=35,
            ha="right",
        )

        ax.set_ylabel(
            "Mean relative error"
        )

        ax.grid(
            True,
            alpha=0.25,
        )

        ax.legend()

    figure.suptitle(
        "Dependence of prediction error on unseen terrain family",
        fontsize=16,
    )

    figure.tight_layout()

    figure.savefig(
        output_dir
        /
        "04_mean_error_by_terrain_family.png",

        dpi=250,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


# =====================================================================
# FIND WORST BATHY-CFO OOD CASE
# =====================================================================

def find_worst_case(
    all_results,
):

    worst_item = None

    worst_error = -np.inf

    for item in all_results:

        result = item[
            "result"
        ]

        truth = result[
            "data"
        ][
            "terrain_q"
        ]

        prediction = result[
            "models"
        ][
            "cfo"
        ][
            "hill"
        ]

        errors = state_error_series(
            truth,
            prediction,
        )

        if errors.size == 0:

            continue

        value = float(
            np.mean(
                errors
            )
        )

        if value > worst_error:

            worst_error = (
                value
            )

            worst_item = (
                item
            )

    return (
        worst_item,
        worst_error,
    )


# =====================================================================
# WORST-CASE SPATIAL ERROR — GINTO FIG. 11 STYLE
# =====================================================================

def plot_worst_case_spatial_error(
    all_results,
    args,
    output_dir,
):

    (
        item,
        mean_error,
    ) = find_worst_case(
        all_results
    )

    if item is None:

        print(
            "No valid case found for "
            "worst-case spatial plot."
        )

        return

    result = item[
        "result"
    ]

    data = result[
        "data"
    ]

    idx = time_index(
        data[
            "time"
        ],
        args.plot_time,
    )

    truth = data[
        "terrain_q"
    ][
        idx
    ]

    bed = data[
        "b"
    ]

    x, y = coordinates()

    figure, axes = plt.subplots(
        2,
        3,
        figsize=(
            16,
            9,
        ),
    )

    for channel in range(
        3
    ):

        maps = {}

        vmax = 0.0

        for key in MODEL_KEYS:

            prediction = result[
                "models"
            ][
                key
            ][
                "hill"
            ][
                idx
            ]

            error = np.abs(
                prediction[
                    ...,
                    channel
                ]
                -
                truth[
                    ...,
                    channel
                ]
            )

            maps[
                key
            ] = error

            vmax = max(
                vmax,
                float(
                    np.max(
                        error
                    )
                ),
            )

        for row, key in enumerate(
            MODEL_KEYS
        ):

            ax = axes[
                row,
                channel
            ]

            image = ax.imshow(
                maps[
                    key
                ].T,

                origin="lower",

                extent=[
                    X_MIN,
                    X_MAX,
                    Y_MIN,
                    Y_MAX,
                ],

                vmin=0,
                vmax=vmax,

                aspect="equal",
            )

            positive = bed[
                bed
                >
                1.0e-8
            ]

            if positive.size > 0:

                try:

                    levels = np.linspace(
                        np.min(
                            positive
                        ),
                        np.max(
                            positive
                        ),
                        6,
                    )

                    ax.contour(
                        x,
                        y,
                        bed.T,

                        levels=levels,

                        linewidths=0.6,

                        alpha=0.7,
                    )

                except Exception:

                    pass

            ax.set_title(
                (
                    f"{MODEL_LABELS[key]}\n"
                    f"|error in {CHANNEL_NAMES[channel]}|"
                )
            )

            ax.set_xlabel(
                "x"
            )

            ax.set_ylabel(
                "y"
            )

            figure.colorbar(
                image,
                ax=ax,
                shrink=0.82,
            )

    figure.suptitle(
        (
            "Spatial distribution of absolute error on "
            f"worst Bathy-CFO OOD case\n"
            f"{item['case']}, t={args.plot_time:.2f}, "
            f"Bathy-CFO mean rollout error={mean_error:.3f}"
        ),
        fontsize=15,
    )

    figure.tight_layout()

    figure.savefig(
        output_dir
        /
        "05_worst_ood_spatial_error.png",

        dpi=250,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


# =====================================================================
# SUMMARY CSV
# =====================================================================

def write_summary_csv(
    all_results,
    output_dir,
):

    rows = []

    for item in all_results:

        family = item[
            "family"
        ]

        case_name = item[
            "case"
        ]

        result = item[
            "result"
        ]

        truth = result[
            "data"
        ][
            "terrain_q"
        ]

        true_flat = result[
            "data"
        ][
            "flat_q"
        ]

        for key in MODEL_KEYS:

            prediction = result[
                "models"
            ][
                key
            ][
                "hill"
            ]

            pred_flat = result[
                "models"
            ][
                key
            ][
                "flat"
            ]

            state_errors = (
                state_error_series(
                    truth,
                    prediction,
                )
            )

            terrain_errors = (
                terrain_effect_series(
                    truth,
                    true_flat,
                    prediction,
                    pred_flat,
                )
            )

            channel_means = []

            for channel in range(
                3
            ):

                values = (
                    channel_error_series(
                        truth,
                        prediction,
                        channel,
                    )
                )

                if values.size > 0:

                    channel_means.append(
                        float(
                            np.mean(
                                values
                            )
                        )
                    )

                else:

                    channel_means.append(
                        np.nan
                    )

            rows.append(
                {
                    "family":
                        family,

                    "case":
                        case_name,

                    "model":
                        MODEL_LABELS[
                            key
                        ],

                    "mean_state_error":
                        (
                            float(
                                np.mean(
                                    state_errors
                                )
                            )
                            if
                            state_errors.size
                            >
                            0
                            else
                            np.nan
                        ),

                    "final_state_error":
                        (
                            float(
                                state_errors[
                                    -1
                                ]
                            )
                            if
                            state_errors.size
                            >
                            0
                            else
                            np.nan
                        ),

                    "mean_terrain_effect_error":
                        (
                            float(
                                np.mean(
                                    terrain_errors
                                )
                            )
                            if
                            terrain_errors.size
                            >
                            0
                            else
                            np.nan
                        ),

                    "mean_h_error":
                        channel_means[
                            0
                        ],

                    "mean_hu_error":
                        channel_means[
                            1
                        ],

                    "mean_hv_error":
                        channel_means[
                            2
                        ],
                }
            )

    path = (
        output_dir
        /
        "06_ood_summary.csv"
    )

    with open(
        path,
        "w",
        newline="",
    ) as file:

        columns = [
            "family",
            "case",
            "model",
            "mean_state_error",
            "final_state_error",
            "mean_terrain_effect_error",
            "mean_h_error",
            "mean_hu_error",
            "mean_hv_error",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


# =====================================================================
# MAIN
# =====================================================================

def main():

    args = parse_args()

    output_dir = resolve_path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------
    # Configure existing project evaluation code
    # -------------------------------------------------------------

    configure_suite()

    # -------------------------------------------------------------
    # GINTO-style training curves
    # -------------------------------------------------------------

    print()
    print(
        "=" * 80
    )
    print(
        "GENERATING TRAINING LOSS PLOTS"
    )
    print(
        "=" * 80
    )

    plot_training_losses(
        args,
        output_dir,
    )

    # -------------------------------------------------------------
    # Restore models
    # -------------------------------------------------------------

    print()
    print(
        "=" * 80
    )
    print(
        "RESTORING BATHY-CFO AND FINAL GEOMETRY-U-FNO"
    )
    print(
        "=" * 80
    )

    model_args = make_model_args(
        args
    )

    (
        methods,
        states,
    ) = suite.build_models(
        model_args
    )

    # -------------------------------------------------------------
    # OOD evaluation
    # -------------------------------------------------------------

    print()
    print(
        "=" * 80
    )
    print(
        "RUNNING OOD GEOMETRY EVALUATION"
    )
    print(
        "=" * 80
    )

    all_results = evaluate_ood(
        args,
        methods,
        states,
    )

    # -------------------------------------------------------------
    # Figures
    # -------------------------------------------------------------

    print()
    print(
        "=" * 80
    )
    print(
        "GENERATING GINTO-STYLE FIGURES"
    )
    print(
        "=" * 80
    )

    plot_ood_error_maps(
        all_results,
        args,
        output_dir,
    )

    plot_error_distributions(
        all_results,
        output_dir,
    )

    plot_mean_error_by_family(
        all_results,
        output_dir,
    )

    plot_worst_case_spatial_error(
        all_results,
        args,
        output_dir,
    )

    write_summary_csv(
        all_results,
        output_dir,
    )

    # -------------------------------------------------------------
    # Done
    # -------------------------------------------------------------

    print()
    print(
        "=" * 80
    )
    print(
        "GINTO-STYLE DIAGNOSTICS COMPLETE"
    )
    print(
        "=" * 80
    )

    print()
    print(
        "Results saved in:"
    )

    print(
        output_dir
    )

    print()

    for path in sorted(
        output_dir.glob(
            "*"
        )
    ):

        print(
            "  ",
            path.name
        )


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    main()