"""
PHYSICS-GROUNDED DIAGNOSTICS FOR FINAL PI-CFO PROJECT
=====================================================

Native 64x64
------------
PyClaw
Bathy-CFO
Final rollout-stable Geometry-U-FNO

Cross-resolution 64 -> 128
--------------------------
PyClaw64 interpolated
Bathy-CFO
Original Geo-U-FNO
Canonical Geo-U-FNO + cubic
PyClaw128

Diagnostics
-----------
1. Error versus |grad b|
2. Spatial gradient-error maps
3. E_q(t)
4. Mass drift
5. Momentum/kinetic-energy ratio
6. Cross-resolution E_q(t)
7. Cross-resolution mass drift
8. Cross-resolution momentum-energy ratio
9. Field-error versus physical-energy-error ranking
10. Geometry-distance versus terrain-effect error

No retraining is performed.
"""

from __future__ import annotations

import argparse
import csv
import sys

from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np


# =====================================================================
# PROJECT
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =====================================================================
# EXISTING PROJECT CODE
# =====================================================================

import experiments.plot_final_cfo_vs_geometry_ufno as native_suite
import experiments.run_final_zero_shot_8plots as zs
import experiments.compare_zero_shot_resampling as resampling


# =====================================================================
# CONSTANTS
# =====================================================================

RES64 = 64
RES128 = 128

XMIN = -2.5
XMAX = 2.5
YMIN = -2.5
YMAX = 2.5

LX = XMAX - XMIN
LY = YMAX - YMIN

DX64 = LX / RES64
DY64 = LY / RES64

DX128 = LX / RES128
DY128 = LY / RES128

OOD_FAMILIES = [
    "two_hills",
    "narrow_tall",
    "elongated_ridge",
    "rotated_ridge",
    "multi_hill",
]


# =====================================================================
# ARGUMENTS
# =====================================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gaussian64",
        default=(
            "data/shallow_water_bathy/"
            "gaussian_counterfactual_64.h5"
        ),
    )

    parser.add_argument(
        "--gaussian128",
        default=(
            "data/shallow_water_bathy/"
            "gaussian_counterfactual_128.h5"
        ),
    )

    parser.add_argument(
        "--ood64",
        default=(
            "data/shallow_water_bathy/"
            "swe_bathy_ood_64.h5"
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
        "--geometry-csv",
        default=(
            "results/physics_grounded/"
            "geometry_space/"
            "geometry_space_metrics.csv"
        ),
    )

    parser.add_argument(
        "--plot-time",
        type=float,
        default=0.50,
    )

    parser.add_argument(
        "--steps-per-segment",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--output-dir",
        default=(
            "results/physics_grounded/"
            "physical_diagnostics"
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
# BASIC METRICS
# =====================================================================

def relative_l2(
    truth,
    prediction,
):

    numerator = np.linalg.norm(
        (
            prediction
            -
            truth
        ).ravel()
    )

    denominator = np.linalg.norm(
        truth.ravel()
    )

    return float(
        numerator
        /
        max(
            denominator,
            1.0e-12,
        )
    )


def relative_l2_time(
    truth,
    prediction,
):

    output = []

    for index in range(
        truth.shape[0]
    ):

        output.append(
            relative_l2(
                truth[index],
                prediction[index],
            )
        )

    return np.asarray(
        output
    )


# =====================================================================
# MASS
# =====================================================================

def total_mass(
    q,
    cell_area,
):

    return (
        np.sum(
            q[..., 0],
            axis=(1, 2),
        )
        *
        cell_area
    )


def mass_drift(
    q,
    cell_area,
):

    mass = total_mass(
        q,
        cell_area,
    )

    return (
        np.abs(
            mass
            -
            mass[0]
        )
        /
        max(
            abs(
                float(
                    mass[0]
                )
            ),
            1.0e-12,
        )
    )


# =====================================================================
# MOMENTUM / KINETIC ENERGY
# =====================================================================

def momentum_energy(
    q,
    cell_area,
):

    h = np.maximum(
        q[..., 0],
        1.0e-6,
    )

    hu = q[..., 1]
    hv = q[..., 2]

    density = (
        0.5
        *
        (
            hu**2
            +
            hv**2
        )
        /
        h
    )

    return (
        np.sum(
            density,
            axis=(1, 2),
        )
        *
        cell_area
    )


def energy_ratio(
    truth,
    prediction,
    cell_area,
):

    truth_energy = (
        momentum_energy(
            truth,
            cell_area,
        )
    )

    model_energy = (
        momentum_energy(
            prediction,
            cell_area,
        )
    )

    ratio = np.full(
        truth_energy.shape,
        np.nan,
        dtype=np.float64,
    )

    valid = (
        truth_energy
        >
        1.0e-10
    )

    ratio[valid] = (
        model_energy[valid]
        /
        truth_energy[valid]
    )

    return ratio


# =====================================================================
# SPEED
# =====================================================================

def speed(
    q,
):

    h = np.maximum(
        q[..., 0],
        1.0e-6,
    )

    return np.sqrt(
        (
            q[..., 1]
            /
            h
        )**2
        +
        (
            q[..., 2]
            /
            h
        )**2
    )


# =====================================================================
# TERRAIN-EFFECT ERROR
# =====================================================================

def effect_error_time(
    true_terrain,
    true_flat,
    pred_terrain,
    pred_flat,
):

    true_effect = (
        true_terrain
        -
        true_flat
    )

    pred_effect = (
        pred_terrain
        -
        pred_flat
    )

    output = []

    for index in range(
        true_effect.shape[0]
    ):

        output.append(
            relative_l2(
                true_effect[index],
                pred_effect[index],
            )
        )

    return np.asarray(
        output
    )


# =====================================================================
# CONFIGURE NATIVE 64 MODULE
# =====================================================================

def configure_native_suite():

    native_suite.RESOLUTION = 64

    native_suite.X_MIN = XMIN
    native_suite.X_MAX = XMAX

    native_suite.Y_MIN = YMIN
    native_suite.Y_MAX = YMAX

    native_suite.DX = DX64
    native_suite.DY = DY64

    native_suite.CELL_AREA = (
        DX64
        *
        DY64
    )

    native_suite.GRAVITY = 1.0

    native_suite.configure_diag()


# =====================================================================
# NATIVE 64 MODELS
# =====================================================================

def build_native_models(
    args,
):

    configure_native_suite()

    model_args = SimpleNamespace(
        cfo_ckpt_dir=(
            args.cfo_ckpt_dir
        ),
        cfo_prefix=(
            args.cfo_prefix
        ),
        final_ckpt=(
            args.final_ckpt
        ),
        lambda_pde=0.01,
        lambda_bed=0.70,
        lambda_wb=0.10,
        wb_eta0=1.5,
    )

    cfo_method = (
        native_suite.build_cfo_method()
    )

    cfo_state = (
        native_suite.restore_cfo_state(
            cfo_method,
            model_args,
        )
    )

    final_method = (
        native_suite.build_final_method(
            model_args
        )
    )

    final_state = (
        native_suite.restore_final_state(
            final_method,
            model_args,
        )
    )

    return (
        cfo_method,
        cfo_state,
        final_method,
        final_state,
    )


# =====================================================================
# ZERO-SHOT MODELS
# =====================================================================

def build_zero_shot_models(
    args,
):

    # -------------------------------------------------------------
    # BATHY-CFO
    # -------------------------------------------------------------

    cfo_method = (
        zs.build_cfo_method()
    )

    cfo_state = (
        zs.restore_cfo_state(
            cfo_method,
            args,
        )
    )

    # -------------------------------------------------------------
    # ORIGINAL GEO-U-FNO
    # Direct U-Net evaluation at 128.
    # -------------------------------------------------------------

    original_method = (
        resampling.build_method(
            canonical_resolution=None,
            downsample_mode="area",
            upsample_mode="linear",
            native_blend=0.0,
        )
    )

    original_state = (
        resampling.restore_state(
            original_method,
            args.final_ckpt,
        )
    )

    # -------------------------------------------------------------
    # FINAL CANONICAL MODEL
    # 128 -> 64 area
    # U-Net at 64
    # 64 -> 128 cubic
    # -------------------------------------------------------------

    canonical_method = (
        resampling.build_method(
            canonical_resolution=64,
            downsample_mode="area",
            upsample_mode="cubic",
            native_blend=0.0,
        )
    )

    canonical_state = (
        resampling.restore_state(
            canonical_method,
            args.final_ckpt,
        )
    )

    return (
        cfo_method,
        cfo_state,
        original_method,
        original_state,
        canonical_method,
        canonical_state,
    )


# =====================================================================
# ROLLOUT TERRAIN + FLAT
# =====================================================================

def rollout_pair(
    method,
    state,
    pair,
    *,
    steps,
):

    terrain = (
        zs.model_rollout(
            method,
            state,
            pair[
                "terrain"
            ][
                "q"
            ],
            pair[
                "terrain"
            ][
                "b"
            ],
            steps_per_segment=steps,
        )
    )

    flat = (
        zs.model_rollout(
            method,
            state,
            pair[
                "flat"
            ][
                "q"
            ],
            pair[
                "flat"
            ][
                "b"
            ],
            steps_per_segment=steps,
        )
    )

    return {
        "terrain": terrain,
        "flat": flat,
    }


# =====================================================================
# GRADIENT MAGNITUDE
# =====================================================================

def bathymetry_gradient(
    bed,
    dx,
    dy,
):

    bx = np.gradient(
        bed,
        dx,
        axis=0,
        edge_order=2,
    )

    by = np.gradient(
        bed,
        dy,
        axis=1,
        edge_order=2,
    )

    return np.sqrt(
        bx**2
        +
        by**2
    )


# =====================================================================
# ERROR VERSUS GRADIENT
# =====================================================================

def gradient_binned_error(
    bed,
    truth_effect,
    prediction_effect,
    dx,
    dy,
):

    gradient = (
        bathymetry_gradient(
            bed,
            dx,
            dy,
        )
    )

    active = (
        bed
        >
        0.02
        *
        np.max(bed)
    )

    values = gradient[
        active
    ]

    quantile_levels = [
        0.00,
        0.25,
        0.50,
        0.75,
        0.90,
        1.00,
    ]

    edges = np.quantile(
        values,
        quantile_levels,
    )

    channel_scale = np.sqrt(
        np.mean(
            truth_effect**2,
            axis=(0, 1),
        )
    )

    channel_scale = np.maximum(
        channel_scale,
        1.0e-8,
    )

    normalized_difference = (
        (
            prediction_effect
            -
            truth_effect
        )
        /
        channel_scale[
            None,
            None,
            :
        ]
    )

    local_error = np.sqrt(
        np.sum(
            normalized_difference**2,
            axis=-1,
        )
    )

    x_values = []
    y_values = []
    counts = []

    gradient_max = max(
        float(np.max(gradient)),
        1.0e-12,
    )

    for index in range(
        len(edges) - 1
    ):

        low = edges[index]
        high = edges[index + 1]

        if index == len(edges) - 2:

            mask = (
                active
                &
                (gradient >= low)
                &
                (gradient <= high)
            )

        else:

            mask = (
                active
                &
                (gradient >= low)
                &
                (gradient < high)
            )

        if np.sum(mask) == 0:
            continue

        x_values.append(
            float(
                np.mean(
                    gradient[mask]
                )
                /
                gradient_max
            )
        )

        y_values.append(
            float(
                np.mean(
                    local_error[mask]
                )
            )
        )

        counts.append(
            int(
                np.sum(mask)
            )
        )

    return (
        np.asarray(x_values),
        np.asarray(y_values),
        np.asarray(counts),
        gradient,
        local_error,
    )


# =====================================================================
# READ GEOMETRY DISTANCES
# =====================================================================

def read_geometry_distances(
    path,
):

    path = resolve(path)

    if not path.exists():
        return {}

    output = {}

    with open(
        path,
        "r",
        newline="",
    ) as file:

        reader = csv.DictReader(
            file
        )

        for row in reader:

            output[
                row["case"]
            ] = float(
                row[
                    "nearest_training_distance_raw"
                ]
            )

    return output


# =====================================================================
# LOOK UP CASE DISTANCE
# =====================================================================

def find_distance(
    mapping,
    case_name,
    family,
):

    if case_name in mapping:
        return mapping[case_name]

    candidates = [
        value
        for key, value
        in mapping.items()
        if key.startswith(
            family + "_"
        )
    ]

    if candidates:
        return candidates[0]

    return np.nan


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

    print()
    print("=" * 78)
    print("BUILDING NATIVE 64 MODELS")
    print("=" * 78)

    (
        native_cfo_method,
        native_cfo_state,
        native_final_method,
        native_final_state,
    ) = build_native_models(
        args
    )

    # =================================================================
    # NATIVE CENTER GAUSSIAN
    # =================================================================

    pair64 = zs.load_pair(
        args.gaussian64,
        "hill_center",
    )

    native_cfo = rollout_pair(
        native_cfo_method,
        native_cfo_state,
        pair64,
        steps=args.steps_per_segment,
    )

    native_final = rollout_pair(
        native_final_method,
        native_final_state,
        pair64,
        steps=args.steps_per_segment,
    )

    truth64 = pair64[
        "terrain"
    ][
        "q"
    ]

    flat64 = pair64[
        "flat"
    ][
        "q"
    ]

    time64 = pair64[
        "terrain"
    ][
        "time"
    ]

    bed64 = pair64[
        "terrain"
    ][
        "b"
    ]

    # =================================================================
    # FIGURES 1/2 — ERROR VERSUS |GRAD b|
    # =================================================================

    time_index = int(
        np.argmin(
            np.abs(
                time64
                -
                args.plot_time
            )
        )
    )

    true_effect = (
        truth64[
            time_index
        ]
        -
        flat64[
            time_index
        ]
    )

    cfo_effect = (
        native_cfo[
            "terrain"
        ][
            time_index
        ]
        -
        native_cfo[
            "flat"
        ][
            time_index
        ]
    )

    final_effect = (
        native_final[
            "terrain"
        ][
            time_index
        ]
        -
        native_final[
            "flat"
        ][
            time_index
        ]
    )

    (
        x_cfo,
        y_cfo,
        count_cfo,
        gradient,
        cfo_local_error,
    ) = gradient_binned_error(
        bed64,
        true_effect,
        cfo_effect,
        DX64,
        DY64,
    )

    (
        x_final,
        y_final,
        count_final,
        _,
        final_local_error,
    ) = gradient_binned_error(
        bed64,
        true_effect,
        final_effect,
        DX64,
        DY64,
    )

    fig, ax = plt.subplots(
        figsize=(8.5, 6)
    )

    ax.plot(
        x_cfo,
        y_cfo,
        marker="o",
        linewidth=2,
        label="Bathy-CFO",
    )

    ax.plot(
        x_final,
        y_final,
        marker="o",
        linewidth=2,
        label="Final Geometry-U-FNO",
    )

    ax.set_xlabel(
        r"Normalized bathymetry gradient $|\nabla b|/|\nabla b|_{\max}$"
    )

    ax.set_ylabel(
        "Mean normalized local terrain-effect error"
    )

    ax.set_title(
        r"Model error versus local bathymetry gradient, "
        f"$t={time64[time_index]:.2f}$"
    )

    ax.grid(
        alpha=0.25
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        /
        "01_error_vs_bathymetry_gradient.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Spatial map

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14, 4.5),
    )

    extent = [
        XMIN,
        XMAX,
        YMIN,
        YMAX,
    ]

    image = axes[0].imshow(
        gradient.T,
        origin="lower",
        extent=extent,
        aspect="equal",
    )

    axes[0].set_title(
        r"$|\nabla b|$"
    )

    fig.colorbar(
        image,
        ax=axes[0],
    )

    vmax = max(
        float(
            np.percentile(
                cfo_local_error,
                99,
            )
        ),
        float(
            np.percentile(
                final_local_error,
                99,
            )
        ),
    )

    image = axes[1].imshow(
        cfo_local_error.T,
        origin="lower",
        extent=extent,
        aspect="equal",
        vmin=0,
        vmax=vmax,
    )

    axes[1].set_title(
        "Bathy-CFO local error"
    )

    fig.colorbar(
        image,
        ax=axes[1],
    )

    image = axes[2].imshow(
        final_local_error.T,
        origin="lower",
        extent=extent,
        aspect="equal",
        vmin=0,
        vmax=vmax,
    )

    axes[2].set_title(
        "Final Geometry-U-FNO local error"
    )

    fig.colorbar(
        image,
        ax=axes[2],
    )

    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.suptitle(
        "Where do terrain-response errors occur?"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        /
        "02_gradient_error_maps.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

    # =================================================================
    # FIGURE 3 — NATIVE E_q(t)
    # =================================================================

    native_cfo_eq = (
        relative_l2_time(
            truth64,
            native_cfo["terrain"],
        )
    )

    native_final_eq = (
        relative_l2_time(
            truth64,
            native_final["terrain"],
        )
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.plot(
        time64,
        native_cfo_eq,
        label="Bathy-CFO",
        linewidth=2,
    )

    ax.plot(
        time64,
        native_final_eq,
        label="Final Geometry-U-FNO",
        linewidth=2,
    )

    ax.plot(
        time64,
        np.zeros_like(time64),
        linestyle="--",
        label="PyClaw reference",
    )

    ax.set_xlabel("Time")
    ax.set_ylabel(r"$E_q(t)$")

    ax.set_title(
        r"Native $64\times64$ state error through rollout"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        /
        "03_native_Eq_vs_time.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

    # =================================================================
    # FIGURE 4 — MASS DRIFT
    # =================================================================

    area64 = DX64 * DY64

    truth_mass = mass_drift(
        truth64,
        area64,
    )

    cfo_mass = mass_drift(
        native_cfo["terrain"],
        area64,
    )

    final_mass = mass_drift(
        native_final["terrain"],
        area64,
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.plot(
        time64,
        truth_mass,
        label="PyClaw",
    )

    ax.plot(
        time64,
        cfo_mass,
        label="Bathy-CFO",
    )

    ax.plot(
        time64,
        final_mass,
        label="Final Geometry-U-FNO",
    )

    ax.set_xlabel("Time")

    ax.set_ylabel(
        "Relative mass drift"
    )

    ax.set_title(
        r"Native $64\times64$ mass conservation"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        /
        "04_native_mass_drift.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

    # =================================================================
    # FIGURE 5 — MOMENTUM ENERGY
    # =================================================================

    cfo_energy_ratio = energy_ratio(
        truth64,
        native_cfo["terrain"],
        area64,
    )

    final_energy_ratio = energy_ratio(
        truth64,
        native_final["terrain"],
        area64,
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.plot(
        time64,
        np.ones_like(time64),
        linestyle="--",
        label="PyClaw ratio = 1",
    )

    ax.plot(
        time64,
        cfo_energy_ratio,
        label="Bathy-CFO",
    )

    ax.plot(
        time64,
        final_energy_ratio,
        label="Final Geometry-U-FNO",
    )

    ax.set_xlabel("Time")

    ax.set_ylabel(
        r"$K_{\mathrm{model}}/K_{\mathrm{PyClaw}}$"
    )

    ax.set_title(
        "Momentum-energy preservation through rollout"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        /
        "05_native_momentum_energy_ratio.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

    # =================================================================
    # ZERO-SHOT MODELS
    # =================================================================

    print()
    print("=" * 78)
    print("BUILDING ZERO-SHOT 128 MODELS")
    print("=" * 78)

    (
        zero_cfo_method,
        zero_cfo_state,
        original_method,
        original_state,
        canonical_method,
        canonical_state,
    ) = build_zero_shot_models(
        args
    )

    pair64_zs = zs.load_pair(
        args.gaussian64,
        "hill_center",
    )

    pair128 = zs.load_pair(
        args.gaussian128,
        "hill_center",
    )

    zero_cfo = rollout_pair(
        zero_cfo_method,
        zero_cfo_state,
        pair128,
        steps=args.steps_per_segment,
    )

    zero_original = rollout_pair(
        original_method,
        original_state,
        pair128,
        steps=args.steps_per_segment,
    )

    zero_canonical = rollout_pair(
        canonical_method,
        canonical_state,
        pair128,
        steps=args.steps_per_segment,
    )

    truth128 = (
        pair128[
            "terrain"
        ][
            "q"
        ]
    )

    time128 = (
        pair128[
            "terrain"
        ][
            "time"
        ]
    )

    pyclaw64_interp = (
        zs.interpolate_state(
            pair64_zs[
                "terrain"
            ][
                "q"
            ],
            pair64_zs[
                "terrain"
            ][
                "x"
            ],
            pair64_zs[
                "terrain"
            ][
                "y"
            ],
            pair128[
                "terrain"
            ][
                "x"
            ],
            pair128[
                "terrain"
            ][
                "y"
            ],
        )
    )

    # =================================================================
    # FIGURE 6 — CROSS-RES E_q
    # =================================================================

    cross_methods = {
        "PyClaw64 interp":
            pyclaw64_interp,

        "Bathy-CFO":
            zero_cfo[
                "terrain"
            ],

        "Original Geo-U-FNO":
            zero_original[
                "terrain"
            ],

        "Canonical + cubic":
            zero_canonical[
                "terrain"
            ],
    }

    fig, ax = plt.subplots(
        figsize=(9.5, 6)
    )

    cross_eq = {}

    for label, prediction in (
        cross_methods.items()
    ):

        error = relative_l2_time(
            truth128,
            prediction,
        )

        cross_eq[label] = error

        ax.plot(
            time128,
            error,
            label=label,
            linewidth=2,
        )

    ax.plot(
        time128,
        np.zeros_like(time128),
        linestyle="--",
        label="PyClaw128",
    )

    ax.set_xlabel("Time")
    ax.set_ylabel(r"$E_q(t)$")

    ax.set_title(
        r"Physical state error during "
        r"$64\rightarrow128$ zero-shot rollout"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        /
        "06_cross_resolution_Eq_vs_time.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

    # =================================================================
    # FIGURE 7 — CROSS-RES MASS DRIFT
    # =================================================================

    area128 = (
        DX128
        *
        DY128
    )

    fig, ax = plt.subplots(
        figsize=(9.5, 6)
    )

    truth128_mass = mass_drift(
        truth128,
        area128,
    )

    ax.plot(
        time128,
        truth128_mass,
        label="PyClaw128",
    )

    cross_mass = {}

    for label, prediction in (
        cross_methods.items()
    ):

        drift = mass_drift(
            prediction,
            area128,
        )

        cross_mass[label] = drift

        ax.plot(
            time128,
            drift,
            label=label,
        )

    ax.set_xlabel("Time")

    ax.set_ylabel(
        "Relative mass drift"
    )

    ax.set_title(
        r"Mass conservation during "
        r"$64\rightarrow128$ transfer"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        /
        "07_cross_resolution_mass_drift.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

    # =================================================================
    # FIGURE 8 — CROSS-RES ENERGY RATIO
    # =================================================================

    fig, ax = plt.subplots(
        figsize=(9.5, 6)
    )

    ax.plot(
        time128,
        np.ones_like(time128),
        linestyle="--",
        label="PyClaw128 ratio = 1",
    )

    cross_energy = {}

    for label, prediction in (
        cross_methods.items()
    ):

        ratio = energy_ratio(
            truth128,
            prediction,
            area128,
        )

        cross_energy[label] = ratio

        ax.plot(
            time128,
            ratio,
            label=label,
        )

    ax.set_xlabel("Time")

    ax.set_ylabel(
        r"$K_{\mathrm{model}}/"
        r"K_{\mathrm{PyClaw128}}$"
    )

    ax.set_title(
        r"Momentum-energy preservation during "
        r"$64\rightarrow128$ transfer"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        /
        "08_cross_resolution_energy_ratio.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

    # =================================================================
    # FIGURE 9 — FIELD SCORE VERSUS PHYSICAL SCORE
    # Similar idea to today's paper.
    # =================================================================

    figure_methods = {
        "Native Bathy-CFO":
            (
                truth64,
                native_cfo["terrain"],
                area64,
            ),

        "Native Final Geo-U-FNO":
            (
                truth64,
                native_final["terrain"],
                area64,
            ),

        "Zero-shot Bathy-CFO":
            (
                truth128,
                zero_cfo["terrain"],
                area128,
            ),

        "Zero-shot Original Geo-U-FNO":
            (
                truth128,
                zero_original["terrain"],
                area128,
            ),

        "Zero-shot Canonical+cubic":
            (
                truth128,
                zero_canonical["terrain"],
                area128,
            ),
    }

    ranking_rows = []

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    for (
        label,
        (
            truth,
            prediction,
            area,
        ),
    ) in figure_methods.items():

        field_error = relative_l2(
            truth,
            prediction,
        )

        ratio = energy_ratio(
            truth,
            prediction,
            area,
        )

        physical_error = float(
            np.nanmean(
                np.abs(
                    ratio
                    -
                    1.0
                )
            )
        )

        ranking_rows.append({
            "method": label,
            "field_error": field_error,
            "energy_ratio_error":
                physical_error,
        })

        ax.scatter(
            field_error,
            physical_error,
            s=90,
        )

        ax.annotate(
            label,
            (
                field_error,
                physical_error,
            ),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8,
        )

    ax.set_xlabel(
        "Global relative state error"
    )

    ax.set_ylabel(
        r"Mean $|K_{\mathrm{model}}/"
        r"K_{\mathrm{PyClaw}}-1|$"
    )

    ax.set_title(
        "Field accuracy versus physical-energy accuracy"
    )

    ax.grid(
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        /
        "09_field_error_vs_physical_error.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

    # =================================================================
    # FIGURE 10 — GINTO-STYLE DISTANCE VS OOD ERROR
    # =================================================================

    geometry_distance = (
        read_geometry_distances(
            args.geometry_csv
        )
    )

    distance_rows = []

    if geometry_distance:

        for family in OOD_FAMILIES:

            print()
            print(
                "OOD geometry-distance evaluation:",
                family,
            )

            pair = zs.load_pair(
                args.ood64,
                family,
            )

            cfo_prediction = (
                rollout_pair(
                    native_cfo_method,
                    native_cfo_state,
                    pair,
                    steps=args.steps_per_segment,
                )
            )

            final_prediction = (
                rollout_pair(
                    native_final_method,
                    native_final_state,
                    pair,
                    steps=args.steps_per_segment,
                )
            )

            cfo_effect_error = (
                effect_error_time(
                    pair[
                        "terrain"
                    ][
                        "q"
                    ],
                    pair[
                        "flat"
                    ][
                        "q"
                    ],
                    cfo_prediction[
                        "terrain"
                    ],
                    cfo_prediction[
                        "flat"
                    ],
                )
            )

            final_effect_error = (
                effect_error_time(
                    pair[
                        "terrain"
                    ][
                        "q"
                    ],
                    pair[
                        "flat"
                    ][
                        "q"
                    ],
                    final_prediction[
                        "terrain"
                    ],
                    final_prediction[
                        "flat"
                    ],
                )
            )

            actual_name = (
                pair[
                    "terrain"
                ][
                    "name"
                ]
            )

            distance = find_distance(
                geometry_distance,
                actual_name,
                family,
            )

            distance_rows.append({
                "family": family,
                "case": actual_name,
                "distance": distance,
                "cfo_effect_error":
                    float(
                        np.mean(
                            cfo_effect_error[1:]
                        )
                    ),
                "final_effect_error":
                    float(
                        np.mean(
                            final_effect_error[1:]
                        )
                    ),
            })

        fig, ax = plt.subplots(
            figsize=(8.5, 6)
        )

        for row in distance_rows:

            ax.scatter(
                row["distance"],
                row["cfo_effect_error"],
                marker="o",
                s=85,
            )

            ax.scatter(
                row["distance"],
                row["final_effect_error"],
                marker="X",
                s=85,
            )

            ax.annotate(
                row["family"],
                (
                    row["distance"],
                    row[
                        "final_effect_error"
                    ],
                ),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
            )

        # Dummy points only for legend

        ax.scatter(
            [],
            [],
            marker="o",
            label="Bathy-CFO",
        )

        ax.scatter(
            [],
            [],
            marker="X",
            label="Final Geometry-U-FNO",
        )

        ax.set_xlabel(
            "Nearest training geometry distance"
        )

        ax.set_ylabel(
            "Mean relative terrain-effect error"
        )

        ax.set_title(
            "OOD error versus distance "
            "from training geometry space"
        )

        ax.grid(
            alpha=0.25
        )

        ax.legend()

        fig.tight_layout()

        fig.savefig(
            output_dir
            /
            "10_geometry_distance_vs_ood_error.png",
            dpi=250,
            bbox_inches="tight",
        )

        plt.close(fig)

    # =================================================================
    # SAVE GRADIENT TABLE
    # =================================================================

    with open(
        output_dir
        /
        "gradient_error_bins.csv",
        "w",
        newline="",
    ) as file:

        writer = csv.writer(
            file
        )

        writer.writerow([
            "normalized_gradient",
            "bathy_cfo_error",
            "geometry_ufno_error",
            "cell_count",
        ])

        for index in range(
            len(x_cfo)
        ):

            writer.writerow([
                x_cfo[index],
                y_cfo[index],
                y_final[index],
                count_cfo[index],
            ])

    # =================================================================
    # SAVE PHYSICAL SUMMARY
    # =================================================================

    summary_rows = []

    summary_methods = {
        "native_bathy_cfo":
            (
                truth64,
                native_cfo["terrain"],
                area64,
            ),

        "native_final_geometry_ufno":
            (
                truth64,
                native_final["terrain"],
                area64,
            ),

        "zero_pyclaw64_interp":
            (
                truth128,
                pyclaw64_interp,
                area128,
            ),

        "zero_bathy_cfo":
            (
                truth128,
                zero_cfo["terrain"],
                area128,
            ),

        "zero_original_geometry_ufno":
            (
                truth128,
                zero_original["terrain"],
                area128,
            ),

        "zero_canonical_cubic":
            (
                truth128,
                zero_canonical["terrain"],
                area128,
            ),
    }

    for label, (
        truth,
        prediction,
        area,
    ) in summary_methods.items():

        eq = relative_l2_time(
            truth,
            prediction,
        )

        drift = mass_drift(
            prediction,
            area,
        )

        ratio = energy_ratio(
            truth,
            prediction,
            area,
        )

        summary_rows.append({
            "method": label,

            "global_rel_l2":
                relative_l2(
                    truth,
                    prediction,
                ),

            "mean_Eq":
                float(
                    np.mean(eq)
                ),

            "final_Eq":
                float(
                    eq[-1]
                ),

            "max_mass_drift":
                float(
                    np.max(drift)
                ),

            "final_mass_drift":
                float(
                    drift[-1]
                ),

            "mean_energy_ratio_error":
                float(
                    np.nanmean(
                        np.abs(
                            ratio
                            -
                            1.0
                        )
                    )
                ),

            "final_energy_ratio":
                float(
                    ratio[-1]
                ),
        })

    with open(
        output_dir
        /
        "physical_metrics_summary.csv",
        "w",
        newline="",
    ) as file:

        fieldnames = list(
            summary_rows[0].keys()
        )

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            summary_rows
        )

    if distance_rows:

        with open(
            output_dir
            /
            "ood_geometry_distance_vs_error.csv",
            "w",
            newline="",
        ) as file:

            fieldnames = list(
                distance_rows[0].keys()
            )

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()

            writer.writerows(
                distance_rows
            )

    print()
    print("=" * 78)
    print("PHYSICS-GROUNDED DIAGNOSTICS COMPLETE")
    print("=" * 78)
    print("Output:", output_dir)


if __name__ == "__main__":
    main()