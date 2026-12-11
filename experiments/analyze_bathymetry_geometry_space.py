"""
BATHYMETRY GEOMETRY-SPACE ANALYSIS
==================================

Purpose
-------
Quantify whether the OOD bathymetries are geometrically different
from the single-Gaussian training distribution.

Inspired by geometry-space analyses used for geometry-generalizing
neural operators such as GINTO.

We construct the same geometric information used by our model:

    [b, b_x, b_y]

and analyze it in a reduced geometry space.

Outputs
-------
01_geometry_space_pca.png
02_nearest_training_distance.png
03_geometry_distance_distribution.png
04_geometry_feature_heatmap.png

geometry_space_metrics.csv
geometry_feature_table.csv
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


from utils.bathy_data import load_bathymetry_dataset


# =====================================================================
# CONSTANTS
# =====================================================================

OOD_FAMILIES = [
    "two_hills",
    "narrow_tall",
    "elongated_ridge",
    "rotated_ridge",
    "multi_hill",
]

GAUSSIAN_CASES = [
    "hill_left",
    "hill_center",
    "hill_right",
]


# =====================================================================
# ARGUMENTS
# =====================================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--id-data",
        default=(
            "data/shallow_water_bathy/"
            "swe_bathy_64_id.h5"
        ),
    )

    parser.add_argument(
        "--gaussian-data",
        default=(
            "data/shallow_water_bathy/"
            "gaussian_counterfactual_64.h5"
        ),
    )

    parser.add_argument(
        "--ood-data",
        default=(
            "data/shallow_water_bathy/"
            "swe_bathy_ood_64.h5"
        ),
    )

    parser.add_argument(
        "--latent-resolution",
        type=int,
        default=16,
        help=(
            "Resolution used to construct compact "
            "[b,bx,by] geometry vectors."
        ),
    )

    parser.add_argument(
        "--distance-components",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--output-dir",
        default=(
            "results/physics_grounded/"
            "geometry_space"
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
# NORMALIZE BATHYMETRY ARRAY
# =====================================================================

def normalize_bed_array(array):

    array = np.asarray(
        array,
        dtype=np.float64,
    )

    if (
        array.ndim >= 1
        and
        array.shape[-1] == 1
    ):
        array = array[..., 0]

    if array.ndim == 2:
        array = array[None, ...]

    if array.ndim != 3:
        raise ValueError(
            "Expected bathymetry array with "
            f"shape (N,nx,ny), got {array.shape}"
        )

    return array


# =====================================================================
# LOAD TRAINING / ID BEDS
# =====================================================================

def load_id_beds(path):

    dataset = load_bathymetry_dataset(
        resolve(path)
    )

    records = []

    for split in [
        "train",
        "eval",
        "test_id",
    ]:

        if split not in dataset:
            continue

        beds = normalize_bed_array(
            dataset[split]["bathymetry"]
        )

        for index, bed in enumerate(beds):

            records.append({
                "source": "id",
                "family": split,
                "case": f"{split}_{index:03d}",
                "bed": bed,
            })

    return (
        records,
        np.asarray(dataset["x"]),
        np.asarray(dataset["y"]),
    )


# =====================================================================
# LOAD CASE-BASED HDF5
# =====================================================================

def load_case_beds(
    path,
    *,
    source,
    families,
):

    path = resolve(path)

    records = []

    with h5py.File(path, "r") as h5:

        if "cases" not in h5:
            raise RuntimeError(
                f"{path} does not contain cases/"
            )

        x = np.asarray(
            h5["x"],
            dtype=np.float64,
        )

        y = np.asarray(
            h5["y"],
            dtype=np.float64,
        )

        for case_name in sorted(
            h5["cases"].keys()
        ):

            matched_family = None

            for family in families:

                if (
                    case_name == family
                    or
                    case_name.startswith(
                        family + "_"
                    )
                ):

                    matched_family = family
                    break

            if matched_family is None:
                continue

            bed = np.asarray(
                h5[
                    f"cases/"
                    f"{case_name}/"
                    f"bathymetry"
                ],
                dtype=np.float64,
            )

            while bed.ndim > 2:

                if (
                    bed.ndim == 3
                    and
                    bed.shape[-1] == 1
                ):
                    bed = bed[..., 0]
                else:
                    bed = bed[0]

            records.append({
                "source": source,
                "family": matched_family,
                "case": case_name,
                "bed": bed,
            })

    return (
        records,
        x,
        y,
    )


# =====================================================================
# DERIVATIVES
# =====================================================================

def geometry_fields(
    bed,
    x,
    y,
):

    dx = float(
        np.mean(np.diff(x))
    )

    dy = float(
        np.mean(np.diff(y))
    )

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

    return (
        bed,
        bx,
        by,
    )


# =====================================================================
# BLOCK MEAN
# =====================================================================

def block_mean(
    field,
    target_resolution,
):

    nx, ny = field.shape

    if (
        nx == target_resolution
        and
        ny == target_resolution
    ):
        return field

    if (
        nx % target_resolution != 0
        or
        ny % target_resolution != 0
    ):

        raise ValueError(
            "Resolution must divide exactly "
            "for geometry-space downsampling."
        )

    sx = nx // target_resolution
    sy = ny // target_resolution

    return (
        field.reshape(
            target_resolution,
            sx,
            target_resolution,
            sy,
        )
        .mean(axis=(1, 3))
    )


# =====================================================================
# DISTRIBUTED GEOMETRY TENSOR
# =====================================================================

def compact_geometry_tensor(
    bed,
    x,
    y,
    target_resolution,
):

    b, bx, by = geometry_fields(
        bed,
        x,
        y,
    )

    b = block_mean(
        b,
        target_resolution,
    )

    bx = block_mean(
        bx,
        target_resolution,
    )

    by = block_mean(
        by,
        target_resolution,
    )

    return np.stack(
        [
            b,
            bx,
            by,
        ],
        axis=-1,
    )


# =====================================================================
# SIMPLE INTERPRETABLE TERRAIN FEATURES
# =====================================================================

def terrain_features(
    bed,
    x,
    y,
):

    b, bx, by = geometry_fields(
        bed,
        x,
        y,
    )

    grad = np.sqrt(
        bx**2 + by**2
    )

    dx = float(
        np.mean(np.diff(x))
    )

    dy = float(
        np.mean(np.diff(y))
    )

    bxx = np.gradient(
        bx,
        dx,
        axis=0,
        edge_order=2,
    )

    byy = np.gradient(
        by,
        dy,
        axis=1,
        edge_order=2,
    )

    laplacian = (
        bxx + byy
    )

    X, Y = np.meshgrid(
        x,
        y,
        indexing="ij",
    )

    weight = np.maximum(
        bed,
        0.0,
    )

    total_weight = max(
        float(np.sum(weight)),
        1.0e-12,
    )

    xc = float(
        np.sum(weight * X)
        /
        total_weight
    )

    yc = float(
        np.sum(weight * Y)
        /
        total_weight
    )

    dx_center = X - xc
    dy_center = Y - yc

    cov_xx = float(
        np.sum(
            weight
            *
            dx_center**2
        )
        /
        total_weight
    )

    cov_yy = float(
        np.sum(
            weight
            *
            dy_center**2
        )
        /
        total_weight
    )

    cov_xy = float(
        np.sum(
            weight
            *
            dx_center
            *
            dy_center
        )
        /
        total_weight
    )

    covariance = np.asarray([
        [cov_xx, cov_xy],
        [cov_xy, cov_yy],
    ])

    eigenvalues = np.linalg.eigvalsh(
        covariance
    )

    eigenvalues = np.maximum(
        eigenvalues,
        0.0,
    )

    spread_minor = float(
        np.sqrt(eigenvalues[0])
    )

    spread_major = float(
        np.sqrt(eigenvalues[-1])
    )

    anisotropy = (
        spread_major
        /
        max(
            spread_minor,
            1.0e-8,
        )
    )

    bmax = max(
        float(np.max(bed)),
        1.0e-12,
    )

    fraction_10 = float(
        np.mean(
            bed
            >
            0.10 * bmax
        )
    )

    fraction_50 = float(
        np.mean(
            bed
            >
            0.50 * bmax
        )
    )

    return {
        "max_b":
            float(np.max(bed)),

        "mean_b":
            float(np.mean(bed)),

        "std_b":
            float(np.std(bed)),

        "l2_b":
            float(
                np.sqrt(
                    np.mean(
                        bed**2
                    )
                )
            ),

        "grad_mean":
            float(np.mean(grad)),

        "grad_rms":
            float(
                np.sqrt(
                    np.mean(
                        grad**2
                    )
                )
            ),

        "grad_max":
            float(np.max(grad)),

        "laplacian_rms":
            float(
                np.sqrt(
                    np.mean(
                        laplacian**2
                    )
                )
            ),

        "centroid_x":
            xc,

        "centroid_y":
            yc,

        "spread_minor":
            spread_minor,

        "spread_major":
            spread_major,

        "anisotropy":
            anisotropy,

        "area_above_10pct":
            fraction_10,

        "area_above_50pct":
            fraction_50,

        "total_variation":
            float(np.mean(grad)),
    }


# =====================================================================
# PCA
# =====================================================================

def fit_pca(
    train_vectors,
):

    mean = np.mean(
        train_vectors,
        axis=0,
    )

    centered = (
        train_vectors
        -
        mean
    )

    _, singular_values, vt = (
        np.linalg.svd(
            centered,
            full_matrices=False,
        )
    )

    variance = (
        singular_values**2
    )

    explained = (
        variance
        /
        max(
            float(np.sum(variance)),
            1.0e-12,
        )
    )

    return (
        mean,
        vt,
        explained,
    )


# =====================================================================
# NEAREST TRAINING DISTANCE
# =====================================================================

def nearest_training_distance(
    point,
    training_points,
):

    difference = (
        training_points
        -
        point[None, :]
    )

    distance = np.sqrt(
        np.sum(
            difference**2,
            axis=1,
        )
        /
        max(
            point.size,
            1,
        )
    )

    return float(
        np.min(distance)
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

    # -----------------------------------------------------------------
    # LOAD GEOMETRIES
    # -----------------------------------------------------------------

    id_records, x, y = (
        load_id_beds(
            args.id_data
        )
    )

    gaussian_records, xg, yg = (
        load_case_beds(
            args.gaussian_data,
            source="gaussian_counterfactual",
            families=GAUSSIAN_CASES,
        )
    )

    ood_records, xo, yo = (
        load_case_beds(
            args.ood_data,
            source="ood",
            families=OOD_FAMILIES,
        )
    )

    if not (
        np.allclose(x, xg)
        and
        np.allclose(y, yg)
        and
        np.allclose(x, xo)
        and
        np.allclose(y, yo)
    ):
        raise ValueError(
            "Geometry datasets use "
            "different grids."
        )

    all_records = (
        id_records
        +
        gaussian_records
        +
        ood_records
    )

    train_records = [
        record
        for record in id_records
        if record["family"] == "train"
    ]

    if len(train_records) < 2:

        raise RuntimeError(
            "Need at least two training terrains."
        )

    # -----------------------------------------------------------------
    # CONSTRUCT [b,bx,by] TENSORS
    # -----------------------------------------------------------------

    for record in all_records:

        record["geometry_tensor"] = (
            compact_geometry_tensor(
                record["bed"],
                x,
                y,
                args.latent_resolution,
            )
        )

        record["features"] = (
            terrain_features(
                record["bed"],
                x,
                y,
            )
        )

    train_tensors = np.stack([
        record["geometry_tensor"]
        for record in train_records
    ])

    # Channel-wise normalization from TRAINING data only.

    channel_mean = np.mean(
        train_tensors,
        axis=(0, 1, 2),
        keepdims=True,
    )

    channel_std = np.std(
        train_tensors,
        axis=(0, 1, 2),
        keepdims=True,
    )

    channel_std = np.maximum(
        channel_std,
        1.0e-8,
    )

    for record in all_records:

        tensor = (
            (
                record["geometry_tensor"]
                -
                channel_mean[0]
            )
            /
            channel_std[0]
        )

        record["geometry_vector"] = (
            tensor.reshape(-1)
        )

    train_vectors = np.stack([
        record["geometry_vector"]
        for record in train_records
    ])

    all_vectors = np.stack([
        record["geometry_vector"]
        for record in all_records
    ])

    # -----------------------------------------------------------------
    # PCA FIT ONLY ON TRAINING GEOMETRIES
    # -----------------------------------------------------------------

    pca_mean, components, explained = (
        fit_pca(
            train_vectors
        )
    )

    number_components = min(
        args.distance_components,
        components.shape[0],
    )

    projected_all = (
        (
            all_vectors
            -
            pca_mean
        )
        @
        components[
            :number_components
        ].T
    )

    projected_train = (
        (
            train_vectors
            -
            pca_mean
        )
        @
        components[
            :number_components
        ].T
    )

    for index, record in enumerate(
        all_records
    ):

        record["pc"] = (
            projected_all[index]
        )

        if (
            record["source"] == "id"
            and
            record["family"] == "train"
        ):

            train_index = train_records.index(
                record
            )

            other_train = np.delete(
                projected_train,
                train_index,
                axis=0,
            )

            distance = (
                nearest_training_distance(
                    projected_train[
                        train_index
                    ],
                    other_train,
                )
            )

        else:

            distance = (
                nearest_training_distance(
                    record["pc"],
                    projected_train,
                )
            )

        record[
            "nearest_training_distance"
        ] = distance

    # ================================================================
    # FIGURE 1 — GEOMETRY PCA
    # ================================================================

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    train_pc = np.stack([
        record["pc"]
        for record in train_records
    ])

    ax.scatter(
        train_pc[:, 0],
        train_pc[:, 1],
        label="Training Gaussian terrains",
        alpha=0.65,
        s=55,
    )

    for family in [
        "eval",
        "test_id",
    ]:

        subset = [
            record
            for record in id_records
            if record["family"] == family
        ]

        if subset:

            scores = np.stack([
                record["pc"]
                for record in subset
            ])

            ax.scatter(
                scores[:, 0],
                scores[:, 1],
                label=family,
                marker="o",
                s=60,
            )

    for record in gaussian_records:

        ax.scatter(
            record["pc"][0],
            record["pc"][1],
            marker="^",
            s=90,
            label=record["case"],
        )

    for family in OOD_FAMILIES:

        subset = [
            record
            for record in ood_records
            if record["family"] == family
        ]

        if not subset:
            continue

        scores = np.stack([
            record["pc"]
            for record in subset
        ])

        ax.scatter(
            scores[:, 0],
            scores[:, 1],
            marker="X",
            s=95,
            label=family,
        )

    ax.set_xlabel(
        "Geometry PC1 "
        f"({100*explained[0]:.1f}% training variance)"
    )

    ax.set_ylabel(
        "Geometry PC2 "
        f"({100*explained[1]:.1f}% training variance)"
    )

    ax.set_title(
        "Bathymetry geometry space from $[b,b_x,b_y]$"
    )

    ax.grid(
        alpha=0.25
    )

    ax.legend(
        fontsize=8,
        ncol=2,
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        /
        "01_geometry_space_pca.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ================================================================
    # FIGURE 2 — NEAREST TRAINING DISTANCE
    # ================================================================

    comparison_records = (
        gaussian_records
        +
        ood_records
    )

    labels = [
        record["case"]
        for record in comparison_records
    ]

    distances = [
        record[
            "nearest_training_distance"
        ]
        for record in comparison_records
    ]

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    positions = np.arange(
        len(labels)
    )

    ax.bar(
        positions,
        distances,
    )

    train_distances = [
        record[
            "nearest_training_distance"
        ]
        for record in train_records
    ]

    ax.axhline(
        np.mean(train_distances),
        linestyle="--",
        label=(
            "Mean nearest-neighbor "
            "distance within training set"
        ),
    )

    ax.set_xticks(
        positions
    )

    ax.set_xticklabels(
        labels,
        rotation=60,
        ha="right",
    )

    ax.set_ylabel(
        "Nearest training geometry distance"
    )

    ax.set_title(
        "Distance of counterfactual/OOD terrains "
        "from the training geometry space"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        /
        "02_nearest_training_distance.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ================================================================
    # FIGURE 3 — DISTANCE DISTRIBUTIONS
    # ================================================================

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    training_dist = np.asarray([
        record[
            "nearest_training_distance"
        ]
        for record in train_records
    ])

    gaussian_dist = np.asarray([
        record[
            "nearest_training_distance"
        ]
        for record in gaussian_records
    ])

    ood_dist = np.asarray([
        record[
            "nearest_training_distance"
        ]
        for record in ood_records
    ])

    ax.boxplot(
        [
            training_dist,
            gaussian_dist,
            ood_dist,
        ],
        labels=[
            "Training\nleave-one-out",
            "Gaussian\ncounterfactual",
            "OOD\ngeometry",
        ],
        showmeans=True,
    )

    ax.set_ylabel(
        "Nearest training geometry distance"
    )

    ax.set_title(
        "Geometry-space distance distribution"
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        /
        "03_geometry_distance_distribution.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ================================================================
    # FIGURE 4 — INTERPRETABLE FEATURE HEATMAP
    # ================================================================

    feature_names = list(
        train_records[0][
            "features"
        ].keys()
    )

    train_feature_matrix = np.asarray([
        [
            record["features"][name]
            for name in feature_names
        ]
        for record in train_records
    ])

    feature_mean = np.mean(
        train_feature_matrix,
        axis=0,
    )

    feature_std = np.std(
        train_feature_matrix,
        axis=0,
    )

    feature_std = np.maximum(
        feature_std,
        1.0e-8,
    )

    representative_groups = []

    for record in gaussian_records:
        representative_groups.append(
            (
                record["case"],
                [record],
            )
        )

    for family in OOD_FAMILIES:

        subset = [
            record
            for record in ood_records
            if record["family"] == family
        ]

        if subset:

            representative_groups.append(
                (
                    family,
                    subset,
                )
            )

    heatmap_values = []
    heatmap_labels = []

    for label, records in representative_groups:

        matrix = np.asarray([
            [
                record[
                    "features"
                ][name]
                for name in feature_names
            ]
            for record in records
        ])

        mean_features = np.mean(
            matrix,
            axis=0,
        )

        zscore = (
            mean_features
            -
            feature_mean
        ) / feature_std

        heatmap_values.append(
            zscore
        )

        heatmap_labels.append(
            label
        )

    heatmap_values = np.asarray(
        heatmap_values
    )

    fig, ax = plt.subplots(
        figsize=(14, 7)
    )

    limit = max(
        1.0,
        float(
            np.percentile(
                np.abs(
                    heatmap_values
                ),
                95,
            )
        ),
    )

    image = ax.imshow(
        heatmap_values,
        aspect="auto",
        cmap="coolwarm",
        vmin=-limit,
        vmax=limit,
    )

    ax.set_yticks(
        np.arange(
            len(
                heatmap_labels
            )
        )
    )

    ax.set_yticklabels(
        heatmap_labels
    )

    ax.set_xticks(
        np.arange(
            len(
                feature_names
            )
        )
    )

    ax.set_xticklabels(
        feature_names,
        rotation=60,
        ha="right",
    )

    ax.set_title(
        "Terrain descriptors relative to "
        "the Gaussian training distribution"
    )

    cbar = fig.colorbar(
        image,
        ax=ax,
    )

    cbar.set_label(
        "Training-standardized feature value"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        /
        "04_geometry_feature_heatmap.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ================================================================
    # CSV
    # ================================================================

    metrics_path = (
        output_dir
        /
        "geometry_space_metrics.csv"
    )

    with open(
        metrics_path,
        "w",
        newline="",
    ) as file:

        writer = csv.writer(
            file
        )

        writer.writerow([
            "source",
            "family",
            "case",
            "pc1",
            "pc2",
            "nearest_training_distance_raw",
        ])

        for record in all_records:

            writer.writerow([
                record["source"],
                record["family"],
                record["case"],
                record["pc"][0],
                record["pc"][1],
                record[
                    "nearest_training_distance"
                ],
            ])

    feature_path = (
        output_dir
        /
        "geometry_feature_table.csv"
    )

    with open(
        feature_path,
        "w",
        newline="",
    ) as file:

        writer = csv.writer(
            file
        )

        writer.writerow([
            "source",
            "family",
            "case",
            *feature_names,
        ])

        for record in all_records:

            writer.writerow([
                record["source"],
                record["family"],
                record["case"],
                *[
                    record[
                        "features"
                    ][name]
                    for name
                    in feature_names
                ],
            ])

    print()
    print("=" * 72)
    print("GEOMETRY-SPACE ANALYSIS COMPLETE")
    print("=" * 72)
    print("Output:", output_dir)
    print()
    print("Training terrains:", len(train_records))
    print("Gaussian test terrains:", len(gaussian_records))
    print("OOD terrains:", len(ood_records))
    print()
    print(
        "PC1 + PC2 explained training variance:",
        f"{100*(explained[0]+explained[1]):.2f}%",
    )


if __name__ == "__main__":
    main()