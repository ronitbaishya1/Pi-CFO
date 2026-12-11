"""
PHYSICS-VALID BATHYMETRY COUNTERFACTUALS
========================================

Starting from the centered Gaussian terrain:

    original bed

we construct:

    high_gradient
        modify the top-gradient portion of the terrain

    random_00 ...
        modify equal-area randomly selected terrain cells

The spatial masks are smoothed before applying the perturbation.

Most importantly, every modified bathymetry is simulated again
with PyClaw.

Therefore we have actual solver-generated counterfactual ground truth.

The initial FREE SURFACE is preserved:

    eta_0 = h_0 + b

and for every modified bed:

    h_0_new = eta_0 - b_new

Outputs
-------
data/shallow_water_bathy/
gradient_counterfactual_64.h5
"""

from __future__ import annotations

import argparse
import sys

from pathlib import Path

import h5py
import numpy as np

from clawpack import pyclaw


# =====================================================================
# PROJECT
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from scripts.generate_gaussian_counterfactual import (
    create_solver,
    extract_q,
    get_solution_time,
)


# =====================================================================
# ARGUMENTS
# =====================================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default=(
            "data/shallow_water_bathy/"
            "gaussian_counterfactual_64.h5"
        ),
    )

    parser.add_argument(
        "--case",
        default="hill_center",
    )

    parser.add_argument(
        "--mask-fraction",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--active-threshold",
        type=float,
        default=0.02,
    )

    parser.add_argument(
        "--attenuation",
        type=float,
        default=0.80,
        help=(
            "Fraction of local bed amplitude "
            "removed where mask=1."
        ),
    )

    parser.add_argument(
        "--smooth-passes",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--random-count",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
    )

    parser.add_argument(
        "--output",
        default=(
            "data/shallow_water_bathy/"
            "gradient_counterfactual_64.h5"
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
# LOAD ORIGINAL CASE
# =====================================================================

def load_source(
    path,
    case_name,
):

    path = resolve(path)

    with h5py.File(
        path,
        "r",
    ) as h5:

        if case_name not in h5["cases"]:

            candidates = [
                key
                for key
                in h5["cases"].keys()
                if key.startswith(
                    case_name + "_"
                )
            ]

            if not candidates:

                raise KeyError(
                    f"Could not find {case_name}"
                )

            case_name = sorted(
                candidates
            )[0]

        group = h5[
            "cases"
        ][
            case_name
        ]

        q = np.asarray(
            group["q"],
            dtype=np.float64,
        )

        bed = np.asarray(
            group["bathymetry"],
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

        x = np.asarray(
            h5["x"],
            dtype=np.float64,
        )

        y = np.asarray(
            h5["y"],
            dtype=np.float64,
        )

        time = np.asarray(
            h5["time"],
            dtype=np.float64,
        )

    eta0 = (
        q[0, ..., 0]
        +
        bed
    )

    return {
        "case_name": case_name,
        "q": q,
        "bed": bed,
        "eta0": eta0,
        "x": x,
        "y": y,
        "time": time,
    }


# =====================================================================
# GRADIENT
# =====================================================================

def gradient_magnitude(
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

    return np.sqrt(
        bx**2
        +
        by**2
    )


# =====================================================================
# SMOOTH MASK — PURE NUMPY
# =====================================================================

def smooth_once(
    field,
):

    padded = np.pad(
        field,
        (
            (1, 1),
            (1, 1),
        ),
        mode="edge",
    )

    center = padded[1:-1, 1:-1]

    north = padded[:-2, 1:-1]
    south = padded[2:, 1:-1]

    west = padded[1:-1, :-2]
    east = padded[1:-1, 2:]

    nw = padded[:-2, :-2]
    ne = padded[:-2, 2:]
    sw = padded[2:, :-2]
    se = padded[2:, 2:]

    return (
        4.0 * center
        +
        2.0 * (
            north
            +
            south
            +
            west
            +
            east
        )
        +
        (
            nw
            +
            ne
            +
            sw
            +
            se
        )
    ) / 16.0


def smooth_mask(
    mask,
    passes,
):

    output = np.asarray(
        mask,
        dtype=np.float64,
    )

    for _ in range(
        passes
    ):

        output = smooth_once(
            output
        )

    maximum = float(
        np.max(output)
    )

    if maximum > 0:

        output = (
            output
            /
            maximum
        )

    return output


# =====================================================================
# HIGH-GRADIENT MASK
# =====================================================================

def high_gradient_mask(
    bed,
    gradient,
    *,
    fraction,
    active_threshold,
):

    active = (
        bed
        >
        active_threshold
        *
        np.max(bed)
    )

    active_indices = (
        np.flatnonzero(active)
    )

    number = max(
        1,
        int(
            round(
                fraction
                *
                active_indices.size
            )
        ),
    )

    active_gradient = (
        gradient.ravel()[
            active_indices
        ]
    )

    ranking = np.argsort(
        active_gradient
    )[::-1]

    selected = (
        active_indices[
            ranking[:number]
        ]
    )

    mask = np.zeros_like(
        bed,
        dtype=np.float64,
    )

    mask.ravel()[
        selected
    ] = 1.0

    return (
        mask,
        active,
        number,
    )


# =====================================================================
# RANDOM AREA-MATCHED MASK
# =====================================================================

def random_mask(
    active,
    number,
    rng,
):

    active_indices = (
        np.flatnonzero(active)
    )

    selected = rng.choice(
        active_indices,
        size=number,
        replace=False,
    )

    mask = np.zeros(
        active.shape,
        dtype=np.float64,
    )

    mask.ravel()[
        selected
    ] = 1.0

    return mask


# =====================================================================
# MODIFY BED
# =====================================================================

def modify_bed(
    bed,
    mask,
    attenuation,
):

    modified = (
        bed
        *
        (
            1.0
            -
            attenuation
            *
            mask
        )
    )

    return np.maximum(
        modified,
        0.0,
    )


# =====================================================================
# PYCLAW SIMULATION FOR ARBITRARY BED
# =====================================================================

def simulate_bed(
    *,
    bed,
    eta0,
    x,
    y,
    tfinal,
    num_snapshots,
):

    nx, ny = bed.shape

    xlower = float(
        x[0]
        -
        0.5
        *
        np.mean(
            np.diff(x)
        )
    )

    xupper = float(
        x[-1]
        +
        0.5
        *
        np.mean(
            np.diff(x)
        )
    )

    ylower = float(
        y[0]
        -
        0.5
        *
        np.mean(
            np.diff(y)
        )
    )

    yupper = float(
        y[-1]
        +
        0.5
        *
        np.mean(
            np.diff(y)
        )
    )

    x_dimension = pyclaw.Dimension(
        xlower,
        xupper,
        nx,
        name="x",
    )

    y_dimension = pyclaw.Dimension(
        ylower,
        yupper,
        ny,
        name="y",
    )

    domain = pyclaw.Domain([
        x_dimension,
        y_dimension,
    ])

    state = pyclaw.State(
        domain,
        3,
        1,
    )

    h0 = (
        eta0
        -
        bed
    )

    if np.min(h0) <= 1.0e-3:

        raise RuntimeError(
            "Modified bathymetry "
            "produced non-positive depth."
        )

    state.q[0] = h0
    state.q[1] = 0.0
    state.q[2] = 0.0

    state.aux[0] = bed

    state.problem_data[
        "grav"
    ] = 1.0

    state.problem_data[
        "dry_tolerance"
    ] = 1.0e-3

    state.problem_data[
        "sea_level"
    ] = 0.0

    solver, rp = create_solver()

    if hasattr(
        rp,
        "set_cparam",
    ):
        rp.set_cparam(
            state.problem_data
        )

    solution = pyclaw.Solution(
        state,
        domain,
    )

    q_initial = np.transpose(
        np.asarray(
            state.q,
            dtype=np.float64,
        ).copy(),
        (
            1,
            2,
            0,
        ),
    )

    controller = pyclaw.Controller()

    controller.solver = solver

    controller.solution = (
        solution
    )

    controller.tfinal = float(
        tfinal
    )

    controller.num_output_times = (
        num_snapshots
        -
        1
    )

    controller.keep_copy = True

    controller.output_format = None

    controller.run()

    frames = list(
        controller.frames
    )

    frame_q = [
        extract_q(frame)
        for frame in frames
    ]

    frame_time = np.asarray([
        get_solution_time(frame)
        for frame in frames
    ])

    if (
        len(frame_q)
        ==
        num_snapshots
    ):

        q = np.stack(
            frame_q,
            axis=0,
        )

    elif (
        len(frame_q)
        ==
        num_snapshots
        -
        1
    ):

        q = np.concatenate(
            [
                q_initial[
                    None,
                    ...
                ],
                np.stack(
                    frame_q,
                    axis=0,
                ),
            ],
            axis=0,
        )

    else:

        raise RuntimeError(
            "Unexpected number of "
            f"PyClaw frames: {len(frame_q)}"
        )

    return q.astype(
        np.float32
    )


# =====================================================================
# MAIN
# =====================================================================

def main():

    args = parse_args()

    source = load_source(
        args.input,
        args.case,
    )

    bed = source["bed"]
    x = source["x"]
    y = source["y"]

    gradient = (
        gradient_magnitude(
            bed,
            x,
            y,
        )
    )

    (
        high_binary,
        active,
        selected_cells,
    ) = high_gradient_mask(
        bed,
        gradient,
        fraction=args.mask_fraction,
        active_threshold=args.active_threshold,
    )

    high_mask = smooth_mask(
        high_binary,
        args.smooth_passes,
    )

    high_bed = modify_bed(
        bed,
        high_mask,
        args.attenuation,
    )

    rng = np.random.default_rng(
        args.seed
    )

    cases = {
        "original": {
            "bed": bed,
            "mask":
                np.zeros_like(
                    bed
                ),
            "q":
                source["q"],
        },

        "high_gradient": {
            "bed":
                high_bed,
            "mask":
                high_mask,
        },
    }

    for index in range(
        args.random_count
    ):

        binary = random_mask(
            active,
            selected_cells,
            rng,
        )

        mask = smooth_mask(
            binary,
            args.smooth_passes,
        )

        modified_bed = modify_bed(
            bed,
            mask,
            args.attenuation,
        )

        cases[
            f"random_{index:02d}"
        ] = {
            "bed":
                modified_bed,
            "mask":
                mask,
        }

    print()
    print("=" * 72)
    print("GENERATING PYCLAW COUNTERFACTUALS")
    print("=" * 72)

    for name, case in cases.items():

        if name == "original":
            continue

        print()
        print("Running:", name)

        case["q"] = simulate_bed(
            bed=case["bed"],
            eta0=source["eta0"],
            x=x,
            y=y,
            tfinal=float(
                source[
                    "time"
                ][-1]
            ),
            num_snapshots=len(
                source["time"]
            ),
        )

    output_path = resolve(
        args.output
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with h5py.File(
        output_path,
        "w",
    ) as h5:

        h5.create_dataset(
            "x",
            data=x.astype(
                np.float32
            ),
        )

        h5.create_dataset(
            "y",
            data=y.astype(
                np.float32
            ),
        )

        h5.create_dataset(
            "time",
            data=source[
                "time"
            ].astype(
                np.float32
            ),
        )

        h5.create_dataset(
            "gradient_magnitude",
            data=gradient.astype(
                np.float32
            ),
        )

        root = h5.create_group(
            "cases"
        )

        for name, case in cases.items():

            group = (
                root.create_group(
                    name
                )
            )

            group.create_dataset(
                "q",
                data=case[
                    "q"
                ].astype(
                    np.float32
                ),
            )

            group.create_dataset(
                "bathymetry",
                data=case[
                    "bed"
                ][
                    ...,
                    None
                ].astype(
                    np.float32
                ),
            )

            group.create_dataset(
                "mask",
                data=case[
                    "mask"
                ].astype(
                    np.float32
                ),
            )

            bed_change = (
                case["bed"]
                -
                bed
            )

            group.attrs[
                "bed_change_l2"
            ] = float(
                np.linalg.norm(
                    bed_change
                )
            )

            group.attrs[
                "selected_fraction"
            ] = float(
                args.mask_fraction
            )

        h5.attrs[
            "source_case"
        ] = source[
            "case_name"
        ]

        h5.attrs[
            "attenuation"
        ] = float(
            args.attenuation
        )

        h5.attrs[
            "mask_fraction"
        ] = float(
            args.mask_fraction
        )

        h5.attrs[
            "selected_cells"
        ] = int(
            selected_cells
        )

    print()
    print("=" * 72)
    print("COUNTERFACTUAL DATASET COMPLETE")
    print("=" * 72)
    print(output_path)


if __name__ == "__main__":
    main()