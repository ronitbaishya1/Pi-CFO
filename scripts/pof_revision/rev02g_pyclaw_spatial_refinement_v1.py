#!/usr/bin/env python3
"""REV-02G spatial refinement study for the Gaussian-bathymetry SWE case.

Reuses the exact PyClaw `run()` implementation in
scripts/pof_revision/rev02f_pyclaw_reference.py.

The existing 64x64, output_dt=0.005 references are reused from the temporal
sensitivity experiment. New 128x128 and 256x256 references are generated from
the same analytic bathymetry and Gaussian perturbation, sampled at cell centres.

Important: output_dt controls saved output times. The imported PyClaw solver
uses its adaptive CFL time stepping; this script does not claim output_dt is
the solver's fixed internal time step.

Fine-grid conserved states and bathymetry are block-averaged (2x2) before
comparison with the next coarser grid. This is conservative restriction.
"""
from __future__ import annotations

import argparse
import ast
import csv
import gc
import json
import sys
import time
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REV_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REV_DIR))

from rev02f_pyclaw_reference import run as run_pyclaw_reference


def grid_centres(n: int) -> np.ndarray:
    dx = 5.0 / n
    return -2.5 + (np.arange(n, dtype=np.float64) + 0.5) * dx


def gaussian_bathymetry(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    X, Y = np.meshgrid(x, y, indexing="ij")
    b = 0.20 * np.exp(
        -0.5 * ((X - 0.35) / 0.45) ** 2
        -0.5 * ((Y + 0.20) / 0.45) ** 2
    )
    return np.asarray(b, dtype=np.float32)


def gaussian_pulse(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    X, Y = np.meshgrid(x, y, indexing="ij")
    pulse = np.exp(
        -0.5 * (((X + 0.75) / 0.30) ** 2 + ((Y - 0.30) / 0.30) ** 2)
    )
    pulse /= pulse.max()
    return pulse


def make_initial_state(b: np.ndarray, pulse: np.ndarray, eta: float, eps: float) -> np.ndarray:
    q0 = np.zeros((*b.shape, 3), dtype=np.float32)
    q0[..., 0] = (
        np.float32(eta)
        - b
        + np.asarray(eps * pulse, dtype=np.float32)
    )
    if float(q0[..., 0].min()) <= 0:
        raise ValueError("Initial state is not fully wet.")
    return q0


def restrict_2x(array: np.ndarray) -> np.ndarray:
    """Conservative 2x2 block average; supports (nx,ny) or (nt,nx,ny,nc)."""
    a = np.asarray(array)
    if a.ndim == 2:
        nx, ny = a.shape
        if nx % 2 or ny % 2:
            raise ValueError(f"Cannot 2x restrict non-even shape {a.shape}")
        return a.reshape(nx // 2, 2, ny // 2, 2).mean(axis=(1, 3))
    if a.ndim == 4:
        nt, nx, ny, nc = a.shape
        if nx % 2 or ny % 2:
            raise ValueError(f"Cannot 2x restrict non-even shape {a.shape}")
        return a.reshape(nt, nx // 2, 2, ny // 2, 2, nc).mean(axis=(2, 4))
    raise ValueError(f"Unsupported array rank for restriction: {a.ndim}")


def rel_l2(reference: np.ndarray, candidate: np.ndarray) -> float:
    r = np.asarray(reference, dtype=np.float64)
    c = np.asarray(candidate, dtype=np.float64)
    return float(np.linalg.norm(c - r) / (np.linalg.norm(r) + 1e-30))


def comparison_metrics(coarse_q, fine_restricted_q, coarse_b, fine_restricted_b, eta):
    cq = np.asarray(coarse_q, dtype=np.float64)
    fq = np.asarray(fine_restricted_q, dtype=np.float64)
    cb = np.asarray(coarse_b, dtype=np.float64)
    fb = np.asarray(fine_restricted_b, dtype=np.float64)

    # Compare perturbation about each grid's own sampled lake-at-rest state.
    c_surface = cq[..., 0] + cb[None, ...] - eta
    f_surface = fq[..., 0] + fb[None, ...] - eta

    result = {
        "space_time_rel_l2_conserved_state": rel_l2(cq, fq),
        "final_rel_l2_conserved_state": rel_l2(cq[-1], fq[-1]),
        "space_time_rel_l2_surface_perturbation": rel_l2(c_surface, f_surface),
        "post_initial_space_time_rel_l2_conserved_state": rel_l2(cq[1:], fq[1:]),
        "post_initial_space_time_rel_l2_surface_perturbation": rel_l2(c_surface[1:], f_surface[1:]),
        "final_rel_l2_surface_perturbation": rel_l2(c_surface[-1], f_surface[-1]),
        "space_time_rel_l2_hu": rel_l2(cq[..., 1], fq[..., 1]),
        "space_time_rel_l2_hv": rel_l2(cq[..., 2], fq[..., 2]),
        "post_initial_space_time_rel_l2_hu": rel_l2(cq[1:, ..., 1], fq[1:, ..., 1]),
        "post_initial_space_time_rel_l2_hv": rel_l2(cq[1:, ..., 2], fq[1:, ..., 2]),
        "final_rel_l2_hu": rel_l2(cq[-1, ..., 1], fq[-1, ..., 1]),
        "final_rel_l2_hv": rel_l2(cq[-1, ..., 2], fq[-1, ..., 2]),
        "initial_surface_perturbation_rel_l2": rel_l2(c_surface[0], f_surface[0]),
        "initial_hu_abs_max": float(np.max(np.abs(cq[0, ..., 1] - fq[0, ..., 1]))),
        "initial_hv_abs_max": float(np.max(np.abs(cq[0, ..., 2] - fq[0, ..., 2]))),
    }
    return result


def mass_diagnostics(q, n):
    dx = 5.0 / n
    mass = np.asarray(q[..., 0], dtype=np.float64).sum(axis=(1, 2)) * dx * dx
    drift = np.abs(mass - mass[0]) / (abs(mass[0]) + 1e-30)
    return float(mass[0]), float(np.max(drift))


def parse_status(raw):
    try:
        value = ast.literal_eval(raw) if isinstance(raw, str) else raw
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def write_csv(path: Path, rows):
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference64",
        type=Path,
        default=Path("results/pof_revision/REV02G_PyClaw_time_convergence_v1"),
        help="Folder containing the completed 64x64 dt_0p005 references.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data/shallow_water_bathy/swe_bathy_64_id.h5",
        help="Existing dataset used only to verify the 64x64 coordinate convention.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory; it must not already exist.",
    )
    parser.add_argument("--resolutions", nargs="+", type=int, default=[64, 128, 256])
    parser.add_argument("--eps", nargs="+", type=float, default=[1e-4, 1e-3, 1e-2, 1e-1])
    parser.add_argument("--eta", type=float, default=1.5)
    parser.add_argument("--tfinal", type=float, default=1.0)
    parser.add_argument("--output-dt", type=float, default=0.005)
    args = parser.parse_args()

    resolutions = args.resolutions
    if len(resolutions) < 2 or resolutions[0] != 64:
        parser.error("Use at least two resolutions, beginning with 64 (e.g. 64 128 256).")
    if any(resolutions[i + 1] != 2 * resolutions[i] for i in range(len(resolutions) - 1)):
        parser.error("Resolutions must be consecutive 2x refinements (64 128 256).")
    if any(e <= 0 for e in args.eps):
        parser.error("All perturbation amplitudes must be positive.")
    if args.output_dt <= 0 or args.tfinal <= 0:
        parser.error("tfinal and output-dt must be positive.")
    nout = round(args.tfinal / args.output_dt)
    if nout < 1 or not np.isclose(nout * args.output_dt, args.tfinal):
        parser.error("tfinal must be an integer multiple of output-dt.")

    reference64_root = args.reference64.expanduser().resolve()
    dataset_path = args.dataset.expanduser().resolve()
    out = args.out.expanduser().resolve()
    if not reference64_root.is_dir():
        raise FileNotFoundError(f"64x64 reference folder not found: {reference64_root}")
    if not dataset_path.is_file():
        raise FileNotFoundError(f"64x64 coordinate-check dataset not found: {dataset_path}")
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out}")

    # Confirm that the 64x64 data use the same cell-centre coordinates
    # generated for the refined grids.
    with h5py.File(dataset_path, "r") as f:
        x64 = np.asarray(f["x"], dtype=np.float64)
        y64 = np.asarray(f["y"], dtype=np.float64)
    expected64 = grid_centres(64)
    if x64.shape != (64,) or y64.shape != (64,):
        raise ValueError(f"Expected 64 cell-centre coordinates, got {x64.shape}, {y64.shape}")
    if not np.allclose(x64, expected64, atol=1e-12, rtol=0) or not np.allclose(
        y64, expected64, atol=1e-12, rtol=0
    ):
        raise ValueError(
            "Dataset coordinates are not the expected cell centres on [-2.5,2.5]. "
            "Stop rather than silently changing the terrain sampling."
        )

    out.mkdir(parents=True)
    time_count = nout + 1
    expected_times = np.arange(time_count, dtype=np.float64) * args.output_dt
    per_resolution_rows = []
    pairwise_rows = []

    for eps in args.eps:
        case_tag = f"gaussian_eta{args.eta:g}_eps{eps:g}"
        case_out = out / case_tag
        case_out.mkdir()

        previous_q = None
        previous_b = None
        previous_n = None
        previous_times = None

        for n in resolutions:
            x = grid_centres(n)
            y = grid_centres(n)
            b = gaussian_bathymetry(x, y)
            pulse = gaussian_pulse(x, y)
            q0 = make_initial_state(b, pulse, args.eta, eps)

            if n == 64:
                dt_tag = f"dt_{args.output_dt:g}".replace(".", "p")
                ref_path = (
                    reference64_root / case_tag / dt_tag / "reference.npz"
                )
                if not ref_path.is_file():
                    raise FileNotFoundError(
                        f"Missing reused 64x64 reference: {ref_path}"
                    )
                with np.load(ref_path, allow_pickle=False) as z:
                    q = z["reference"].astype(np.float64)
                    times = z["time"].astype(np.float64)
                    q0_saved = z["initial"]
                    b_saved = z["bathymetry"]
                if not np.array_equal(q0_saved, q0):
                    raise ValueError(
                        f"64x64 initial state mismatch for {case_tag}; "
                        "the reused reference is not identical to the analytic setup."
                    )
                if not np.array_equal(b_saved, b):
                    raise ValueError(
                        f"64x64 bathymetry mismatch for {case_tag}; refusing mixed references."
                    )
                elapsed = None
                settings = {"source": "reused existing 64x64 dt_0p005 reference"}
            else:
                times_requested = expected_times
                start = time.perf_counter()
                q, times, elapsed, settings = run_pyclaw_reference(
                    b=b, q0=q0, times=times_requested
                )
                q = np.asarray(q, dtype=np.float64)
                times = np.asarray(times, dtype=np.float64)

                res_dir = case_out / f"N{n}"
                res_dir.mkdir()
                np.savez_compressed(
                    res_dir / "reference.npz",
                    reference=q,
                    time=times,
                    initial=q0,
                    bathymetry=b,
                    pulse=pulse,
                    x=x,
                    y=y,
                    eta=np.float64(args.eta),
                    epsilon=np.float64(eps),
                )
                status_dict = parse_status(settings.get("status", ""))
                resolution_summary = {
                    "case": case_tag,
                    "resolution": n,
                    "grid": f"{n}x{n}",
                    "output_dt": args.output_dt,
                    "tfinal": args.tfinal,
                    "wall_seconds": elapsed,
                    "minimum_depth": float(q[..., 0].min()),
                    "initial_mass": mass_diagnostics(q, n)[0],
                    "maximum_relative_mass_drift": mass_diagnostics(q, n)[1],
                    "cfl_desired": settings.get("cfl_desired"),
                    "cfl_max": settings.get("cfl_max"),
                    "solver_order": settings.get("order"),
                    "last_controller_status": settings.get("status"),
                    "last_status_fields": status_dict,
                }
                (res_dir / "summary.json").write_text(
                    json.dumps(resolution_summary, indent=2), encoding="utf-8"
                )
                del status_dict
                gc.collect()

            if q.shape != (time_count, n, n, 3):
                raise ValueError(
                    f"Unexpected state shape for {case_tag}, N={n}: {q.shape}"
                )
            if not np.allclose(times, expected_times, atol=1e-8, rtol=0):
                raise ValueError(f"Output times mismatch for {case_tag}, N={n}")
            if not np.isfinite(q).all() or float(q[..., 0].min()) <= 0:
                raise RuntimeError(f"Nonfinite or nonpositive depth for {case_tag}, N={n}")

            initial_mass, max_mass_drift = mass_diagnostics(q, n)
            per_resolution_rows.append({
                "case": case_tag,
                "epsilon": eps,
                "resolution": n,
                "grid_spacing": 5.0 / n,
                "output_dt": args.output_dt,
                "tfinal": args.tfinal,
                "minimum_depth": float(q[..., 0].min()),
                "initial_mass": initial_mass,
                "maximum_relative_mass_drift": max_mass_drift,
                "wall_seconds": elapsed,
                "cfl_desired": settings.get("cfl_desired"),
                "cfl_max": settings.get("cfl_max"),
                "solver_order": settings.get("order"),
                "source": settings.get("source", "new PyClaw run"),
            })

            if previous_q is not None:
                q_restricted = restrict_2x(q)
                b_restricted = restrict_2x(b)
                if q_restricted.shape != previous_q.shape:
                    raise ValueError("Restricted fine-grid shape does not match coarse-grid shape.")
                row = {
                    "case": case_tag,
                    "epsilon": eps,
                    "coarse_resolution": previous_n,
                    "fine_resolution": n,
                    "coarse_dx": 5.0 / previous_n,
                    "fine_dx": 5.0 / n,
                    "time_samples": time_count,
                    **comparison_metrics(
                        previous_q, q_restricted, previous_b, b_restricted, args.eta
                    ),
                }
                pairwise_rows.append(row)

            previous_q = q
            previous_b = b
            previous_n = n
            previous_times = times

            # Keep the 64x64 reference in memory only until its 128x128
            # comparison is complete; release larger grids between cases.
            print(
                f"{case_tag}: N={n}, min(h)={float(q[...,0].min()):.8f}, "
                f"max mass drift={max_mass_drift:.3e}, wall={elapsed}",
                flush=True,
            )

            if n != resolutions[-1]:
                # previous_q is needed for the next comparison, so do not delete it.
                pass

        del previous_q, previous_b
        gc.collect()

    write_csv(out / "per_resolution_metrics.csv", per_resolution_rows)
    write_csv(out / "spatial_convergence.csv", pairwise_rows)

    # Plot perturbation-field convergence and full conserved-state differences.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    eps_values = sorted(set(row["epsilon"] for row in pairwise_rows))
    for eps in eps_values:
        rows = sorted(
            (r for r in pairwise_rows if r["epsilon"] == eps),
            key=lambda r: r["fine_resolution"],
        )
        axes[0].plot(
            [r["fine_resolution"] for r in rows],
            [r["space_time_rel_l2_surface_perturbation"] for r in rows],
            marker="o", linewidth=1.8, label=rf"$\epsilon={eps:g}$",
        )
        axes[1].plot(
            [r["fine_resolution"] for r in rows],
            [r["space_time_rel_l2_conserved_state"] for r in rows],
            marker="o", linewidth=1.8, label=rf"$\epsilon={eps:g}$",
        )
    axes[0].set_xlabel("Fine-grid resolution compared with previous grid")
    axes[0].set_ylabel("Space-time relative $L_2$ (surface perturbation)")
    axes[0].set_title("Perturbation-field spatial refinement")
    axes[1].set_xlabel("Fine-grid resolution compared with previous grid")
    axes[1].set_ylabel("Space-time relative $L_2$ (conserved state)")
    axes[1].set_title("Conserved-state spatial refinement")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "spatial_convergence.png", dpi=220)
    plt.close(fig)

    config = {
        "experiment": "REV-02G PyClaw spatial refinement",
        "source_generator": "scripts/pof_revision/rev02f_pyclaw_reference.py",
        "source_run_function": "run(b, q0, times), reused unchanged",
        "solver": {
            "riemann_solver": "shallow_bathymetry_fwave_2D",
            "fwave": True,
            "limiter": "MC",
            "dimensional_split": True,
            "boundary_conditions": "extrapolation on all x/y state and auxiliary boundaries",
            "gravity": 1.0,
            "dry_tolerance": 1e-6,
            "sea_level": 0.0,
            "domain": [-2.5, 2.5, -2.5, 2.5],
            "state_precision": "Float64 in PyClaw; q0 and bathymetry sampled/stored Float32",
            "time_stepping": "existing PyClaw adaptive CFL settings; no fixed internal dt imposed",
        },
        "terrain": "b=0.20 exp(-0.5((x-0.35)/0.45)^2 - 0.5((y+0.20)/0.45)^2)",
        "perturbation": "unit sampled-peak Gaussian centered at (-0.75,0.30), sigma=0.30; zero initial momentum",
        "resolutions": resolutions,
        "epsilons": args.eps,
        "eta": args.eta,
        "tfinal": args.tfinal,
        "output_dt": args.output_dt,
        "note": (
            "output_dt is the snapshot interval, not a prescribed internal solver dt. "
            "The 64x64 reference is reused; 128x128 and 256x256 are newly generated. "
            "Fine conserved states and bathymetry are block-averaged before comparison. "
            "The initial restriction mismatch is reported separately. This is a spatial "
            "refinement study, not proof of asymptotic grid convergence."
        ),
    }
    (out / "configuration.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (out / "summary.json").write_text(
        json.dumps({
            "experiment": config["experiment"],
            "all_runs_completed": True,
            "per_resolution_rows": per_resolution_rows,
            "pairwise_refinement_rows": pairwise_rows,
            "interpretation": (
                "Assess whether 64->128 and 128->256 differences decrease. "
                "Do not claim grid convergence solely from two differences; check "
                "component-wise trends, mass drift, and initial projection mismatch."
            ),
        }, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "status": "SPATIAL_REFINEMENT_COMPLETE",
        "output_directory": str(out),
        "per_resolution_rows": len(per_resolution_rows),
        "pairwise_rows": len(pairwise_rows),
        "files": [
            "configuration.json",
            "summary.json",
            "per_resolution_metrics.csv",
            "spatial_convergence.csv",
            "spatial_convergence.png",
            "gaussian_eta.../N128/reference.npz",
            "gaussian_eta.../N256/reference.npz",
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
