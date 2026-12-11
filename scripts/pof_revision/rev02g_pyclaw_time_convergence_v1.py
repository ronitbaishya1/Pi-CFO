#!/usr/bin/env python3
"""PyClaw temporal-reference convergence audit for REV-02G.

Reuses the EXACT `run()` function from rev02f_pyclaw_reference.py.
The baseline references were generated with output_dt=0.02. This script
reintegrates the same saved Float32 initial states using output_dt=0.01 and
0.005, then compares all solutions at common t = 0, 0.02, ..., 1.0 times.

Run in the existing `swegen` environment. No model/checkpoint is loaded.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Reuse the original PyClaw setup, terrain/source configuration, solver,
# boundary conditions, and Float64 state conversion without altering it.
from rev02f_pyclaw_reference import run as run_original_pyclaw


def relative_l2(reference, candidate):
    r = np.asarray(reference, dtype=np.float64)
    c = np.asarray(candidate, dtype=np.float64)
    return float(np.linalg.norm(c - r) / (np.linalg.norm(r) + 1e-12))


def component_metrics(reference, candidate):
    r = np.asarray(reference, dtype=np.float64)
    c = np.asarray(candidate, dtype=np.float64)
    d = c - r
    out = {
        "space_time_rel_l2_all": relative_l2(r, c),
        "final_rel_l2_all": relative_l2(r[-1], c[-1]),
        "space_time_max_abs_all": float(np.max(np.abs(d))),
    }
    for j, label in enumerate(("h", "hu", "hv")):
        out[f"space_time_rel_l2_{label}"] = relative_l2(r[..., j], c[..., j])
        out[f"final_rel_l2_{label}"] = relative_l2(r[-1, ..., j], c[-1, ..., j])
        out[f"space_time_max_abs_{label}"] = float(np.max(np.abs(d[..., j])))
    return out


def mass_history(q, dx, dy):
    mass = np.asarray(q[..., 0], dtype=np.float64).sum(axis=(1, 2)) * dx * dy
    return mass, np.abs(mass - mass[0]) / (abs(mass[0]) + 1e-30)


def parse_status(status):
    if isinstance(status, str):
        try:
            value = ast.literal_eval(status)
            return value if isinstance(value, dict) else {"raw_status": status}
        except Exception:
            return {"raw_status": status}
    return {"raw_status": str(status)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--references", type=Path,
        default=Path("results/pof_revision/REV02G_PyClaw_perturb_refs_v1"),
        help="Existing baseline PyClaw reference directory (output_dt=0.02)."
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path("results/pof_revision/REV02G_PyClaw_time_convergence_v1"),
        help="New output directory; must not already exist."
    )
    parser.add_argument(
        "--eps", nargs="+", type=float,
        default=[1e-4, 1e-3, 1e-2, 1e-1],
        help="Perturbation amplitudes already present in the baseline reference folder."
    )
    parser.add_argument("--tfinal", type=float, default=1.0)
    parser.add_argument("--baseline-dt", type=float, default=0.02)
    parser.add_argument("--refined-dts", nargs="+", type=float, default=[0.01, 0.005])
    args = parser.parse_args()

    refs = args.references.expanduser().resolve()
    out = args.out.expanduser().resolve()
    if not refs.is_dir():
        raise FileNotFoundError(f"Baseline reference folder not found: {refs}")
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    if args.tfinal <= 0 or args.baseline_dt <= 0 or any(x <= 0 for x in args.refined_dts):
        parser.error("All time intervals and final time must be positive.")
    for dt in [args.baseline_dt, *args.refined_dts]:
        n = round(args.tfinal / dt)
        if n < 1 or not np.isclose(n * dt, args.tfinal):
            parser.error(f"tfinal={args.tfinal} must be an integer multiple of dt={dt}.")
    out.mkdir(parents=True)

    all_rows = []
    pair_rows = []
    cfl_records = []
    refined_cache = {}

    for eps in args.eps:
        tag = f"gaussian_eta1.5_eps{eps:g}"
        baseline_path = refs / f"{tag}.npz"
        if not baseline_path.is_file():
            raise FileNotFoundError(f"Missing baseline reference: {baseline_path}")

        with np.load(baseline_path, allow_pickle=False) as z:
            baseline_ref = z["reference"].astype(np.float64)
            baseline_times = z["time"].astype(np.float64)
            q0 = z["initial"].astype(np.float32)
            b = z["bathymetry"].astype(np.float32)

        expected_baseline_times = np.arange(
            round(args.tfinal / args.baseline_dt) + 1, dtype=np.float64
        ) * args.baseline_dt
        if not np.allclose(baseline_times, expected_baseline_times, atol=1e-8, rtol=0):
            raise ValueError(f"Baseline output times do not match dt={args.baseline_dt}: {tag}")
        if baseline_ref.shape != (len(baseline_times), *q0.shape):
            raise ValueError(f"Baseline reference shape mismatch: {tag}")
        if not np.array_equal(baseline_ref[0], q0.astype(np.float64)):
            raise ValueError(f"Baseline initial state mismatch: {tag}")

        ncell = b.shape[0]
        dx = 5.0 / ncell
        dy = 5.0 / b.shape[1]
        baseline_mass, baseline_mass_drift = mass_history(baseline_ref, dx, dy)

        case_dir = out / tag
        case_dir.mkdir()

        for dt in args.refined_dts:
            nout = round(args.tfinal / dt)
            times = np.arange(nout + 1, dtype=np.float64) * dt
            run_dir = case_dir / f"dt_{dt:g}".replace(".", "p")
            run_dir.mkdir()

            tic = time.perf_counter()
            ref, tt, elapsed, settings = run_original_pyclaw(b, q0, times)
            wall = time.perf_counter() - tic
            ref = np.asarray(ref, dtype=np.float64)
            tt = np.asarray(tt, dtype=np.float64)

            if ref.shape != (len(times), *q0.shape):
                raise RuntimeError(f"Unexpected refined output shape for {tag}, dt={dt}")
            if not np.allclose(tt, times, atol=1e-8, rtol=0):
                raise RuntimeError(f"PyClaw output times mismatch for {tag}, dt={dt}")
            if not np.array_equal(ref[0], q0.astype(np.float64)):
                raise RuntimeError(f"PyClaw changed the initial state for {tag}, dt={dt}")
            if not np.isfinite(ref).all() or float(ref[..., 0].min()) <= 0:
                raise RuntimeError(f"Nonfinite or nonpositive depth for {tag}, dt={dt}")

            stride_float = args.baseline_dt / dt
            stride = round(stride_float)
            if not np.isclose(stride, stride_float):
                raise ValueError("Each refined dt must divide baseline-dt exactly.")
            sampled = ref[::stride]
            sampled_times = tt[::stride]
            if sampled.shape != baseline_ref.shape or not np.allclose(
                sampled_times, baseline_times, atol=1e-8, rtol=0
            ):
                raise RuntimeError(f"Could not align refined reference with baseline: {tag}, dt={dt}")

            metrics = component_metrics(baseline_ref, sampled)
            mass, drift = mass_history(ref, dx, dy)
            status_fields = parse_status(settings.get("status", ""))
            row = {
                "case": tag,
                "epsilon": eps,
                "grid": f"{ncell}x{b.shape[1]}",
                "baseline_dt": args.baseline_dt,
                "refined_dt": dt,
                "refinement_factor": args.baseline_dt / dt,
                "wall_seconds": wall,
                "elapsed_from_solver_seconds": elapsed,
                "cfl_desired": settings.get("cfl_desired"),
                "cfl_max": settings.get("cfl_max"),
                "order": settings.get("order"),
                "actual_cfl_max": status_fields.get("cflmax"),
                "solver_numsteps": status_fields.get("numsteps"),
                "minimum_depth": float(ref[..., 0].min()),
                "maximum_relative_mass_drift": float(drift.max()),
                **metrics,
            }
            all_rows.append(row)
            refined_cache[(eps, dt)] = (ref, tt, sampled, row)

            np.savez_compressed(
                run_dir / "reference.npz",
                reference=ref,
                time=tt,
                reference_sampled_at_baseline_times=sampled,
                baseline_time=baseline_times,
                initial=q0,
                bathymetry=b,
                epsilon=np.float64(eps),
            )
            (run_dir / "summary.json").write_text(
                json.dumps(row, indent=2), encoding="utf-8"
            )
            cfl_records.append({
                "case": tag,
                "epsilon": eps,
                "refined_dt": dt,
                **settings,
            })
            print(
                f"{tag}, dt={dt:g}: relL2 vs baseline={metrics['space_time_rel_l2_all']:.6e}, "
                f"actual CFLmax={status_fields.get('cflmax')}, "
                f"steps={status_fields.get('numsteps')}, wall={wall:.2f}s",
                flush=True,
            )

        # Compare the two refined references against one another at the
        # original baseline output times.
        if len(args.refined_dts) >= 2:
            dt_coarse = max(args.refined_dts)
            dt_fine = min(args.refined_dts)
            coarse = refined_cache[(eps, dt_coarse)][2]
            fine = refined_cache[(eps, dt_fine)][2]
            pair_rows.append({
                "case": tag,
                "epsilon": eps,
                "coarser_refined_dt": dt_coarse,
                "finer_refined_dt": dt_fine,
                **component_metrics(fine, coarse),
            })

    import pandas as pd
    metrics_path = out / "reference_time_convergence.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    with (out / "refined_pairwise_convergence.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pair_rows)
    with (out / "solver_cfl_settings.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(cfl_records[0].keys()))
        writer.writeheader()
        writer.writerows(cfl_records)

    # Plot temporal-reference differences against the original dt=0.02 data.
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for eps in args.eps:
        sub = [r for r in all_rows if r["epsilon"] == eps]
        sub.sort(key=lambda r: r["refined_dt"], reverse=True)
        ax.plot(
            [r["refined_dt"] for r in sub],
            [r["space_time_rel_l2_all"] for r in sub],
            marker="o", linewidth=1.8, label=rf"$\epsilon={eps:g}$"
        )
    ax.set_xlabel("PyClaw output / maximum step interval")
    ax.set_ylabel("Space-time relative $L_2$ vs original reference")
    ax.set_title("PyClaw temporal-reference refinement")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "pyclaw_temporal_convergence.png", dpi=220)
    plt.close(fig)

    report = {
        "experiment": "REV-02G PyClaw temporal-reference convergence",
        "solver": "Reuses rev02f_pyclaw_reference.run without changing solver configuration",
        "baseline_output_dt": args.baseline_dt,
        "refined_output_dts": args.refined_dts,
        "epsilons": args.eps,
        "grid": "same 64x64 grid and exact saved Float32 initial states/bathymetry as baseline references",
        "reference_precision": "Float64",
        "all_runs_completed": True,
        "rows": all_rows,
        "pairwise_refined_comparison": pair_rows,
        "interpretation": (
            "This checks temporal convergence of the existing 64x64 PyClaw reference. "
            "It does not establish spatial grid convergence or validate against a "
            "separate canonical benchmark."
        ),
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved PyClaw temporal convergence audit: {out}", flush=True)


if __name__ == "__main__":
    main()
