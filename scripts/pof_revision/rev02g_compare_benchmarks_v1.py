#!/usr/bin/env python3
"""Compare matched REV-02G CPU and MPS backend benchmark folders."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


def rel(ref, actual):
    a = np.asarray(ref, dtype=np.float64)
    b = np.asarray(actual, dtype=np.float64)
    return float(np.linalg.norm(b-a)/(np.linalg.norm(a)+1e-12))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu", type=Path, required=True)
    p.add_argument("--mps", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    cpu_dir, mps_dir = a.cpu.resolve(), a.mps.resolve()
    c = json.loads((cpu_dir/"summary.json").read_text())
    m = json.loads((mps_dir/"summary.json").read_text())
    cn = np.load(cpu_dir/"backend_benchmark_outputs.npz", allow_pickle=False)
    mn = np.load(mps_dir/"backend_benchmark_outputs.npz", allow_pickle=False)

    checks = {
        "cpu_backend_is_cpu": c["backend"] == "cpu",
        "mps_backend_is_mps": m["backend"] in ("mps", "metal"),
        "same_jax_version": c["jax_version"] == m["jax_version"],
        "same_checkpoint_hash": c["parameter_sha256"] == m["parameter_sha256"],
        "same_parameter_count": c["parameter_count"] == m["parameter_count"],
        "same_checkpoint_step": c["checkpoint_step"] == m["checkpoint_step"],
        "same_q": np.array_equal(cn["q"], mn["q"]),
        "same_bathymetry": np.array_equal(cn["b"], mn["b"]),
        "same_equilibrium": np.array_equal(cn["equilibrium"], mn["equilibrium"]),
        "same_time_settings": (
            c["time"] == m["time"] and c["dt"] == m["dt"]
            and c["substeps"] == m["substeps"] and c["eta"] == m["eta"]
        ),
    }
    if not all(checks.values()):
        raise RuntimeError("CPU/MPS benchmark setup mismatch: " + json.dumps(checks))

    errors = {}
    for name in ("field", "interval"):
        errors[name] = {
            "relative_l2": rel(cn[name], mn[name]),
            "max_absolute": float(np.max(np.abs(
                np.asarray(mn[name], dtype=np.float64)
                - np.asarray(cn[name], dtype=np.float64)
            ))),
            "finite_cpu": bool(np.isfinite(cn[name]).all()),
            "finite_mps": bool(np.isfinite(mn[name]).all()),
        }

    timing = {}
    for name in ("field", "interval"):
        cpu_med = c[name+"_timing"]["median_warm_seconds"]
        mps_med = m[name+"_timing"]["median_warm_seconds"]
        timing[name] = {
            "cpu_warm_median_seconds": cpu_med,
            "mps_warm_median_seconds": mps_med,
            "mps_speedup_vs_cpu": float(cpu_med/mps_med),
            "mps_first_execution_seconds": m[name+"_timing"]["first_seconds_including_compile"],
            "cpu_first_execution_seconds": c[name+"_timing"]["first_seconds_including_compile"],
        }

    report = {
        "setup_checks": checks,
        "numerical_agreement": errors,
        "timing_comparison": timing,
        "memory_comparison": {
            "cpu_process_peak_rss_delta_bytes": c["memory"]["process_peak_rss_delta_bytes_since_start"],
            "mps_process_peak_rss_delta_bytes": m["memory"]["process_peak_rss_delta_bytes_since_start"],
            "caveat": (
                "MPS process RSS is not dedicated VRAM. Apple Silicon uses unified memory; "
                "these are process-level memory estimates, not isolated GPU allocations."
            ),
        },
        "interpretation": (
            "A speedup above 1 means MPS warm median was faster than CPU warm median. "
            "First-call timings include compilation and should be reported separately."
        ),
    }
    out = a.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved comparison: {out}")


if __name__ == "__main__":
    main()
