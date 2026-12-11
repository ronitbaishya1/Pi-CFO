#!/usr/bin/env python3
"""REV-02G backend benchmark v1.

Run this SAME script once with JAX_PLATFORMS=cpu and once with mps.
Both runs use JAX 0.9.0, the same frozen checkpoint, identical 64x64 inputs,
Float32, and the same vector-field/RK4 calls.

The script injects a lightweight `utils` package namespace to avoid executing
the repository's eager utils/__init__.py (and its TensorFlow data imports).
It does not train, save, or modify checkpoints.
"""
from __future__ import annotations

import argparse
import importlib.machinery
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[2]
REV_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REV_DIR))

utils_dir = ROOT / "utils"
if not utils_dir.is_dir():
    raise FileNotFoundError(f"Expected project utils directory: {utils_dir}")
if "utils" not in sys.modules:
    package = types.ModuleType("utils")
    package.__package__ = "utils"
    package.__path__ = [str(utils_dir)]
    package.__file__ = str(utils_dir / "__init__.py")
    package.__spec__ = importlib.machinery.ModuleSpec(
        "utils", loader=None, is_package=True
    )
    package.__spec__.submodule_search_locations = [str(utils_dir)]
    sys.modules["utils"] = package

import jax
import jax.numpy as jnp
import numpy as np
import rev02f_hard_wb as wb

base = wb.base
EXPECTED = wb.EXPECTED


def rss_bytes():
    """Current RSS where psutil exists; otherwise None."""
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def peak_rss_bytes():
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports bytes; Linux and most other Unix systems report KiB.
    return value if sys.platform == "darwin" else value * 1024


def sync(value):
    return np.asarray(jax.device_get(value))


def measure(fn, args, warmups, repeats):
    tic = time.perf_counter()
    first = fn(*args)
    first_host = sync(first)
    first_seconds = time.perf_counter() - tic

    for _ in range(warmups):
        sync(fn(*args))

    samples = []
    last_host = first_host
    for _ in range(repeats):
        tic = time.perf_counter()
        result = fn(*args)
        last_host = sync(result)
        samples.append(time.perf_counter() - tic)

    return {
        "first_seconds_including_compile": first_seconds,
        "warmup_calls": warmups,
        "warm_repeats": repeats,
        "median_warm_seconds": float(np.median(samples)),
        "mean_warm_seconds": float(np.mean(samples)),
        "min_warm_seconds": float(np.min(samples)),
        "max_warm_seconds": float(np.max(samples)),
        "output": last_host,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=base.DEFAULT_CKPT)
    parser.add_argument("--dataset", type=Path, default=base.DEFAULT_DATA)
    parser.add_argument("--step", type=int, default=180)
    parser.add_argument("--time", type=float, default=0.25)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--eta", type=float, default=1.5)
    parser.add_argument("--substeps", type=int, default=4)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--expected-backend", choices=("cpu", "mps"), required=True)
    args = parser.parse_args()

    if os.environ.get("JAX_PLATFORMS", "").lower() not in (
        ("cpu",) if args.expected_backend == "cpu" else ("mps", "metal")
    ):
        raise RuntimeError(
            f"JAX_PLATFORMS does not match --expected-backend={args.expected_backend}"
        )
    if jax.default_backend() != args.expected_backend and not (
        args.expected_backend == "mps" and jax.default_backend() == "metal"
    ):
        raise RuntimeError(
            f"Expected {args.expected_backend}, got {jax.default_backend()}"
        )
    if jax.__version__ != "0.9.0":
        raise RuntimeError(f"Expected JAX 0.9.0, got {jax.__version__}")
    if bool(jax.config.read("jax_enable_x64")):
        raise RuntimeError("Set JAX_ENABLE_X64=false.")
    if min(args.substeps, args.repeats) < 1 or args.warmups < 0:
        parser.error("substeps/repeats must be positive; warmups nonnegative")

    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)

    memory = {"before_data_and_model": {
        "current_rss_bytes": rss_bytes(),
        "process_peak_rss_bytes": peak_rss_bytes(),
    }}

    tic = time.perf_counter()
    data = base.read_test(
        argparse.Namespace(
            dataset=args.dataset, samples=1, mode="field"
        )
    )
    data_seconds = time.perf_counter() - tic

    q0 = np.asarray(data[0][0, 0], dtype=np.float32)
    b0 = np.asarray(data[1][0], dtype=np.float32)
    if q0.shape != (base.N, base.N, 3):
        raise ValueError(f"Unexpected q shape: {q0.shape}")
    if b0.shape != (base.N, base.N, 1):
        raise ValueError(f"Unexpected bathymetry shape: {b0.shape}")

    eq0 = np.asarray(
        base.equilibrium(b0[..., 0], args.eta)[0], dtype=np.float32
    )
    if eq0.shape != (1, base.N, base.N, 3):
        raise ValueError(f"Unexpected equilibrium shape: {eq0.shape}")

    tic = time.perf_counter()
    model, params, info = base.load_model(
        argparse.Namespace(checkpoint=args.checkpoint, step=args.step)
    )
    model_load_seconds = time.perf_counter() - tic
    if info["parameter_sha256"] != EXPECTED:
        raise RuntimeError("Checkpoint fingerprint differs from frozen REV-02F baseline.")

    memory["after_model_restore"] = {
        "current_rss_bytes": rss_bytes(),
        "process_peak_rss_bytes": peak_rss_bytes(),
    }

    q = jnp.asarray(q0[None, ...])
    b = jnp.asarray(b0[None, ...])
    eq = jnp.asarray(eq0)
    field, interval = wb.make_ops(model, params, args.substeps, False)

    field_result = measure(
        field, (q, jnp.float32(args.time), b, eq),
        args.warmups, args.repeats
    )
    interval_result = measure(
        interval, (q, jnp.float32(args.time), jnp.float32(args.dt), b, eq),
        args.warmups, args.repeats
    )
    field_output = field_result.pop("output")
    interval_output = interval_result.pop("output")

    for name, value in (("field", field_output), ("interval", interval_output)):
        if not np.isfinite(value).all():
            raise RuntimeError(f"{name} output contains nonfinite values.")

    memory["after_compilation_and_repeats"] = {
        "current_rss_bytes": rss_bytes(),
        "process_peak_rss_bytes": peak_rss_bytes(),
    }
    start_peak = memory["before_data_and_model"]["process_peak_rss_bytes"]
    end_peak = memory["after_compilation_and_repeats"]["process_peak_rss_bytes"]

    report = {
        "backend": jax.default_backend(),
        "devices": [str(d) for d in jax.devices()],
        "jax_version": jax.__version__,
        "python_version": sys.version.split()[0],
        "architecture": platform.machine(),
        "precision": "float32",
        "checkpoint_step": info["checkpoint_step"],
        "restored_state_step": info["restored_state_step"],
        "parameter_count": info["parameter_count"],
        "parameter_sha256": info["parameter_sha256"],
        "checkpoint_fingerprint_matches": info["parameter_sha256"] == EXPECTED,
        "q_shape": list(q.shape),
        "bathymetry_shape": list(b.shape),
        "equilibrium_shape": list(eq.shape),
        "field_shape": list(field_output.shape),
        "interval_shape": list(interval_output.shape),
        "time": args.time,
        "dt": args.dt,
        "eta": args.eta,
        "substeps": args.substeps,
        "data_load_seconds": data_seconds,
        "checkpoint_restore_seconds": model_load_seconds,
        "field_timing": field_result,
        "interval_timing": interval_result,
        "memory": {
            "snapshots": memory,
            "process_peak_rss_delta_bytes_since_start": max(0, end_peak - start_peak),
            "interpretation": (
                "Process RSS/high-water mark, not dedicated GPU VRAM. "
                "On Apple Silicon MPS uses unified memory; this is an approximate "
                "process memory measure and should not be described as isolated GPU memory."
            ),
        },
        "checkpoint_modified": False,
        "training_performed": False,
    }

    np.savez_compressed(
        out / "backend_benchmark_outputs.npz",
        field=field_output,
        interval=interval_output,
        q=q0,
        b=b0,
        equilibrium=eq0,
    )
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved benchmark: {out}")


if __name__ == "__main__":
    main()
