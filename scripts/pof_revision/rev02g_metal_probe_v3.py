#!/usr/bin/env python3
"""REV-02G MPS probe v3: same-version CPU/MPS comparison with input guards.

Uses the exact frozen PI-CFO checkpoint and the same model/evaluation path as
the CPU reference. Requires a CPU probe made inside cfo-metal313 with JAX 0.9.0.
No training and no checkpoint writes.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

if os.environ.get("JAX_PLATFORMS", "").lower() not in ("mps", "metal"):
    raise SystemExit("Set JAX_PLATFORMS=mps before running this probe.")

import jax
import jax.numpy as jnp
import numpy as np
import rev02f_hard_wb as wb

base = wb.base
EXPECTED = wb.EXPECTED


def sync(x):
    return np.asarray(jax.device_get(x))


def relative_error(reference, actual):
    ref = np.asarray(reference, dtype=np.float64)
    diff = np.asarray(actual, dtype=np.float64) - ref
    return float(np.linalg.norm(diff) / (np.linalg.norm(ref) + 1e-12))


def channel_errors(reference, actual):
    labels = ("h", "hu", "hv")
    result = {}
    for i, label in enumerate(labels):
        result[label] = {
            "relative_l2": relative_error(reference[..., i], actual[..., i]),
            "max_absolute": float(np.max(np.abs(
                np.asarray(actual[..., i], dtype=np.float64)
                - np.asarray(reference[..., i], dtype=np.float64)
            ))),
        }
    return result


def timed_call(fn, args, repeats, warmups):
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
        value = fn(*args)
        last_host = sync(value)
        samples.append(time.perf_counter() - tic)

    return {
        "first_seconds_including_compile": first_seconds,
        "warmup_calls": warmups,
        "warm_repeats": repeats,
        "median_warm_seconds": float(np.median(samples)),
        "min_warm_seconds": float(np.min(samples)),
        "max_warm_seconds": float(np.max(samples)),
        "output": last_host,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-probe", type=Path, required=True)
    parser.add_argument("--cpu-meta", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=base.DEFAULT_CKPT)
    parser.add_argument("--step", type=int, default=180)
    parser.add_argument("--dataset", type=Path, default=base.DEFAULT_DATA)
    parser.add_argument("--time", type=float, default=0.25)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--substeps", type=int, default=4)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    if min(args.substeps, args.repeats) < 1 or args.warmups < 0:
        parser.error("substeps/repeats must be positive and warmups nonnegative")
    if jax.default_backend() not in ("mps", "metal"):
        raise RuntimeError(f"Expected MPS backend, got {jax.default_backend()!r}")
    if bool(jax.config.read("jax_enable_x64")):
        raise RuntimeError("Set JAX_ENABLE_X64=false for the Float32 comparison.")

    cpu_probe = args.cpu_probe.expanduser().resolve()
    cpu_meta_path = (
        args.cpu_meta.expanduser().resolve()
        if args.cpu_meta else cpu_probe.with_suffix(".json")
    )
    if not cpu_probe.is_file():
        raise FileNotFoundError(f"CPU probe not found: {cpu_probe}")
    if not cpu_meta_path.is_file():
        raise FileNotFoundError(f"CPU probe metadata not found: {cpu_meta_path}")

    cpu_meta = json.loads(cpu_meta_path.read_text(encoding="utf-8"))
    if cpu_meta.get("backend") != "cpu":
        raise RuntimeError(f"Reference backend is not CPU: {cpu_meta.get('backend')}")
    if cpu_meta.get("jax_version") != jax.__version__:
        raise RuntimeError(
            "CPU and MPS JAX versions differ. Generate the CPU control inside "
            f"cfo-metal313. CPU={cpu_meta.get('jax_version')}, MPS={jax.__version__}."
        )
    if cpu_meta.get("parameter_sha256") != EXPECTED:
        raise RuntimeError("CPU reference checkpoint fingerprint is not the expected baseline.")
    if not cpu_meta.get("checkpoint_fingerprint_matches", False):
        raise RuntimeError("CPU reference did not pass its checkpoint fingerprint check.")
    if int(cpu_meta.get("substeps", -1)) != args.substeps:
        raise RuntimeError("CPU reference RK4 substeps differ from this GPU probe.")
    if not np.isclose(float(cpu_meta.get("time", np.nan)), args.time):
        raise RuntimeError("CPU reference evaluation time differs from this GPU probe.")
    if not np.isclose(float(cpu_meta.get("dt", np.nan)), args.dt):
        raise RuntimeError("CPU reference dt differs from this GPU probe.")

    with np.load(cpu_probe, allow_pickle=False) as f:
        required = ("field", "interval", "q", "b", "equilibrium")
        missing = [k for k in required if k not in f.files]
        if missing:
            raise RuntimeError(f"CPU probe is missing arrays: {missing}")
        cpu = {k: np.asarray(f[k]) for k in required}

    data = base.read_test(
        SimpleNamespace(dataset=args.dataset, samples=1, mode="field")
    )
    q0 = np.asarray(data[0][0, 0], dtype=np.float32)
    b0 = np.asarray(data[1][0], dtype=np.float32)

    # Ensure the CPU reference and MPS run use byte-identical inputs.
    for name, current in (("q", q0), ("b", b0)):
        if current.shape != cpu[name].shape or not np.array_equal(current, cpu[name]):
            raise RuntimeError(
                f"CPU/MPS {name} inputs differ: "
                f"CPU shape={cpu[name].shape}, MPS shape={current.shape}"
            )

    eq_gpu = np.asarray(
        base.equilibrium(b0[..., 0], 1.5)[0], dtype=np.float32
    )
    if eq_gpu.shape != cpu["equilibrium"].shape or not np.array_equal(
        eq_gpu, cpu["equilibrium"]
    ):
        raise RuntimeError("CPU and MPS equilibrium tensors are not identical.")

    model, params, info = base.load_model(
        SimpleNamespace(checkpoint=args.checkpoint, step=args.step)
    )
    if info["parameter_sha256"] != EXPECTED:
        raise RuntimeError("MPS checkpoint fingerprint differs from the frozen baseline.")
    if info["parameter_sha256"] != cpu_meta["parameter_sha256"]:
        raise RuntimeError("CPU and MPS checkpoint fingerprints differ.")

    q = jnp.asarray(q0[None, ...])
    b = jnp.asarray(b0[None, ...])
    eq = jnp.asarray(eq_gpu)
    field, interval = wb.make_ops(model, params, args.substeps, False)

    field_timing = timed_call(
        field, (q, jnp.float32(args.time), b, eq),
        args.repeats, args.warmups
    )
    interval_timing = timed_call(
        interval, (q, jnp.float32(args.time), jnp.float32(args.dt), b, eq),
        args.repeats, args.warmups
    )
    gpu_field = field_timing.pop("output")
    gpu_interval = interval_timing.pop("output")

    for name, value in (("field", gpu_field), ("interval", gpu_interval)):
        if value.shape != cpu[name].shape:
            raise RuntimeError(
                f"{name} output shape mismatch: CPU={cpu[name].shape}, MPS={value.shape}"
            )
        if not np.isfinite(value).all():
            raise RuntimeError(f"MPS {name} output contains nonfinite values.")
        if not np.isfinite(cpu[name]).all():
            raise RuntimeError(f"CPU {name} reference contains nonfinite values.")

    report = {
        "backend": jax.default_backend(),
        "devices": [str(d) for d in jax.devices()],
        "jax_version": jax.__version__,
        "cpu_reference_jax_version": cpu_meta["jax_version"],
        "same_jax_version_control": True,
        "precision": "float32",
        "checkpoint_step": info["checkpoint_step"],
        "restored_state_step": info["restored_state_step"],
        "parameter_count": info["parameter_count"],
        "parameter_sha256": info["parameter_sha256"],
        "expected_parameter_sha256": EXPECTED,
        "checkpoint_fingerprint_matches": info["parameter_sha256"] == EXPECTED,
        "input_q_exact_match": True,
        "input_bathymetry_exact_match": True,
        "equilibrium_exact_match": True,
        "q_shape": list(q.shape),
        "bathymetry_shape": list(b.shape),
        "output_shape": list(gpu_field.shape),
        "field_finite": bool(np.isfinite(gpu_field).all()),
        "interval_finite": bool(np.isfinite(gpu_interval).all()),
        "field_relative_l2_vs_same_version_cpu": relative_error(cpu["field"], gpu_field),
        "field_channel_errors": channel_errors(cpu["field"], gpu_field),
        "field_max_absolute_difference": float(np.max(np.abs(
            gpu_field.astype(np.float64) - cpu["field"].astype(np.float64)
        ))),
        "interval_relative_l2_vs_same_version_cpu": relative_error(cpu["interval"], gpu_interval),
        "interval_channel_errors": channel_errors(cpu["interval"], gpu_interval),
        "interval_max_absolute_difference": float(np.max(np.abs(
            gpu_interval.astype(np.float64) - cpu["interval"].astype(np.float64)
        ))),
        "field_timing": field_timing,
        "interval_timing": interval_timing,
        "cpu_reference_npz": str(cpu_probe),
        "cpu_reference_json": str(cpu_meta_path),
        "checkpoint_modified": False,
        "note": (
            "Same JAX version, identical input tensors and identical checkpoint "
            "are required for this backend comparison. Timings include device-to-host "
            "synchronization; first execution includes compilation."
        ),
    }

    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        out / "metal_probe_outputs.npz",
        field=gpu_field,
        interval=gpu_interval,
        q=q0,
        b=b0,
        equilibrium=eq_gpu,
    )
    (out / "summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    print(f"\nSaved GPU probe: {out}")


if __name__ == "__main__":
    main()
