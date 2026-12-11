#!/usr/bin/env python3
"""Create a CPU reference for the PI-CFO MPS checkpoint probe.

Run in the original, known-good `cfo` environment with JAX_PLATFORMS=cpu.
The output is a small NPZ containing one neural vector-field evaluation and
one RK4 interval, plus metadata. No checkpoint is modified.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "false")

import jax
import jax.numpy as jnp
import numpy as np
import rev02f_hard_wb as wb

base = wb.base
EXPECTED = wb.EXPECTED


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=base.DEFAULT_CKPT)
    parser.add_argument("--dataset", type=Path, default=base.DEFAULT_DATA)
    parser.add_argument("--step", type=int, default=180)
    parser.add_argument("--eta", type=float, default=1.5)
    parser.add_argument("--time", type=float, default=0.25)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--substeps", type=int, default=4)
    args = parser.parse_args()

    if jax.default_backend() != "cpu":
        raise RuntimeError(
            f"Expected CPU reference environment; got {jax.default_backend()!r}. "
            "Set JAX_PLATFORMS=cpu before starting Python."
        )
    if jax.config.read("jax_enable_x64"):
        raise RuntimeError("Set JAX_ENABLE_X64=false to match the Float32 GPU test.")

    out = args.out.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    data = base.read_test(
        SimpleNamespace(dataset=args.dataset, samples=1, mode="field")
    )
    model, params, info = base.load_model(
        SimpleNamespace(checkpoint=args.checkpoint, step=args.step)
    )

    if info["parameter_sha256"] != EXPECTED:
        raise RuntimeError("Checkpoint fingerprint differs from the REV-02 baseline.")

    q0 = np.asarray(data[0][0, 0], dtype=np.float32)
    b0 = np.asarray(data[1][0], dtype=np.float32)
    if b0.ndim == 3 and b0.shape[-1] == 1:
        b_scalar = b0[..., 0]
    else:
        b_scalar = b0.reshape(base.N, base.N)

    q = jnp.asarray(q0[None, ...])
    b = jnp.asarray(b0[None, ...])
    eq_np = np.asarray(base.equilibrium(b_scalar, args.eta)[0], dtype=np.float32)
    eq = jnp.asarray(eq_np[None, ...])

    field, interval = wb.make_ops(model, params, args.substeps, False)

    tic = time.perf_counter()
    y = field(q, jnp.float32(args.time), b, eq)
    y.block_until_ready()
    field_seconds = time.perf_counter() - tic

    tic = time.perf_counter()
    step = interval(q, jnp.float32(args.time), jnp.float32(args.dt), b, eq)
    step.block_until_ready()
    interval_seconds = time.perf_counter() - tic

    y_host = np.asarray(jax.device_get(y), dtype=np.float32)
    step_host = np.asarray(jax.device_get(step), dtype=np.float32)

    if not np.isfinite(y_host).all() or not np.isfinite(step_host).all():
        raise RuntimeError("CPU reference contains nonfinite values.")

    np.savez_compressed(
        out,
        field=y_host,
        interval=step_host,
        q=q0,
        b=b0,
        equilibrium=eq_np,
    )
    metadata = {
        "backend": jax.default_backend(),
        "devices": [str(d) for d in jax.devices()],
        "jax_version": jax.__version__,
        "checkpoint_step": info["checkpoint_step"],
        "parameter_count": info["parameter_count"],
        "parameter_sha256": info["parameter_sha256"],
        "expected_parameter_sha256": EXPECTED,
        "checkpoint_fingerprint_matches": info["parameter_sha256"] == EXPECTED,
        "field_shape": list(y_host.shape),
        "interval_shape": list(step_host.shape),
        "bathymetry_shape": list(b.shape),
        "time": args.time,
        "dt": args.dt,
        "substeps": args.substeps,
        "field_seconds_including_compile": field_seconds,
        "interval_seconds_including_compile": interval_seconds,
        "output_npz": str(out),
        "precision": "float32",
    }
    meta_path = out.with_suffix(".json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
