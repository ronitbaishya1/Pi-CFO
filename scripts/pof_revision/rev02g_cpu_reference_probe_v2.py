#!/usr/bin/env python3
"""Create a CPU float32 reference for the PI-CFO MPS checkpoint probe.

Run in the original `cfo` environment with JAX_PLATFORMS=cpu.
The saved NPZ contains one vector-field evaluation and one RK4 interval.
No checkpoint is modified.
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
            f"Expected CPU backend, received {jax.default_backend()!r}. "
            "Set JAX_PLATFORMS=cpu before Python starts."
        )
    if bool(jax.config.read("jax_enable_x64")):
        raise RuntimeError("Set JAX_ENABLE_X64=false for a float32-matched comparison.")

    out = args.out.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing CPU probe: {out}")

    data = base.read_test(
        SimpleNamespace(dataset=args.dataset, samples=1, mode="field")
    )
    model, params, info = base.load_model(
        SimpleNamespace(checkpoint=args.checkpoint, step=args.step)
    )
    if info["parameter_sha256"] != EXPECTED:
        raise RuntimeError(
            "Checkpoint fingerprint differs from the frozen REV-02F baseline."
        )

    q0 = np.asarray(data[0][0, 0], dtype=np.float32)
    b0 = np.asarray(data[1][0], dtype=np.float32)
    if q0.shape != (base.N, base.N, 3):
        raise ValueError(f"Unexpected q shape: {q0.shape}")
    if b0.shape != (base.N, base.N, 1):
        raise ValueError(f"Unexpected bathymetry shape: {b0.shape}")

    q = jnp.asarray(q0[None, ...])
    b = jnp.asarray(b0[None, ...])

    # base.equilibrium already returns a batched array (1,N,N,3).
    eq_np = np.asarray(
        base.equilibrium(b0[..., 0], args.eta)[0],
        dtype=np.float32,
    )
    if eq_np.shape != q.shape:
        raise ValueError(f"Equilibrium shape {eq_np.shape} does not match q {q.shape}")
    eq = jnp.asarray(eq_np)

    field, interval = wb.make_ops(model, params, args.substeps, False)

    tic = time.perf_counter()
    y = field(q, jnp.float32(args.time), b, eq)
    y.block_until_ready()
    field_first_seconds = time.perf_counter() - tic

    tic = time.perf_counter()
    step = interval(q, jnp.float32(args.time), jnp.float32(args.dt), b, eq)
    step.block_until_ready()
    interval_first_seconds = time.perf_counter() - tic

    y_host = np.asarray(jax.device_get(y), dtype=np.float32)
    step_host = np.asarray(jax.device_get(step), dtype=np.float32)
    if y_host.shape != q.shape or step_host.shape != q.shape:
        raise ValueError(
            f"Unexpected output shapes: field={y_host.shape}, interval={step_host.shape}"
        )
    if not np.isfinite(y_host).all() or not np.isfinite(step_host).all():
        raise RuntimeError("CPU reference produced nonfinite values.")

    np.savez_compressed(
        out,
        field=y_host,
        interval=step_host,
        q=q0,
        b=b0,
        equilibrium=eq_np,
    )
    report = {
        "backend": jax.default_backend(),
        "devices": [str(d) for d in jax.devices()],
        "jax_version": jax.__version__,
        "checkpoint_step": info["checkpoint_step"],
        "parameter_count": info["parameter_count"],
        "parameter_sha256": info["parameter_sha256"],
        "expected_parameter_sha256": EXPECTED,
        "checkpoint_fingerprint_matches": info["parameter_sha256"] == EXPECTED,
        "q_shape": list(q.shape),
        "bathymetry_shape": list(b.shape),
        "equilibrium_shape": list(eq.shape),
        "field_shape": list(y_host.shape),
        "interval_shape": list(step_host.shape),
        "time": args.time,
        "dt": args.dt,
        "substeps": args.substeps,
        "field_seconds_including_first_compile": field_first_seconds,
        "interval_seconds_including_first_compile": interval_first_seconds,
        "output_npz": str(out),
        "precision": "float32",
        "checkpoint_modified": False,
    }
    out.with_suffix(".json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
