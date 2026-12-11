"""REV-02G Metal backend probe for the M1 Max.

Run only in a separate experimental environment with a Metal JAX plugin installed.
This script does not alter the existing cfo environment or checkpoint.
"""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
from types import SimpleNamespace

# Do not silently fall back to CPU: the user must explicitly select MPS.
if os.environ.get("JAX_PLATFORMS", "").lower() not in ("mps", "metal"):
    raise SystemExit("Set JAX_PLATFORMS=mps before running this probe.")

import jax
import jax.numpy as jnp
import numpy as np
import rev02f_hard_wb as wb

base = wb.base
EXPECTED = wb.EXPECTED

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=base.DEFAULT_CKPT)
    p.add_argument("--step", type=int, default=180)
    p.add_argument("--dataset", type=Path, default=base.DEFAULT_DATA)
    p.add_argument("--cpu-probe", type=Path, required=True,
                   help="F1_profile/original_probe.npz from the CPU run")
    a = p.parse_args()
    out = a.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)

    devices = jax.devices()
    backend = jax.default_backend()
    print("JAX:", jax.__version__)
    print("Backend:", backend)
    print("Devices:", [str(d) for d in devices])
    if backend not in ("mps", "metal"):
        raise RuntimeError(f"Expected an Apple Metal backend, got {backend!r}")
    if jax.config.read("jax_enable_x64"):
        raise RuntimeError("Apple Metal probe must use Float32; disable JAX_ENABLE_X64.")

    # Verify complex64 FFT support before loading the network.
    z = jnp.ones((16, 16), dtype=jnp.complex64) * (1.0 + 0.25j)
    fft = jnp.fft.fft2(z)
    fft_host = np.asarray(jax.device_get(fft))
    if not np.isfinite(fft_host).all():
        raise RuntimeError("Complex64 FFT returned nonfinite values.")
    print("Complex64 FFT: PASS")

    data = base.read_test(SimpleNamespace(dataset=a.dataset, samples=1, mode="field"))
    model, params, info = base.load_model(SimpleNamespace(checkpoint=a.checkpoint, step=a.step))
    if info["parameter_sha256"] != EXPECTED:
        raise RuntimeError("Restored checkpoint fingerprint differs from the REV-02/F baseline.")
    q0 = data[0][0, 0]
    b0 = data[1][0]
    q = jnp.asarray(q0[None])
    b = jnp.asarray(b0[None, ...])
    eq = jnp.asarray(base.equilibrium(b0[..., 0], 1.5)[0])

    field, interval = wb.make_ops(model, params, 4, False)
    # First call includes compilation; subsequent calls are warmed measurements.
    tic = time.perf_counter()
    y = field(q, jnp.float32(0.25), b, eq)
    y_host = np.asarray(jax.device_get(y))
    first_field = time.perf_counter() - tic
    field_times = []
    for _ in range(6):
        tic = time.perf_counter()
        y = field(q, jnp.float32(0.25), b, eq)
        y_host = np.asarray(jax.device_get(y))
        field_times.append(time.perf_counter() - tic)

    tic = time.perf_counter()
    step = interval(q, jnp.float32(0.25), jnp.float32(0.02), b, eq)
    step_host = np.asarray(jax.device_get(step))
    first_interval = time.perf_counter() - tic
    interval_times = []
    for _ in range(6):
        tic = time.perf_counter()
        step = interval(q, jnp.float32(0.25), jnp.float32(0.02), b, eq)
        step_host = np.asarray(jax.device_get(step))
        interval_times.append(time.perf_counter() - tic)

    cpu = np.load(a.cpu_probe)
    cpu_field = cpu["field"]
    cpu_interval = cpu["interval"]
    field_rel = float(np.linalg.norm(y_host-cpu_field)/(np.linalg.norm(cpu_field)+1e-12))
    interval_rel = float(np.linalg.norm(step_host-cpu_interval)/(np.linalg.norm(cpu_interval)+1e-12))

    report = {
        "jax_version": jax.__version__,
        "backend": backend,
        "devices": [str(d) for d in devices],
        "complex64_fft": "passed",
        "bathymetry_shape": list(b.shape),
        "batch_shape_check": bool(b.shape == (1, base.N, base.N, 1)),
        "checkpoint_step": info["checkpoint_step"],
        "parameter_count": info["parameter_count"],
        "parameter_sha256": info["parameter_sha256"],
        "expected_parameter_sha256": EXPECTED,
        "checkpoint_fingerprint_matches": info["parameter_sha256"] == EXPECTED,
        "output_shape": list(y_host.shape),
        "field_finite": bool(np.isfinite(y_host).all()),
        "interval_finite": bool(np.isfinite(step_host).all()),
        "first_field_seconds_including_compile": first_field,
        "median_warm_field_seconds": float(np.median(field_times)),
        "first_interval_seconds_including_compile": first_interval,
        "median_warm_interval_seconds": float(np.median(interval_times)),
        "relative_difference_vs_cpu_field": field_rel,
        "relative_difference_vs_cpu_interval": interval_rel,
        "cpu_reference_probe": str(a.cpu_probe.resolve()),
        "note": "GPU backend probe only; do not replace CPU results until numerical agreement and end-to-end speed are validated."
    }
    np.savez_compressed(out/"metal_probe_outputs.npz",
                        field=y_host, interval=step_host)
    (out/"summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
