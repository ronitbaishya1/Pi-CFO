#!/usr/bin/env python3
"""Minimal AppleJAX/MPS backend verification for the M1 Max.

Run this only inside the isolated cfo-metal313 environment with
JAX_PLATFORMS=mps. It does not import or modify the PI-CFO project.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import sys
import time


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def main() -> int:
    os.environ.setdefault("JAX_PLATFORMS", "mps")

    if os.environ.get("JAX_PLATFORMS") != "mps":
        print("ERROR: JAX_PLATFORMS must be set to mps before importing JAX.")
        return 2

    try:
        import jax
        import jax.numpy as jnp
    except Exception as exc:
        print(f"ERROR: JAX/AppleJAX import failed: {type(exc).__name__}: {exc}")
        return 3

    try:
        devices = jax.devices()
    except Exception as exc:
        print(f"ERROR: Could not initialize the MPS backend: {type(exc).__name__}: {exc}")
        return 4

    device_summary = [
        {
            "platform": getattr(d, "platform", "unknown"),
            "device_kind": getattr(d, "device_kind", "unknown"),
            "id": getattr(d, "id", None),
            "repr": str(d),
        }
        for d in devices
    ]

    if not devices or not any(getattr(d, "platform", "") == "mps" for d in devices):
        print(json.dumps({
            "status": "FAIL",
            "reason": "No MPS device was returned by jax.devices().",
            "devices": device_summary,
        }, indent=2))
        return 5

    try:
        # Exercise float32 arithmetic, complex64 FFTs, and JIT compilation.
        x = jnp.arange(64, dtype=jnp.float32).reshape(8, 8)

        @jax.jit
        def fft_round_trip(a):
            z = a.astype(jnp.complex64)
            return jnp.fft.ifft2(jnp.fft.fft2(z)).real

        # Warm-up includes compilation; synchronize before timing.
        y = fft_round_trip(x)
        y.block_until_ready()

        t0 = time.perf_counter()
        for _ in range(10):
            y = fft_round_trip(x)
        y.block_until_ready()
        elapsed = (time.perf_counter() - t0) / 10.0

        max_abs_error = float(jnp.max(jnp.abs(y - x)))
        max_abs_error = float(jax.device_get(max_abs_error))

        result = {
            "status": "PASS" if max_abs_error < 1e-4 else "FAIL",
            "python": sys.version.split()[0],
            "architecture": platform.machine(),
            "macOS": platform.mac_ver()[0],
            "jax": package_version("jax"),
            "jaxlib": package_version("jaxlib"),
            "applejax": package_version("applejax"),
            "backend": jax.default_backend(),
            "devices": device_summary,
            "complex64_fft_jit": "passed",
            "fft_round_trip_max_abs_error": max_abs_error,
            "mean_warm_jit_execution_seconds": elapsed,
            "note": "This is a backend smoke test, not yet a PI-CFO checkpoint benchmark.",
        }
        print(json.dumps(result, indent=2))

        return 0 if result["status"] == "PASS" else 6

    except Exception as exc:
        print(f"ERROR: MPS FFT/JIT test failed: {type(exc).__name__}: {exc}")
        return 7


if __name__ == "__main__":
    raise SystemExit(main())
