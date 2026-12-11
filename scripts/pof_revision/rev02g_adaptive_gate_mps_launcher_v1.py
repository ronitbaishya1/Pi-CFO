#!/usr/bin/env python3
"""Launch REV-02G adaptive equilibrium-gate experiments on Apple MPS.

This launcher preserves the existing project scripts. It inserts a lightweight
`utils` package namespace before importing rev02g_adaptive_gate_v2, avoiding
execution of utils/__init__.py and its optional TensorFlow data imports.

Run with JAX_PLATFORMS=mps in the cfo-metal313 environment.
No checkpoint writes or training are performed by REV-02G.
"""
from __future__ import annotations

import importlib.machinery
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[2]
REV_DIR = Path(__file__).resolve().parent

if os.environ.get("JAX_PLATFORMS", "").lower() not in ("mps", "metal"):
    raise SystemExit(
        "MPS backend not selected. Set JAX_PLATFORMS=mps before running."
    )
if os.environ.get("JAX_ENABLE_X64", "false").lower() not in ("0", "false", "no"):
    raise SystemExit(
        "This experiment is configured for Float32. Set JAX_ENABLE_X64=false."
    )

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REV_DIR))

utils_dir = ROOT / "utils"
if not utils_dir.is_dir():
    raise FileNotFoundError(f"Project utils directory not found: {utils_dir}")

# Bypass utils/__init__.py without modifying any repository source.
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

if jax.default_backend() not in ("mps", "metal"):
    raise SystemExit(
        f"JAX did not initialize MPS. Actual backend: {jax.default_backend()}"
    )
if bool(jax.config.read("jax_enable_x64")):
    raise SystemExit("JAX x64 is enabled; this experiment requires Float32.")

print("REV-02G MPS launcher")
print(f"Repository: {ROOT}")
print(f"JAX: {jax.__version__}")
print(f"Backend: {jax.default_backend()}")
print(f"Devices: {[str(d) for d in jax.devices()]}")
print("Precision: Float32")
print("Checkpoint writes: disabled by experiment design")

from rev02g_adaptive_gate_v2 import main

if __name__ == "__main__":
    main()
