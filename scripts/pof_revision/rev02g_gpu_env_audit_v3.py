#!/usr/bin/env python3
"""REV-02G GPU environment audit v3 (lightweight inference import path).

Run from CFO_official-main in cfo-metal313 with JAX_PLATFORMS=mps.
It deliberately avoids executing utils/__init__.py because that eagerly
imports the TensorFlow training-data pipeline, which this inference probe
does not use. No checkpoint is restored or modified.
"""
from __future__ import annotations

import importlib
import importlib.machinery
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import sys
import traceback
import types

ROOT = Path(__file__).resolve().parents[2]
REV_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REV_DIR))
os.environ.setdefault("JAX_ENABLE_X64", "false")

# Lightweight package namespace: allow explicit utils.<module> imports
# without triggering utils/__init__.py and its TensorFlow dependency.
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

DISTRIBUTIONS = [
    "jax", "jaxlib", "applejax", "numpy", "scipy", "h5py",
    "flax", "optax", "chex", "orbax-checkpoint", "tensorstore",
    "einops", "matplotlib",
]
MODULES = [
    "jax", "jax.numpy", "flax", "flax.linen",
    "flax.training.train_state", "optax", "orbax.checkpoint",
    "h5py", "matplotlib", "models.geometry_ufno",
    "utils.checkpoints", "utils.physics_swe_bathy",
    "rev02_equilibrium", "rev02f_hard_wb",
    "rev02g_adaptive_gate_v2", "rev02g_metal_probe_v2",
]


def dist_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "MISSING"


def attempt_import(name: str) -> dict:
    try:
        mod = importlib.import_module(name)
        return {
            "status": "OK",
            "version": getattr(mod, "__version__", None),
            "file": getattr(mod, "__file__", None),
        }
    except Exception as exc:
        return {
            "status": "FAILED",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback_tail": traceback.format_exc().splitlines()[-10:],
        }


def main() -> int:
    report = {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "architecture": platform.machine(),
        "macos": platform.mac_ver()[0],
        "repository_root": str(ROOT),
        "JAX_PLATFORMS": os.environ.get("JAX_PLATFORMS"),
        "JAX_ENABLE_X64": os.environ.get("JAX_ENABLE_X64"),
        "distributions": {name: dist_version(name) for name in DISTRIBUTIONS},
        "imports": {},
    }

    try:
        import jax
        report["jax_backend"] = jax.default_backend()
        report["jax_devices"] = [
            {
                "platform": getattr(d, "platform", "unknown"),
                "device_kind": getattr(d, "device_kind", "unknown"),
                "repr": str(d),
            }
            for d in jax.devices()
        ]
        report["jax_x64_enabled"] = bool(jax.config.read("jax_enable_x64"))
    except Exception as exc:
        report["jax_backend_error"] = f"{type(exc).__name__}: {exc}"

    for name in MODULES:
        report["imports"][name] = attempt_import(name)

    try:
        import orbax.checkpoint as ocp
        report["orbax_api"] = {
            "CheckpointManager": hasattr(ocp, "CheckpointManager"),
            "CheckpointManagerOptions": hasattr(ocp, "CheckpointManagerOptions"),
            "args_StandardRestore": hasattr(ocp.args, "StandardRestore"),
            "args_StandardSave": hasattr(ocp.args, "StandardSave"),
            "args_Composite": hasattr(ocp.args, "Composite"),
        }
    except Exception as exc:
        report["orbax_api"] = {"error": f"{type(exc).__name__}: {exc}"}

    failed = [
        name for name, result in report["imports"].items()
        if result["status"] != "OK"
    ]
    missing = [
        name for name, version in report["distributions"].items()
        if version == "MISSING"
    ]
    report["summary"] = {
        "mps_backend_active": report.get("jax_backend") in ("mps", "metal"),
        "failed_imports": failed,
        "missing_distributions": missing,
        "ready_for_checkpoint_restore_probe": (
            report.get("jax_backend") in ("mps", "metal") and not failed
        ),
        "checkpoint_restoration_tested": False,
        "checkpoint_modified": False,
        "tensorflow_intentionally_not_required": True,
    }

    out = ROOT / "results" / "pof_revision" / "REV02G_gpu_environment_audit_v3.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved audit: {out}")
    return 0 if report["summary"]["ready_for_checkpoint_restore_probe"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
