#!/usr/bin/env python3
"""Audit the isolated AppleJAX environment before importing PI-CFO.

This script does not install, upgrade, or modify packages or checkpoints.
Run from the CFO_official-main repository root with JAX_PLATFORMS=mps.
"""
from __future__ import annotations

import importlib
import importlib.metadata as md
import json
import os
import platform
import sys
from pathlib import Path

PACKAGES = {
    "jax": "jax",
    "jaxlib": "jaxlib",
    "applejax": "applejax",
    "numpy": "numpy",
    "scipy": "scipy",
    "flax": "flax",
    "optax": "optax",
    "orbax-checkpoint": "orbax.checkpoint",
    "einops": "einops",
    "h5py": "h5py",
    "matplotlib": "matplotlib",
    "tensorflow": "tensorflow",
    "tqdm": "tqdm",
}

PROJECT_IMPORTS = [
    "models.fno",
    "models.geometry_ufno",
    "utils.checkpoints",
    "rev02_equilibrium",
    "rev02f_hard_wb",
]

def version(name: str) -> str:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "MISSING"

def main() -> int:
    report = {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "architecture": platform.machine(),
        "macos": platform.mac_ver()[0],
        "jax_platforms_env": os.environ.get("JAX_PLATFORMS"),
        "packages": {name: version(name) for name in PACKAGES},
        "module_imports": {},
        "project_imports": {},
        "warnings": [],
    }

    if os.environ.get("JAX_PLATFORMS", "").lower() not in ("mps", "metal"):
        report["warnings"].append(
            "JAX_PLATFORMS is not mps/metal. Set it before launching Python."
        )

    # Test each required module independently so one missing dependency
    # does not hide the status of the others.
    for package, module in PACKAGES.items():
        try:
            imported = importlib.import_module(module)
            report["module_imports"][module] = {
                "status": "OK",
                "version": getattr(imported, "__version__", version(package)),
            }
        except Exception as exc:
            report["module_imports"][module] = {
                "status": "FAILED",
                "error": f"{type(exc).__name__}: {exc}",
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

    # These imports check the actual project model and checkpoint interfaces.
    # They do not restore or write a checkpoint.
    for module in PROJECT_IMPORTS:
        try:
            imported = importlib.import_module(module)
            report["project_imports"][module] = {
                "status": "OK",
                "file": getattr(imported, "__file__", None),
            }
        except Exception as exc:
            report["project_imports"][module] = {
                "status": "FAILED",
                "error": f"{type(exc).__name__}: {exc}",
            }

    required = ["jax", "jaxlib", "flax", "optax", "orbax-checkpoint",
                "einops", "h5py", "numpy", "scipy", "matplotlib"]
    missing = [name for name in required if report["packages"][name] == "MISSING"]
    failed_project = [
        name for name, item in report["project_imports"].items()
        if item["status"] != "OK"
    ]
    backend_ok = report.get("jax_backend") == "mps"

    report["summary"] = {
        "mps_backend_active": backend_ok,
        "missing_required_distributions": missing,
        "failed_project_imports": failed_project,
        "ready_for_checkpoint_probe": (
            backend_ok and not missing and not failed_project
        ),
        "note": (
            "This is an import/compatibility audit only. It does not prove "
            "checkpoint restoration or numerical agreement with CPU."
        ),
    }

    print(json.dumps(report, indent=2))
    out = Path("results/pof_revision/REV02G_gpu_environment_audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved audit: {out.resolve()}")

    return 0 if report["summary"]["ready_for_checkpoint_probe"] else 2

if __name__ == "__main__":
    raise SystemExit(main())
